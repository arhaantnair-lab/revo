"""Full GGUF reader: metadata, tensor directory, and memory-mapped tensor data.

`revo.gguf` deliberately reads only the header's key/value block -- it exists to
price a model over HTTP with range requests, so it stops before the tensor
directory. Running a model needs the rest: where every tensor lives, what type
it is, and the bytes themselves without copying a multi-gigabyte file into RAM.
"""
from __future__ import annotations

import mmap
import struct
from pathlib import Path
from typing import Any, BinaryIO, Optional

import numpy as np

MAGIC = b"GGUF"

# ggml_type, from ggml.h. Only the ones revo can dequantise are listed in
# QUANT_NAMES; the numbers matter because they are what the file stores.
(F32, F16, Q4_0, Q4_1, _R5, _R6, Q5_0, Q5_1, Q8_0, Q8_1,
 Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K) = range(16)
BF16 = 30
# The i-quants: codebook formats, used by the low-bit files big models ship in.
IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS = 17, 18, 21, 22, 23
MXFP4 = 39
IQ1_S, IQ1_M = 19, 29
IQ2_XXS, IQ4_NL = 16, 20

TYPE_NAMES = {
    F32: "f32", F16: "f16", Q4_0: "q4_0", Q4_1: "q4_1", Q5_0: "q5_0",
    Q5_1: "q5_1", Q8_0: "q8_0", Q8_1: "q8_1", Q2_K: "q2_k", Q3_K: "q3_k",
    Q4_K: "q4_k", Q5_K: "q5_k", Q6_K: "q6_k", Q8_K: "q8_k", BF16: "bf16",
    IQ2_XS: "iq2_xs", IQ3_XXS: "iq3_xxs", IQ3_S: "iq3_s", IQ2_S: "iq2_s",
    IQ4_XS: "iq4_xs", MXFP4: "mxfp4", IQ1_S: "iq1_s", IQ1_M: "iq1_m",
    IQ2_XXS: "iq2_xxs", IQ4_NL: "iq4_nl",
}

# (block size in elements, bytes per block) per type. A quantised tensor is
# stored as whole blocks along its first dimension, so these set the stride.
QK_K = 256
BLOCK = {
    F32:  (1, 4),
    F16:  (1, 2),
    BF16: (1, 2),
    Q4_0: (32, 18),          # d(f16) + 16 packed nibbles
    Q4_1: (32, 20),          # d, m (f16) + 16
    Q5_0: (32, 22),          # d + 4 high bits + 16
    Q5_1: (32, 24),
    Q8_0: (32, 34),          # d(f16) + 32 int8
    IQ1_S: (QK_K, 50),       # 1.56 bits a weight
    IQ1_M: (QK_K, 56),       # 1.75 bits a weight
    MXFP4: (32, 17),         # MXFP4: 1 exponent byte + 32 four-bit floats
    Q2_K: (QK_K, 84),
    Q3_K: (QK_K, 110),
    Q4_K: (QK_K, 144),
    Q5_K: (QK_K, 176),
    Q6_K: (QK_K, 210),
    Q8_K: (QK_K, 292),
    IQ2_XXS: (QK_K, 66),
    IQ4_NL:  (32, 18),
    IQ2_XS:  (QK_K, 74),
    IQ2_S:   (QK_K, 82),
    IQ3_XXS: (QK_K, 98),
    IQ3_S:   (QK_K, 110),
    IQ4_XS:  (QK_K, 136),
}


def block_bytes(ggml_type: int, n_elements: int) -> int:
    """Stored size of a tensor of this type, in bytes."""
    if ggml_type not in BLOCK:
        raise ValueError(f"unknown ggml type {ggml_type}")
    per_block, nbytes = BLOCK[ggml_type]
    if n_elements % per_block:
        raise ValueError(
            f"{n_elements} elements is not a whole number of "
            f"{per_block}-element blocks")
    return (n_elements // per_block) * nbytes


class _Cursor:
    """Sequential reader over a bytes-like object."""

    def __init__(self, buf, offset: int = 0):
        self.buf = buf
        self.off = offset

    def take(self, n: int) -> bytes:
        b = self.buf[self.off:self.off + n]
        if len(b) < n:
            raise ValueError("GGUF header truncated")
        self.off += n
        return bytes(b)

    def u8(self) -> int:
        return self.take(1)[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.take(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self.take(8))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.take(4))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self.take(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > (1 << 28):
            raise ValueError("implausible GGUF string length")
        return self.take(n).decode("utf-8", "replace")

    def value(self, vtype: int) -> Any:
        if vtype == 0:
            return self.u8()
        if vtype == 1:
            return struct.unpack("<b", self.take(1))[0]
        if vtype == 2:
            return self.u16()
        if vtype == 3:
            return struct.unpack("<h", self.take(2))[0]
        if vtype == 4:
            return self.u32()
        if vtype == 5:
            return self.i32()
        if vtype == 6:
            return self.f32()
        if vtype == 7:
            return bool(self.u8())
        if vtype == 8:
            return self.string()
        if vtype == 9:                      # array
            etype = self.u32()
            n = self.u64()
            if n > (1 << 27):
                raise ValueError("implausible GGUF array length")
            return [self.value(etype) for _ in range(n)]
        if vtype == 10:
            return self.u64()
        if vtype == 11:
            return self.i64()
        if vtype == 12:
            return self.f64()
        raise ValueError(f"unknown GGUF value type {vtype}")


class TensorInfo:
    __slots__ = ("name", "shape", "ggml_type", "offset", "n_elements", "shard")

    def __init__(self, name: str, shape: tuple[int, ...], ggml_type: int,
                 offset: int):
        self.name = name
        self.shape = shape
        self.ggml_type = ggml_type
        self.offset = offset                # relative to the data section
        self.shard = 0                      # which file of a split model
        self.n_elements = int(np.prod(shape)) if shape else 0

    @property
    def type_name(self) -> str:
        return TYPE_NAMES.get(self.ggml_type, f"type{self.ggml_type}")

    @property
    def nbytes(self) -> int:
        return block_bytes(self.ggml_type, self.n_elements)

    def __repr__(self) -> str:
        return (f"TensorInfo({self.name!r}, {self.shape}, "
                f"{self.type_name}, off={self.offset})")


class GGUFFile:
    """A GGUF model on disk, with its tensor data memory-mapped.

    Tensors are returned as raw numpy byte views. Nothing is dequantised here:
    that is `revo.native.quants`' job, and keeping the two apart means the
    whole file can be inspected without touching a gigabyte of weights.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta: dict[str, Any] = {}
        self.tensors: dict[str, TensorInfo] = {}
        self.version = 0
        self._f: Optional[BinaryIO] = None
        self._mm: Optional[mmap.mmap] = None
        self.data_offset = 0
        # A very large model is published as several files ("...-00001-of-
        # 00006.gguf"). The first holds the metadata; each holds some of the
        # tensors. `_parts` is one (file, mapping, data offset) per file.
        self._parts: list[tuple] = []
        self.paths: list[Path] = [self.path]
        # set by to_ram(): tensors copied into ordinary memory, and the names
        # of those left on the drive
        self._ram: Optional[dict[str, np.ndarray]] = None
        self._on_drive: set[str] = set()
        self._load()
        self._load_rest()

    # -- construction ------------------------------------------------------
    def _load_rest(self) -> None:
        n = int(self.meta.get("split.count", 0) or 0)
        if n <= 1:
            return
        import re
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", self.path.name)
        if not m or int(m.group(2)) != n:
            raise ValueError(f"{self.path.name} is one of {n} files but is not "
                             f"named ...-00001-of-{n:05d}.gguf")
        if int(m.group(1)) != 1:
            raise ValueError(f"open the first file of a split model, not "
                             f"{self.path.name}")
        stem = self.path.name[:m.start()]
        for i in range(2, n + 1):
            part = self.path.with_name(f"{stem}-{i:05d}-of-{n:05d}.gguf")
            if not part.exists():
                raise FileNotFoundError(
                    f"{part.name} is missing: this model is {n} files and all "
                    f"of them must be in {self.path.parent}")
            self.paths.append(part)
            self._load(part)

    def add_file(self, path: str | Path, want: str) -> bool:
        """Take the tensor `want` from another GGUF file, when it is there.

        Some models are published with one tensor in a file of its own, to be
        named beside the model. That file's metadata is not used, and a tensor
        this model already has is not replaced. False, with nothing changed,
        when the file does not hold `want` or is not a GGUF file."""
        path = Path(path)
        mine = dict(self.tensors)
        n = len(self._parts)
        try:
            self._load(path)
        except (OSError, ValueError, struct.error, IndexError):
            self.tensors = mine
            del self._parts[n:]
            return False
        got = self.tensors.get(want)
        f, mm, _ = self._parts[n]
        if got is None or want in mine:
            self.tensors = mine
            del self._parts[n:]
            mm.close()
            f.close()
            return False
        self.tensors = mine
        self.tensors[want] = got
        self.paths.append(path)
        return True

    def _load(self, path: Optional[Path] = None) -> None:
        first = path is None
        path = self.path if first else path
        f = path.open("rb")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if first:
            self._f, self._mm = f, mm
        c = _Cursor(mm)
        if c.take(4) != MAGIC:
            raise ValueError(f"{path.name} is not a GGUF file")
        self.version = c.u32()
        if self.version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {self.version}")
        n_tensors = c.u64()
        n_kv = c.u64()
        if n_tensors > (1 << 22) or n_kv > 100000:
            raise ValueError("implausible GGUF counts")

        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = c.string()
            meta[key] = c.value(c.u32())
        if first:
            self.meta = meta

        infos = []
        for _ in range(n_tensors):
            name = c.string()
            ndim = c.u32()
            if ndim > 4:
                raise ValueError(f"tensor {name} has {ndim} dimensions")
            # GGUF stores dimensions fastest-varying first; numpy wants the
            # opposite, so a 2-D weight arrives as (in_features, out_features)
            # and is reversed here to the (out, in) that matmul expects.
            dims = tuple(c.u64() for _ in range(ndim))
            # some converters write every tensor with four dimensions, the
            # unused ones as 1; the usual form leaves those out
            if len(dims) == 4:
                while len(dims) > 1 and dims[-1] == 1:
                    dims = dims[:-1]
            shape = tuple(reversed(dims))
            ggml_type = c.u32()
            offset = c.u64()
            infos.append(TensorInfo(name, shape, ggml_type, offset))

        # The data section starts at the next alignment boundary.
        align = int(meta.get("general.alignment", 32) or 32)
        data_offset = (c.off + align - 1) // align * align
        if first:
            self.data_offset = data_offset
        for t in infos:
            t.shard = len(self._parts)
            self.tensors[t.name] = t
        self._parts.append((f, mm, data_offset))

    # -- access ------------------------------------------------------------
    def raw(self, name: str) -> np.ndarray:
        """The tensor's stored bytes, as a uint8 view with no copy."""
        t = self.tensors.get(name)
        if t is None:
            raise KeyError(f"no tensor named {name!r}")
        if self._ram is not None:
            if name in self._on_drive:
                raise ValueError(f"{name} is read from the drive, not held in memory")
            return self._ram[name]
        if self._mm is None:
            raise ValueError("the file is closed")
        _, mm, data_offset = self._parts[t.shard]
        start = data_offset + t.offset
        end = start + t.nbytes
        if end > len(mm):
            raise ValueError(f"{name} extends past the end of the file")
        return np.frombuffer(mm, dtype=np.uint8, count=t.nbytes, offset=start)

    def where(self, name: str) -> tuple[Path, int]:
        """The file a tensor's bytes are in, and where they start in it."""
        t = self.tensors[name]
        return self.paths[t.shard], self._parts[t.shard][2] + t.offset

    def to_ram(self, on_drive: set[str], read) -> bool:
        """Stop mapping the files: copy every tensor except those named in
        `on_drive` into ordinary memory, with `read(path, offset, array)`.

        This is for a model whose experts are read straight from the drive.
        Windows serves such reads one at a time for as long as the same file
        is mapped anywhere in the process (measured on NVMe: 1.3 GB/s mapped,
        4.3 GB/s not), so the rest of the model cannot stay mapped. Returns
        False if a mapping could not be let go because something still
        points into it."""
        ram: dict[str, np.ndarray] = {}
        for name, t in self.tensors.items():
            if name in on_drive:
                continue
            path, off = self.where(name)
            buf = np.empty(t.nbytes + 64, dtype=np.uint8)
            a = (-buf.ctypes.data) % 64
            view = buf[a:a + t.nbytes]              # keeps buf alive
            read(path, off, view)
            ram[name] = view
        self._ram, self._on_drive = ram, set(on_drive)
        ok = True
        parts = []
        for f, mm, data_offset in self._parts:
            try:
                mm.close()
            except BufferError:
                ok = False
            try:
                f.close()
            except OSError:
                pass
            parts.append((None, None, data_offset))
        self._parts = parts
        self._f = self._mm = None
        return ok

    def on_drive(self, name: str) -> bool:
        return name in self._on_drive

    def info(self, name: str) -> TensorInfo:
        return self.tensors[name]

    def has(self, name: str) -> bool:
        return name in self.tensors

    def kv(self, key: str, default=None):
        """Metadata lookup that also accepts an architecture-relative key."""
        if key in self.meta:
            return self.meta[key]
        arch = self.meta.get("general.architecture")
        if arch and f"{arch}.{key}" in self.meta:
            return self.meta[f"{arch}.{key}"]
        return default

    @property
    def arch(self) -> str:
        return str(self.meta.get("general.architecture", ""))

    def total_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors.values())

    def type_histogram(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors.values():
            out[t.type_name] = out.get(t.type_name, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def close(self) -> None:
        self._ram = None
        for _f, mm, _ in self._parts:
            if mm is None:
                continue
            try:
                mm.close()
            except BufferError:
                # `raw()` hands out zero-copy views into the mapping, and that
                # is the point of it -- a 10 GB file is never copied. While any
                # view is alive the mapping cannot be unmapped, and forcing it
                # would leave the caller holding arrays backed by freed memory.
                # Dropping our reference is enough: the OS releases the mapping
                # once the last view is collected.
                pass
            try:
                _f.close()
            except OSError:
                pass
        self._parts = []
        self._mm = None
        self._f = None

    def __enter__(self) -> "GGUFFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

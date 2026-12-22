"""Shared by the tests of model families the engine was taught without their
weights at hand.

Each test builds a small model of the family with the reference
implementation (the `transformers` library), random weights, writes it out as
a GGUF with the tensor names and settings the published files of that family
use (read from their headers), and checks that revo's engine gives the same
scores for the next token at every position.

That proves the engine computes what the reference computes for that layout.
It does not prove a real file's weights behave -- only a run on a machine
that holds one does.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def reseed(model, seed: int = 0):
    """Random weights big enough that every part of the model matters."""
    import torch
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            # constants kept as buffers (a scale, the rotation frequencies)
            # are part of the design, not weights
            if not p.dtype.is_floating_point or "inv_freq" in name or p.ndim == 0:
                continue
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=g) / np.sqrt(p.shape[-1]))
            elif "norm" in name:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
    return model.eval()


class Writer:
    """Collects a model's tensors under their GGUF names, stored as float32
    so that both sides compute from identical, unrounded weights."""

    def __init__(self, arch: str):
        import gguf
        self.gguf = gguf
        self.arch = arch
        self.kv: list[tuple[str, object]] = []
        self.tensors: list[tuple[str, np.ndarray, bool]] = []

    def set(self, **kv):
        for k, v in kv.items():
            self.kv.append((k.replace("__", "."), v))

    def mat(self, name: str, param, view=None):  # noqa: D401
        """param: a torch tensor. view: a function from the parameter's
        array to the array the file stores."""
        a = param.detach().numpy().astype(np.float32)
        self.raw_mat(name, view(a) if view else a)

    def raw_mat(self, name: str, array: np.ndarray):
        self.tensors.append((name, np.ascontiguousarray(array, dtype=np.float32), False))

    def vec(self, name: str, param):
        a = param.detach().numpy() if hasattr(param, "detach") else np.asarray(param)
        self.tensors.append((name, np.ascontiguousarray(a, dtype=np.float32), False))

    def write(self, path, vocab: int, *, tok_model: str = "gpt2", pre: str = "llama-bpe"):
        gguf = self.gguf
        wr = gguf.GGUFWriter(str(path), self.arch)
        for k, v in self.kv:
            key = f"{self.arch}.{k}"
            if isinstance(v, bool):
                wr.add_bool(key, v)
            elif isinstance(v, int):
                wr.add_uint32(key, v)
            elif isinstance(v, float):
                wr.add_float32(key, v)
            elif isinstance(v, str):
                wr.add_string(key, v)
            else:
                wr.add_array(key, list(v))
        wr.add_string("tokenizer.ggml.model", tok_model)
        wr.add_string("tokenizer.ggml.pre", pre)
        wr.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(vocab)])
        wr.add_array("tokenizer.ggml.token_type", [1] * vocab)
        wr.add_array("tokenizer.ggml.merges", ["t 0"])
        for name, data, quantised in self.tensors:
            if quantised:               # True: Q8_0; a number: that packed format
                wr.add_tensor(name, data, raw_dtype=gguf.GGMLQuantizationType.Q8_0
                              if quantised is True else gguf.GGMLQuantizationType(quantised))
            else:
                wr.add_tensor(name, data)
        wr.write_header_to_file()
        wr.write_kv_data_to_file()
        wr.write_tensors_to_file()
        wr.close()
        return path


MULTI: dict[str, bool] = {}        # file name -> has a pass over several tokens


def compare(model, path, vocab: int, n_tokens: int = 40, seed: int = 1,
            tol: float = 1e-4, **load):
    """Every position's next-token scores: the reference against revo."""
    import torch
    from revo.native.fast import FastModel, can_run
    ok, why = can_run(path)
    assert ok, why
    ids = np.random.default_rng(seed).integers(0, vocab, n_tokens).tolist()
    with torch.no_grad():
        ref = model(torch.tensor([ids])).logits[0].numpy().astype(np.float64)
    m = FastModel(path, n_ctx=256, **load)
    try:
        got = np.asarray(m.forward(ids, all_logits=True), dtype=np.float64)
    finally:
        m.close()
    assert got.shape == ref.shape
    err = np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-9)
    same = (got.argmax(-1) == ref.argmax(-1)).mean()
    assert err < tol, f"scores differ: relative error {err:.4g}, same choice {same:.0%}"
    assert same == 1.0
    # and its pass over several tokens (drafting) is its passes over one
    from multi import check_multi
    MULTI[Path(path).name] = check_multi(path, vocab, **load)
    return err

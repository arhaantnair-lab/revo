"""The GPU path against the weights themselves.

Needs the wgpu package and any graphics processor WebGPU can open (the
laptop's built-in one will do); skipped otherwise. A model is run a token at
a time on the GPU and the scores are compared with a plain float64 reading
of the same file, written out below from the unpacked weights, so nothing
is taken on trust from the processor engine's own rounding."""
import ctypes

import numpy as np
import pytest

pytest.importorskip("wgpu")
from revo.native import corelib, gpu  # noqa: E402
from test_prompt_batch import VOCAB, _build  # noqa: E402

try:
    gpu.choose("gpu")
except gpu.GpuUnavailable as e:                       # pragma: no cover
    pytest.skip(f"no graphics processor: {e}", allow_module_level=True)

VP = ctypes.c_void_p


def _blocks(rng, t, n):
    b = gpu.BLOCK_BYTES[t]
    raw = np.frombuffer(rng.bytes(n * b), dtype=np.uint8).reshape(n, b).copy()
    d = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
    if t in (12, 13):
        raw[:, 0:2] = d
        raw[:, 2:4] = np.frombuffer(np.float16(0.07).tobytes(), dtype=np.uint8)
    elif t == 14:
        raw[:, 208:210] = d
    else:
        raw[:, 0:2] = d
    return raw


@pytest.mark.parametrize("ftype", [12, 13, 14, 16, 18])
def test_a_matrix_product_matches_the_unpacked_weights(ftype):
    lib = corelib.load()
    rng = np.random.default_rng(ftype)
    rows, cols = 70, 512
    raw = _blocks(rng, ftype, rows * cols // 256)
    W = np.empty(rows * cols, dtype=np.float32)
    assert lib.rc_dequant(ftype, raw.ctypes.data_as(VP), rows * cols // 256,
                          W.ctypes.data_as(VP)) == 0
    x = rng.standard_normal(cols).astype(np.float32)
    want = W.reshape(rows, cols).astype(np.float64) @ x
    got = gpu.gemv(ftype, raw, rows, cols, x)
    assert np.abs(got - want).max() < 1e-5 * max(1.0, np.abs(want).max())


def test_a_float_matrix_product():
    rng = np.random.default_rng(1)
    W = rng.standard_normal((70, 301)).astype(np.float32)
    x = rng.standard_normal(301).astype(np.float32)
    assert np.abs(gpu.gemv(-1, W, 70, 301, x) - W.astype(np.float64) @ x).max() < 1e-4


class Reference:
    """The Qwen3.5 layout in float64, one token at a time, from the model's
    unpacked weights: no rounding of activations, keys or values."""

    def __init__(self, fm):
        self.fm, self.lib = fm, fm.lib
        c = fm.cfg
        self.E, self.nh, self.nkv, self.hd = c.hidden, c.n_head, c.n_head_kv, c.head_dim
        self.eps = float(c.rms_eps)
        self.pos = 0
        n_rec = sum(fm._rec_layers)
        cd = 2 * fm.nk * fm.d_state + fm.nv * fm.d_state
        self.conv = np.zeros((n_rec, cd, fm.d_conv - 1))
        self.M = np.zeros((n_rec, fm.nv, fm.d_state, fm.d_state))
        self.K = [[] for _ in range(c.n_layer)]
        self.V = [[] for _ in range(c.n_layer)]
        self._w = {}

    def mat(self, m):
        if id(m) not in self._w:
            self._w[id(m)] = m.rows_as_float(np.arange(m.rows)).astype(np.float64)
        return self._w[id(m)]

    def exp(self, e, i, rows, cols):
        key = (id(e), i)
        if key not in self._w:
            out = np.empty(e.n_expert * rows * cols, dtype=np.float32)
            assert self.lib.rc_dequant(e.t[i], VP(e.p[i]), e.n_expert * rows * cols // 256,
                                       out.ctypes.data_as(VP)) == 0
            self._w[key] = out.reshape(e.n_expert, rows, cols).astype(np.float64)
        return self._w[key]

    def norm(self, x, w):
        return x / np.sqrt(np.mean(x * x) + self.eps) * np.asarray(w, dtype=np.float64)

    @staticmethod
    def silu(g):
        return g / (1.0 + np.exp(-g))

    def rope(self, x):
        fm = self.fm
        nrot = int(fm.n_rot) or self.hd
        half = nrot // 2
        c = np.asarray(fm._cos)[self.pos, :half].astype(np.float64)
        s = np.asarray(fm._sin)[self.pos, :half].astype(np.float64)
        y = x.copy()
        a, b = x[..., :half], x[..., half:nrot]
        y[..., :half] = a * c - b * s
        y[..., half:nrot] = b * c + a * s
        return y

    def token(self, h):
        fm, E, hd = self.fm, self.E, self.hd
        h = np.asarray(h, dtype=np.float64).copy()
        ri = 0
        for L in range(fm.cfg.n_layer):
            p, nm = f"blk.{L}.", fm._norm
            x = self.norm(h, nm[p + "attn_norm"])
            if fm._rec_layers[L]:
                nk, nv, ds, kc = fm.nk, fm.nv, fm.d_state, fm.d_conv
                key = nk * ds
                qkv = self.mat(fm._mat[p + "attn_qkv"]) @ x
                z = self.mat(fm._mat[p + "attn_gate"]) @ x
                beta = self.mat(fm._mat[p + "ssm_beta"]) @ x
                alpha = self.mat(fm._mat[p + "ssm_alpha"]) @ x
                w = np.asarray(nm[p + "ssm_conv1d.weight"], dtype=np.float64).reshape(-1, kc)
                st = self.conv[ri]
                cv = self.silu(qkv * w[:, kc - 1] + (st * w[:, :kc - 1]).sum(axis=1))
                st[:, :-1] = st[:, 1:]
                st[:, -1] = qkv
                for g in range(2 * nk):
                    seg = cv[g * ds:(g + 1) * ds]
                    seg /= np.sqrt((seg * seg).sum() + self.eps)
                o = np.empty(nv * ds)
                for hh in range(nv):
                    g = hh % nk
                    b = 1.0 / (1.0 + np.exp(-beta[hh]))
                    al = alpha[hh] + nm[p + "ssm_dt.bias"][hh]
                    decay = np.exp((al if al > 20 else np.log1p(np.exp(al))) * nm[p + "ssm_a"][hh])
                    qh, kh = cv[g * ds:(g + 1) * ds], cv[key + g * ds:key + (g + 1) * ds]
                    vh = cv[2 * key + hh * ds:2 * key + (hh + 1) * ds]
                    M = self.M[ri, hh]
                    M *= decay
                    M += np.outer((vh - M @ kh) * b, kh)
                    oh = (M @ qh) / np.sqrt(ds)
                    oh = oh / np.sqrt(np.mean(oh * oh) + self.eps)
                    o[hh * ds:(hh + 1) * ds] = oh * nm[p + "ssm_norm.weight"] \
                        * self.silu(z[hh * ds:(hh + 1) * ds])
                ao = self.mat(fm._mat[p + "ssm_out"]) @ o
                ri += 1
            else:
                nh, nkv = self.nh, self.nkv
                qg = (self.mat(fm._mat[p + "attn_q"]) @ x).reshape(nh, 2 * hd)
                q, gate = qg[:, :hd], qg[:, hd:]
                k = (self.mat(fm._mat[p + "attn_k"]) @ x).reshape(nkv, hd)
                v = (self.mat(fm._mat[p + "attn_v"]) @ x).reshape(nkv, hd)
                q = self.rope(np.stack([self.norm(r, nm[p + "attn_q_norm"]) for r in q]))
                k = self.rope(np.stack([self.norm(r, nm[p + "attn_k_norm"]) for r in k]))
                self.K[L].append(k)
                self.V[L].append(v)
                Ks, Vs = np.stack(self.K[L]), np.stack(self.V[L])       # [T, nkv, hd]
                att = np.empty((nh, hd))
                for i in range(nh):
                    g = i // (nh // nkv)
                    s = Ks[:, g] @ q[i] / np.sqrt(hd)
                    pr = np.exp(s - s.max())
                    att[i] = (pr / pr.sum()) @ Vs[:, g]
                att = att / (1.0 + np.exp(-gate))
                ao = self.mat(fm._mat[p + "attn_output"]) @ att.reshape(-1)
            h = h + ao
            x = self.norm(h, nm[p + "ffn_norm"])
            e = fm._exp[L]
            s = e.router.astype(np.float64) @ x
            pr = np.exp(s - s.max())
            pr /= pr.sum()
            idx = np.argsort(-pr, kind="stable")[:fm.n_used]
            wts = pr[idx] / pr[idx].sum()
            G, U, D = self.exp(e, 0, e.n_ff, E), self.exp(e, 1, e.n_ff, E), self.exp(e, 2, E, e.n_ff)
            out = np.zeros(E)
            for j, ex in enumerate(idx):
                out += wts[j] * (D[ex] @ (self.silu(G[ex] @ x) * (U[ex] @ x)))
            a = self.silu(self.mat(fm._mat[p + "ffn_gate_shexp"]) @ x) \
                * (self.mat(fm._mat[p + "ffn_up_shexp"]) @ x)
            sh = self.mat(fm._mat[p + "ffn_down_shexp"]) @ a
            gs = 1.0 / (1.0 + np.exp(-(nm[p + "ffn_gate_inp_shexp.weight"].astype(np.float64) @ x)))
            h = h + out + gs * sh
        self.pos += 1
        return self.mat(fm.out) @ self.norm(h, fm._norm["output_norm"])


def _embed(fm, t):
    return fm.embd.rows_as_float(np.asarray([t], dtype=np.int64))[0]


def test_a_qwen35_model_on_the_gpu_matches_float64(tmp_path):
    from revo.native.fast import FastModel
    rng = np.random.default_rng(5)
    path = _build(tmp_path, rng)
    tokens = [int(x) for x in rng.integers(0, VOCAB, 20)]
    g = FastModel(path, n_ctx=64, n_threads=2, device="gpu")
    try:
        assert g.on_gpu, g.gpu_note
        ref = Reference(g)
        for t in tokens:
            want = ref.token(_embed(g, t))
            got = g.forward([t])[0]
            assert np.abs(got - want).max() < 2e-3 * np.abs(want).max()
            assert int(got.argmax()) == int(want.argmax())
    finally:
        g.close()


def test_going_back_to_a_kept_state(tmp_path):
    """A prompt is read, a reply generated, and the next turn goes back to
    the end of the prompt: the scores must be what they were the first time."""
    from revo.native.fast import FastModel
    rng = np.random.default_rng(6)
    path = _build(tmp_path, rng)
    tokens = [int(x) for x in rng.integers(0, VOCAB, 16)]
    g = FastModel(path, n_ctx=64, n_threads=2, device="gpu")
    try:
        assert g.on_gpu, g.gpu_note
        g.forward(tokens[:8])                      # reads and keeps the state at 8
        first = [g.forward([t])[0].copy() for t in tokens[8:12]]
        assert g.truncate(10) == 8                 # the newest kept state before 10
        again = [g.forward([t])[0] for t in tokens[8:12]]
        for a, b in zip(first, again):
            assert np.abs(a - b).max() < 1e-4 * np.abs(a).max()
        g.reset()
        assert g.pos == 0
        fresh = g.forward(tokens[:8])[0]
        g.reset()
        assert np.abs(g.forward(tokens[:8])[0] - fresh).max() < 1e-4 * np.abs(fresh).max()
    finally:
        g.close()


def test_what_stays_on_the_processor(tmp_path, monkeypatch):
    from revo.native.fast import FastModel
    rng = np.random.default_rng(7)
    path = _build(tmp_path, rng)
    m = FastModel(path, n_ctx=64, n_threads=2, device="cpu")
    assert not m.on_gpu
    m.close()
    # a model held to less RAM than its file reads experts from the drive:
    # that one is the processor's
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1")
    m = FastModel(path, n_ctx=64, n_threads=2, ram_cap_gb=1e-4, device="gpu")
    try:
        assert not m.on_gpu and "RAM limit" in m.gpu_note
        assert m.forward([1]).shape[-1] == VOCAB   # and it still runs
    finally:
        m.close()
    with pytest.raises(gpu.GpuUnavailable):
        gpu.choose("cpu")


def _plain_qwen3(tmp_path, rng):
    """An ordinary transformer in the Qwen3 layout: attention with normed,
    rotated queries and keys, a gated feed-forward, float32 weights."""
    from families import Writer
    E, NH, NKV, HD, FF, NL, V = 96, 4, 2, 32, 160, 3, 61
    w = Writer("qwen3")
    w.set(block_count=NL, context_length=512, embedding_length=E, feed_forward_length=FF,
          attention__head_count=NH, attention__head_count_kv=NKV, attention__key_length=HD,
          attention__value_length=HD, attention__layer_norm_rms_epsilon=1e-6,
          rope__freq_base=10000.0)
    mat = lambda n, r, c, s=None: w.raw_mat(n, rng.standard_normal((r, c)) * (s or 1 / np.sqrt(c)))
    vec = lambda n, k: w.vec(n, 1.0 + 0.1 * rng.standard_normal(k))
    mat("token_embd.weight", V, E, 1.0)
    mat("output.weight", V, E)
    vec("output_norm.weight", E)
    for L in range(NL):
        p = f"blk.{L}."
        vec(p + "attn_norm.weight", E)
        vec(p + "ffn_norm.weight", E)
        mat(p + "attn_q.weight", NH * HD, E)
        mat(p + "attn_k.weight", NKV * HD, E)
        mat(p + "attn_v.weight", NKV * HD, E)
        mat(p + "attn_output.weight", E, NH * HD)
        vec(p + "attn_q_norm.weight", HD)
        vec(p + "attn_k_norm.weight", HD)
        mat(p + "ffn_gate.weight", FF, E)
        mat(p + "ffn_up.weight", FF, E)
        mat(p + "ffn_down.weight", E, FF)
    return w.write(tmp_path / "tiny-qwen3.gguf", V), V


def test_a_plain_qwen3_model_on_the_gpu_matches_the_processor(tmp_path):
    """Ordinary attention and a dense feed-forward. The processor path keeps
    its keys and values in 16 bits, so the two agree closely, not exactly."""
    from revo.native.fast import FastModel
    rng = np.random.default_rng(8)
    path, V = _plain_qwen3(tmp_path, rng)
    tokens = [int(x) for x in rng.integers(0, V, 24)]
    c = FastModel(path, n_ctx=64, n_threads=2, device="cpu")
    g = FastModel(path, n_ctx=64, n_threads=2, device="gpu")
    try:
        assert g.on_gpu, g.gpu_note
        for t in tokens:
            a, b = c.forward([t])[0], g.forward([t])[0]
            assert np.abs(a - b).max() < 2e-2 * np.abs(a).max()
            assert int(a.argmax()) == int(b.argmax())
    finally:
        c.close()
        g.close()


def test_auto_takes_the_gpu_and_a_model_too_big_for_shared_memory_stays(tmp_path, monkeypatch):
    from revo.native.fast import FastModel
    assert gpu.choose("auto")["name"] == gpu.choose("gpu")["name"]
    path = _build(tmp_path, np.random.default_rng(9))
    import psutil
    real = psutil.virtual_memory       # the test is not about what is free today
    monkeypatch.setattr("psutil.virtual_memory", lambda: type(
        "V", (), {**real()._asdict(), "available": 8 << 30})())
    m = FastModel(path, n_ctx=64, n_threads=2, device="auto")
    try:
        assert m.on_gpu, m.gpu_note
        with pytest.raises(gpu.GpuUnavailable):
            gpu.shared_memory_fits(type("M", (), {"file": type("F", (), {"paths": [path]})})(),
                                   {"kind": "IntegratedGPU", "name": "x"}) \
                if monkeypatch.setattr("psutil.virtual_memory",
                                       lambda: type("V", (), {"available": 1 << 20})()) is None \
                else None
    finally:
        m.close()

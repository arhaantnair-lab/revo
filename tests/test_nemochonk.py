"""NemoChonk (Mistral 5 Nano, a 95B mixture of experts), checked without its
weights.

A small model in its layout -- same tensor names and settings as the
published file's header -- is written out as a GGUF and run through revo's
engine; the scores are compared with a float64 reading of the same file
written here from the published description of the architecture:

  * three residual streams; each sub-block reads a weighted sum of them
    (then a norm) and writes back through a 3x3 mix plus a weight per stream
  * delta-net layers whose heads are written three times a token (keys and
    values of different widths, one decay, one read) and gated before their norm
  * attention layers with every query head on one key/value head and no
    position encoding
  * layers with a plain feed-forward, with experts, and with neither
  * experts that work on a narrow copy of what the layer read *before*
    attention, chosen by sigmoid score plus a bias, with a shared expert on
    the feed-forward's own input; squared ReLU with a soft cap everywhere

It proves the engine computes that layout, also when the experts are read
from the drive into a few slots. Only a run of the real file proves the real
file."""
import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
from families import Writer  # noqa: E402

from revo.native import corelib  # noqa: E402

pytestmark = pytest.mark.skipif(corelib.load() is None,
                                reason="the compiled core is not built here")

E, H, V = 96, 3, 71                       # width, streams, vocabulary
NH, HD = 4, 32                            # attention: 4 query heads on 1 key head
G, DS, DV, R, KC = 3, 16, 8, 3, 4         # delta-net: heads, key and value width, writes, taps
QD, KD, VD = G * DS, G * DS * R, G * DV * R
CD = QD + KD + VD
LAT, NEXP, NUSED, F, FF = 32, 12, 3, 64, 160
EPS, CLAMP, WSCALE = 1e-5, 16.0, 3.16
#        delta/attention, feed-forward: plain / experts / none
LAYERS = [("d", "plain"), ("d", None), ("a", "moe"), ("d", "moe"),
          ("d", None), ("a", "moe"), ("d", "moe"), ("d", "plain")]
NL = len(LAYERS)
Q8 = gguf.GGMLQuantizationType.Q8_0


def _packed_blocks(rng, typ, shape, spread):
    """Random blocks of a packed format for a tensor of this shape, scaled
    so the weights spread about `spread`, and the weights they stand for."""
    import ctypes
    lib = corelib.load()
    nb, bsz = int(np.prod(shape)) // 256, lib.rc_block_bytes(typ)
    raw = np.frombuffer(rng.bytes(nb * bsz), dtype=np.uint8).reshape(nb, bsz).copy()
    out = np.empty(nb * 256, dtype=np.float32)
    for d in (1.0, None):                 # once to see the spread, once at the right scale
        raw[:, 0:2] = np.frombuffer(np.float16(d or spread / float(out.std())).tobytes(), dtype=np.uint8)
        assert lib.rc_dequant(typ, raw.ctypes.data_as(ctypes.c_void_p), nb,
                              out.ctypes.data_as(ctypes.c_void_p)) == 0
    return (np.ascontiguousarray(raw.reshape(tuple(shape[:-1]) + (shape[-1] // 256 * bsz,))),
            out.astype(np.float64).reshape(shape))


def _build(tmp_path, rng, quantised=False, leave_out="", packed=None, half=0):
    """Write the model. quantised: the expert stacks in a packed format, so
    that they can be read from the drive. packed: (up, down), the formats
    with 256 weights to a block to store the expert stacks in, as random
    blocks (the widths must then be whole blocks). Returns (path, float64
    weights)."""
    w = Writer("nemochonk")
    w.set(block_count=NL, context_length=4096, embedding_length=E,
          feed_forward_length=[FF if f == "plain" else 0 for _, f in LAYERS],
          attention__head_count=NH,
          attention__head_count_kv=[0 if a == "d" else 1 for a, _ in LAYERS],
          rope__freq_base=10000.0, attention__layer_norm_rms_epsilon=EPS,
          attention__key_length=HD, attention__value_length=HD,
          expert_count=NEXP, expert_used_count=NUSED, expert_shared_count=1,
          expert_feed_forward_length=[F if f == "moe" else 0 for _, f in LAYERS],
          expert_weights_scale=WSCALE, expert_weights_norm=True, expert_gating_func=2,
          moe_latent_size=LAT, ssm__conv_kernel=KC, ssm__group_count=G,
          ssm__state_size=DS, ssm__time_step_rank=G, ssm__inner_size=G * DV,
          router_bias_space="score", hyper_connection__count=H)
    W = {}

    def mat(n, *shape, s=None, around=0.0):
        a = (around + rng.standard_normal(shape) * (s or 1.5 / np.sqrt(shape[-1]))).astype(np.float32)
        if leave_out and n.endswith(leave_out):
            return
        if packed and n.endswith("_exps.weight"):
            typ = packed[0 if "_up_" in n else 1]
            raw, W[n] = _packed_blocks(rng, typ, shape, s or 1.5 / np.sqrt(shape[-1]))
            w.tensors.append((n, raw, typ))
            return
        if quantised and n.endswith("_exps.weight"):
            q = gguf.quants.quantize(a, Q8)
            W[n] = gguf.quants.dequantize(q, Q8).astype(np.float64).reshape(shape)
            w.tensors.append((n, q, True))
        elif half and len(shape) == 2 and shape[-1] >= 16 and "hc_" not in n:
            # a full-precision file: 16-bit floats (30 is BF16, 1 is F16)
            if half == 30:
                h = ((a.view(np.uint32) + 0x8000) >> 16).astype(np.uint16)
                W[n] = (h.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            else:
                h = a.astype(np.float16)
                W[n] = h.astype(np.float64)
            w.tensors.append((n, h.view(np.uint8).reshape(shape[0], -1), half))
        else:
            W[n] = a.astype(np.float64)
            w.raw_mat(n, a)

    def vec(n, k, around=1.0, s=0.2):
        mat(n, k, s=s, around=around)

    def streams(p, kind):                 # how a sub-block reads and writes the streams
        vec(p + f"hc_{kind}_read.weight", H, around=1.0 / H, s=0.25)
        vec(p + f"hc_{kind}_write.weight", H, around=1.0, s=0.4)
        mat(p + f"hc_{kind}_mix.weight", H, H, s=0.25)
        if p + f"hc_{kind}_mix.weight" in W:
            W[p + f"hc_{kind}_mix.weight"] += np.eye(H)
            w.tensors[-1] = (w.tensors[-1][0],
                             W[p + f"hc_{kind}_mix.weight"].astype(np.float32), False)
            W[p + f"hc_{kind}_mix.weight"] = w.tensors[-1][1].astype(np.float64)

    mat("token_embd.weight", V, E, s=1.0)
    mat("output.weight", V, E, s=2.0)
    vec("output_norm.weight", E)
    vec("hc_head_read.weight", H, around=1.0 / H, s=0.25)
    for L, (attn, ffn) in enumerate(LAYERS):
        p = f"blk.{L}."
        vec(p + "attn_norm.weight", E)
        streams(p, "attn")
        if attn == "d":
            mat(p + "attn_q.weight", QD, E)
            mat(p + "attn_k.weight", KD, E)
            mat(p + "attn_v.weight", VD, E)
            mat(p + "attn_gate.weight", G * DV, E)
            mat(p + "attn_output.weight", E, G * DV)
            mat(p + "ssm_conv1d.weight", CD, KC, s=0.5)
            mat(p + "ssm_alpha.weight", G, E, s=0.08)
            mat(p + "ssm_beta.weight", G * R, E, s=0.08)
            vec(p + "ssm_a.weight", G, around=-0.6, s=0.15)
            vec(p + "ssm_dt.bias", G, around=0.0, s=0.5)
            vec(p + "ssm_norm.weight", G * DV)
        else:
            mat(p + "attn_q.weight", NH * HD, E)
            mat(p + "attn_k.weight", HD, E)
            mat(p + "attn_v.weight", HD, E)
            mat(p + "attn_output.weight", E, NH * HD)
        if ffn is None:
            continue
        vec(p + "ffn_norm.weight", E)
        streams(p, "ffn")
        if ffn == "plain":
            mat(p + "ffn_up.weight", FF, E, s=4.0 / np.sqrt(E))    # big enough to meet the cap
            mat(p + "ffn_down.weight", E, FF, s=0.3 / np.sqrt(FF))
            continue
        vec(p + "hc_moe_read.weight", H, around=1.0 / H, s=0.25)
        vec(p + "ffn_pre_exp_norm.weight", E)
        mat(p + "ffn_gate_inp.weight", NEXP, E, s=0.25)
        vec(p + "exp_probs_b.bias", NEXP, around=0.0, s=0.3)
        mat(p + "ffn_latent_down.weight", LAT, E)
        mat(p + "ffn_latent_up.weight", E, LAT)
        vec(p + "ffn_routed_norm.weight", LAT)
        mat(p + "ffn_up_exps.weight", NEXP, F, LAT, s=3.0 / np.sqrt(LAT))
        mat(p + "ffn_down_exps.weight", NEXP, LAT, F)
        mat(p + "ffn_up_shexp.weight", F, E, s=3.0 / np.sqrt(E))
        mat(p + "ffn_down_shexp.weight", E, F, s=0.3 / np.sqrt(F))
    return w.write(tmp_path / "tiny-nemochonk.gguf", V, pre="tekken-num3"), W


def _reference(W, tokens, drop=""):
    """The next-token scores after each token, in float64, from the published
    description. drop: leave one feature out, to show the comparison would
    notice (see test_each_feature_matters)."""
    silu = lambda x: x / (1.0 + np.exp(-x))
    sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))

    def rms(x, wt, eps=EPS):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * wt

    def act(u):                           # squared ReLU, softly capped
        if drop != "cap":
            u = CLAMP * np.tanh(u / CLAMP)
        return np.maximum(u, 0.0) ** 2

    def unit(x):
        return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + 1e-6)

    hist = {L: np.zeros((KC - 1, CD)) for L in range(NL)}       # the last inputs of the convolution
    state = {L: np.zeros((G, DS, DS)) for L in range(NL)}       # per head: [value, key]
    keys = {L: [] for L in range(NL)}
    vals = {L: [] for L in range(NL)}
    out = []
    for t in tokens:
        Rs = np.tile(W["token_embd.weight"][t], (H, 1))

        def read(wt, norm):
            return rms(W[wt] @ Rs, W[norm])

        def write(p, kind, update):
            mix = np.eye(H) if drop == "mix" else W[p + f"hc_{kind}_mix.weight"]
            return mix @ Rs + np.outer(W[p + f"hc_{kind}_write.weight"], update)

        for L, (attn, ffn) in enumerate(LAYERS):
            p = f"blk.{L}."
            x = read(p + "hc_attn_read.weight", p + "attn_norm.weight")
            routed = read(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight") \
                if ffn == "moe" and drop != "late" else None
            if attn == "d":
                qkv = np.concatenate([W[p + "attn_q.weight"] @ x, W[p + "attn_k.weight"] @ x,
                                      W[p + "attn_v.weight"] @ x])
                win = np.vstack([hist[L], qkv])                  # oldest first
                hist[L] = win[1:]
                mixed = silu(np.sum(win.T * W[p + "ssm_conv1d.weight"], axis=1))
                q = unit(mixed[:QD].reshape(G, DS))
                k = unit(mixed[QD:QD + KD].reshape(R, G, DS))
                v = np.zeros((R, G, DS))                         # a value is padded to a key's width
                v[:, :, :DV] = mixed[QD + KD:].reshape(R, G, DV)
                beta = sigmoid(W[p + "ssm_beta.weight"] @ x).reshape(R, G)
                gexp = np.log1p(np.exp(W[p + "ssm_alpha.weight"] @ x + W[p + "ssm_dt.bias"])) \
                    * W[p + "ssm_a.weight"]
                o = np.empty((G, DV))
                for g in range(G):
                    M = state[L][g]
                    for s in (range(R) if drop != "rep" else range(1)):
                        if s == 0:                               # decay before the first write only
                            M *= np.exp(gexp[g])
                        M += np.outer((v[s, g] - M @ k[s, g]) * beta[s, g], k[s, g])
                    o[g] = (M @ q[g])[:DV] / np.sqrt(DS)         # read after the last
                o = o * silu(W[p + "attn_gate.weight"] @ x).reshape(G, DV)
                o = rms(o, 1.0).reshape(-1) * W[p + "ssm_norm.weight"]
                a = W[p + "attn_output.weight"] @ o
            else:
                q = (W[p + "attn_q.weight"] @ x).reshape(NH, HD)
                keys[L].append(W[p + "attn_k.weight"] @ x)
                vals[L].append(W[p + "attn_v.weight"] @ x)
                K, Vs = np.stack(keys[L]), np.stack(vals[L])
                att = np.empty((NH, HD))
                for i in range(NH):
                    sc = K @ q[i] / np.sqrt(HD)
                    pr = np.exp(sc - sc.max())
                    att[i] = (pr / pr.sum()) @ Vs
                a = W[p + "attn_output.weight"] @ att.reshape(-1)
            Rs = write(p, "attn", a)
            if ffn is None:
                continue
            x = read(p + "hc_ffn_read.weight", p + "ffn_norm.weight")
            if ffn == "plain":
                f = W[p + "ffn_down.weight"] @ act(W[p + "ffn_up.weight"] @ x)
            else:
                if routed is None:        # "late": read after attention has written
                    routed = read(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight")
                probs = sigmoid(W[p + "ffn_gate_inp.weight"] @ routed)
                choose = probs + (0.0 if drop == "bias" else W[p + "exp_probs_b.bias"])
                idx = np.argsort(-choose)[:NUSED]
                wt = probs[idx]
                wt = wt / max(wt.sum(), 6.103515625e-5) * WSCALE
                lat = W[p + "ffn_latent_down.weight"] @ routed
                up, down = W[p + "ffn_up_exps.weight"], W[p + "ffn_down_exps.weight"]
                mixd = sum(wj * (down[e] @ act(up[e] @ lat)) for wj, e in zip(wt, idx))
                if drop != "routed_norm":
                    mixd = rms(mixd, W[p + "ffn_routed_norm.weight"])
                f = W[p + "ffn_latent_up.weight"] @ mixd
                if drop != "shared":
                    f = f + W[p + "ffn_down_shexp.weight"] @ act(W[p + "ffn_up_shexp.weight"] @ x)
            Rs = write(p, "ffn", f)
        out.append(W["output.weight"] @ read("hc_head_read.weight", "output_norm.weight"))
    return np.stack(out)


def _worst(got, want):
    return float((np.abs(got - want).max(1) / np.abs(want).max(1)).max())


DROPS = ("mix", "routed_norm", "cap", "rep", "bias", "late", "shared")


def test_nemochonk_layout_matches_float64(tmp_path):
    from revo.native.fast import FastModel, can_run
    rng = np.random.default_rng(23)
    path, W = _build(tmp_path, rng)
    ok, why = can_run(path)
    assert ok, why
    tokens = [int(x) for x in rng.integers(0, V, 24)]
    want = _reference(W, tokens)
    m = FastModel(path, n_ctx=64, n_threads=2, device="cpu")
    try:
        assert m.nemo and m.rec and m.is_moe and not m.on_gpu
        assert m.tok.pre_known
        got = []
        for i, t in enumerate(tokens):
            got.append(m.forward([t])[0].astype(np.float64))
            err = np.abs(got[-1] - want[i]).max() / np.abs(want[i]).max()
            assert err < 1e-3, (i, err)        # measured: 4e-5
            assert int(got[-1].argmax()) == int(want[i].argmax()), i
        got = np.stack(got)
        # the comparison would notice any one feature missing
        for drop in DROPS:
            assert _worst(got, _reference(W, tokens, drop)) > 2e-2, drop
        m.reset()
        again = m.forward(tokens)[0].astype(np.float64)       # a prompt read in one call
        assert np.abs(again - want[-1]).max() / np.abs(want[-1]).max() < 1e-3
        # back to the end of that prompt after going on: the running state returns too
        more = m.forward([tokens[0]])[0].astype(np.float64)
        assert m.truncate(len(tokens)) == len(tokens)
        assert np.abs(m.forward([tokens[0]])[0] - more).max() < 1e-5 * np.abs(more).max()
    finally:
        m.close()


@pytest.mark.parametrize("half", [30, 1])
def test_16_bit_matrices_are_multiplied_as_stored(tmp_path, monkeypatch, half):
    """The full-precision file keeps its matrices in 16-bit floats. They are
    used from the file as they are, not expanded to float32 in memory, and
    give the scores of the float64 reference and of the expanded copy."""
    from revo.native import fast
    rng = np.random.default_rng(29)
    path, W = _build(tmp_path, rng, half=half)
    tokens = [int(x) for x in rng.integers(0, V, 16)]
    want = _reference(W, tokens)

    def run():
        m = fast.FastModel(path, n_ctx=64, n_threads=2, device="cpu")
        try:
            mats = list(m._mat.values()) + [m.out]
            return np.stack([m.forward([t])[0] for t in tokens]).astype(np.float64), mats
        finally:
            m.close()
    got, mats = run()
    stored = [x for x in mats if x.half]
    assert len(stored) > 10 and all(x.dense is None and x.resident == 0 for x in stored)
    assert stored[0].ctype == (-2 if half == 30 else -3)
    assert _worst(got, want) < 1e-3
    assert (got.argmax(1) == want.argmax(1)).all()
    monkeypatch.setenv("REVO_HALF", "0")             # expanded to float32, as before
    old, mats = run()
    assert not any(x.half for x in mats)
    assert _worst(got, old) < 1e-4
    # the kernel and its plain form, on widths that are not whole steps
    lib = corelib.load()
    for n in (1, 7, 8, 31, 32, 33, 100, 768):
        a = (rng.standard_normal(n) * 0.3).astype(np.float32)
        x = rng.standard_normal(n).astype(np.float32)
        if half == 30:
            hw = (a.view(np.uint32) >> 16).astype(np.uint16)
            back = (hw.astype(np.uint32) << 16).view(np.float32)
        else:
            hw = a.astype(np.float16)
            back = hw.astype(np.float32)
        ref = float(back.astype(np.float64) @ x.astype(np.float64))
        for plain in (0, 1):
            y = lib.rc_dot16(-2 if half == 30 else -3, hw.ctypes.data, x.ctypes.data, n, plain)
            assert abs(y - ref) < 1e-5 * (1 + abs(ref)) * 10, (n, plain)


def test_each_feature_matters():
    """Leaving any one feature out of the reference moves the scores by far
    more than the engine is allowed to differ: the test above is a test."""
    import pathlib
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(23)
        _, W = _build(pathlib.Path(d), rng)
        tokens = [int(x) for x in rng.integers(0, V, 24)]
    want = _reference(W, tokens)
    for drop in DROPS:
        assert _worst(_reference(W, tokens, drop), want) > 2e-2, drop


@pytest.mark.parametrize("pool", ["1", "0"])
def test_experts_read_from_the_drive_give_the_same_scores(tmp_path, monkeypatch, pool):
    """Held to less RAM than the file, the experts are fetched from the drive
    into a few slots (half of them fit at once): nothing else may change."""
    from revo.native.fast import FastModel
    rng = np.random.default_rng(31)
    path, W = _build(tmp_path, rng, quantised=True)
    tokens = [int(x) for x in rng.integers(0, V, 40)]
    want = _reference(W, tokens)
    got = {}
    for mode in ("memory", "drive"):
        monkeypatch.setenv("REVO_EXPERT_CACHE", "1" if mode == "drive" else "0")
        monkeypatch.setenv("REVO_XC_POOL", pool)
        m = FastModel(path, n_ctx=64, n_threads=2, device="cpu",
                      ram_cap_gb=1e-4 if mode == "drive" else 0)
        try:
            assert bool(m.xc_slots) == (mode == "drive")
            got[mode] = np.concatenate([m.forward([t]) for t in tokens]).astype(np.float64)
            if mode == "drive":
                assert 0 < m.xc_slots < NEXP
                assert len(m._xc) == sum(f == "moe" for _, f in LAYERS)
                hits, misses = m.expert_cache_stats()
                assert misses > m.xc_slots and hits > 0     # experts were fetched and evicted
        finally:
            m.close()
    # which slot an expert sits in sets the order its output is added in:
    # the last bits may differ, nothing more
    assert _worst(got["drive"], got["memory"]) < 1e-4
    assert (got["drive"].argmax(1) == got["memory"].argmax(1)).all()
    # and both are the model. Packed experts round their input to 8 bits,
    # about a percent a token; late in the run that tips a close choice
    # between two experts once, which every later token then carries.
    err = np.abs(got["drive"] - want).max(1) / np.abs(want).max(1)
    assert np.median(err) < 3e-2 and err[:20].max() < 5e-2
    assert (got["drive"].argmax(1) == want.argmax(1)).mean() > 0.9


def test_a_file_with_a_part_missing_or_unknown_is_refused(tmp_path):
    from revo.native.fast import can_run
    rng = np.random.default_rng(5)
    path, _ = _build(tmp_path, rng, leave_out="hc_moe_read.weight")
    ok, why = can_run(path)
    assert not ok and "hc_moe_read" in why
    path, _ = _build(tmp_path, rng, leave_out="blk.3.ffn_routed_norm.weight")
    ok, why = can_run(path)
    assert not ok and "ffn_routed_norm" in why


def test_numbers_are_cut_in_threes_from_the_right():
    from revo.native.tokenizer import _PRE
    import regex
    cut = regex.compile(_PRE["tekken-num3"].stages[0]).findall
    assert cut("x1234567") == ["x", "1", "234", "567"]
    assert cut("12 345") == ["12", " ", "345"]
    assert cut("v1.20345") == ["v", "1", ".", "20", "345"]
    assert regex.compile(_PRE["tekken"].stages[0]).findall("1234") == ["1", "2", "3", "4"]

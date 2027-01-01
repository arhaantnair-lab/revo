"""DeepSeek V4.1: a small model in its layout, against tests/ds41_ref.py (a
float64 reading of DeepSeek's published code).

The small model has every part of the real one: four streams, a window of
raw keys, keys compressed two-to-one and one-to-one by two source layers,
indexers with a candidate stage, two n-gram layers, experts with limits.
Its sizes are chosen so that 48 tokens are enough for the indexer to have to
choose and for the candidate blocks to exclude something.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
gguf = pytest.importorskip("gguf")

import ds41_ref  # noqa: E402
from families import Writer  # noqa: E402

from revo.native import corelib, ds41  # noqa: E402
from revo.native.fast import can_run, load_model  # noqa: E402

pytestmark = pytest.mark.skipif(corelib.load() is None, reason="no compiled core")

V, E, NH, HD, RD, QR = 71, 64, 4, 32, 8, 32
GROUPS, ORANK, WIN, HC = 2, 16, 6, 4
RATIOS = [0, 0, 2, 2, 1, 1, 1]
L = len(RATIOS)
KV_SRC, IX_SRC, CAND = [2, 4], [2, 4, 6], 4
IX_NH, IX_HD, TOPK, CBLOCKS, CSIZE = 4, 32, 5, 3, 2
NEXP, NUSED, FF, WSCALE, LIM = 8, 2, 32, 1.5, 3.0
ENG, NGRAM, EHEADS, EDIM, CVOCAB = [1, 4], 3, 2, 32, 50
PRIMES = [53, 59, 61, 67, 71, 73, 79, 83]
EPS = 1e-20
Q8 = gguf.GGMLQuantizationType.Q8_0


def _build(tmp_path, rng, quantised=False, leave_out="", table_apart=False):
    offs = [int(x) for x in np.cumsum([0] + PRIMES[:-1])]
    mult = [int(x) * 2 + 1 for x in rng.integers(1, 1 << 28, size=len(ENG) * NGRAM)]
    tmap = [int(x) for x in rng.integers(0, CVOCAB, size=V)]
    w = Writer("deepseek41")
    w.set(block_count=L, context_length=4096, embedding_length=E,
          attention__head_count=NH, attention__head_count_kv=1,
          attention__key_length=HD, attention__value_length=HD,
          rope__dimension_count=RD, rope__freq_base=10000.0,
          rope__scaling__type="yarn", rope__scaling__factor=4.0,
          rope__scaling__original_context_length=16,
          rope__scaling__yarn_beta_fast=32.0, rope__scaling__yarn_beta_slow=1.0,
          attention__layer_norm_rms_epsilon=EPS, attention__q_lora_rank=QR,
          attention__sliding_window=WIN, attention__output_group_count=GROUPS,
          attention__output_lora_rank=ORANK,
          attention__compress_ratios=RATIOS + [0],
          attention__compress_rope_freq_base=400.0,
          attention__kv_source_layers=KV_SRC,
          attention__indexer__source_layers=IX_SRC,
          attention__indexer__head_count=IX_NH, attention__indexer__key_length=IX_HD,
          attention__indexer__top_k=TOPK,
          attention__indexer__candidate_source_layer=CAND,
          attention__indexer__candidate_top_k_blocks=CBLOCKS,
          attention__indexer__candidate_block_size=CSIZE,
          expert_count=NEXP, expert_used_count=NUSED, expert_shared_count=1,
          expert_feed_forward_length=FF, expert_gating_func=4,
          expert_weights_scale=WSCALE, expert_weights_norm=True,
          swiglu_clamp_exp=[LIM] * L, swiglu_clamp_shexp=[LIM] * L,
          hyper_connection__count=HC, hyper_connection__sinkhorn_iterations=20,
          hyper_connection__epsilon=1e-6,
          ple__layers=ENG, ple__ngram_size=NGRAM, ple__heads_per_ngram=EHEADS,
          ple__layer_multipliers=mult, ple__head_offsets=offs,
          ple__head_vocab_sizes=PRIMES, embedding_length_per_layer_input=EDIM,
          engram__token_map=tmap, engram__pad_token_id=2,
          engram__compressed_vocab_size=CVOCAB)
    W = {}

    def mat(n, *shape, s=None, around=0.0):
        a = (around + rng.standard_normal(shape) * (s or 1.5 / np.sqrt(shape[-1]))).astype(np.float32)
        if leave_out and n.endswith(leave_out):
            return
        if quantised and n.endswith("_exps.weight"):
            q = gguf.quants.quantize(a, Q8)
            W[n] = gguf.quants.dequantize(q, Q8).astype(np.float64).reshape(shape)
            w.tensors.append((n, q, True))
        else:
            W[n] = a.astype(np.float64)
            w.raw_mat(n, a)

    vec = lambda n, k, around=1.0, s=0.2: mat(n, k, s=s, around=around)
    mat("token_embd.weight", V, E, s=1.0)
    mat("output.weight", V, E)
    vec("output_norm.weight", E)
    if table_apart:
        # cut-down builds publish the table as a file of its own
        table = (rng.standard_normal((sum(PRIMES), EDIM))).astype(np.float32)
        W[ds41.TABLE] = table.astype(np.float64)
        t = Writer("deepseek41")
        t.set(block_count=L, split__count=6)
        t.raw_mat(ds41.TABLE, table)
        t.write(tmp_path / "DS-Engram-F32.gguf", V)
    else:
        mat(ds41.TABLE, sum(PRIMES), EDIM, s=1.0)
    for l in range(L):
        p = f"blk.{l}."
        mat(p + "attn_q_a.weight", QR, E)
        vec(p + "attn_q_a_norm.weight", QR)
        mat(p + "attn_q_b.weight", NH * HD, QR, s=4.0 / np.sqrt(QR))
        mat(p + "attn_kv.weight", HD, E)
        vec(p + "attn_kv_a_norm.weight", HD)
        if table_apart:                 # and store this one as a stack
            mat(p + "attn_output_a.weight", GROUPS, ORANK, NH * HD // GROUPS)
            W[p + "attn_output_a.weight"] = W[p + "attn_output_a.weight"].reshape(
                GROUPS * ORANK, NH * HD // GROUPS)
        else:
            mat(p + "attn_output_a.weight", GROUPS * ORANK, NH * HD // GROUPS)
        mat(p + "attn_output_b.weight", E, GROUPS * ORANK)
        vec(p + "attn_sinks.weight", NH, around=0.0, s=1.0)
        vec(p + "attn_norm.weight", E)
        vec(p + "ffn_norm.weight", E)
        for kind in ("attn", "ffn"):
            mat(p + f"hc_{kind}_fn.weight", (2 + HC) * HC, HC * E, s=1.0 / np.sqrt(HC * E))
            vec(p + f"hc_{kind}_base.weight", (2 + HC) * HC, around=0.0, s=0.8)
            vec(p + f"hc_{kind}_scale.weight", 3, around=1.0, s=0.3)
        mat(p + "ffn_gate_inp.weight", NEXP, E, s=2.0 / np.sqrt(E))
        vec(p + "exp_probs_b.bias", NEXP, around=0.0, s=0.3)
        mat(p + "ffn_gate_exps.weight", NEXP, FF, E, s=3.0 / np.sqrt(E))
        mat(p + "ffn_up_exps.weight", NEXP, FF, E, s=3.0 / np.sqrt(E))
        mat(p + "ffn_down_exps.weight", NEXP, E, FF)
        mat(p + "ffn_gate_shexp.weight", FF, E, s=3.0 / np.sqrt(E))
        mat(p + "ffn_up_shexp.weight", FF, E, s=3.0 / np.sqrt(E))
        mat(p + "ffn_down_shexp.weight", E, FF)
        if l in KV_SRC:
            mat(p + "attn_compressor_kv.weight", HD, E)
            vec(p + "attn_compressor_norm.weight", HD)
            if RATIOS[l] > 1:
                mat(p + "attn_compressor_gate.weight", HD, E)
            mat(p + "indexer.attn_k.weight", IX_HD, HD)
            vec(p + "indexer.k_norm.weight", IX_HD)
        if l in IX_SRC:
            mat(p + "indexer.attn_q_b.weight", IX_NH * IX_HD, QR)
            mat(p + "indexer.proj.weight", IX_NH, E, s=1.0, around=0.3)
        if l in ENG:
            mat(p + "engram_kv.weight", (HC + 1) * E, (NGRAM - 1) * EHEADS * EDIM)
            mat(p + "engram_gate.weight", HC, E, s=0.3, around=1.0)
    cfg = dict(
        n_layers=L, dim=E, n_heads=NH, head_dim=HD, rope_head_dim=RD, norm_eps=EPS,
        window_size=WIN, compress_ratios=RATIOS, kv_source_layers=KV_SRC,
        index_source_layers=IX_SRC, compress_rope_theta=400.0, rope_theta=10000.0,
        original_seq_len=16, rope_factor=4.0, beta_fast=32.0, beta_slow=1.0,
        index_n_heads=IX_NH, index_head_dim=IX_HD, index_topk=TOPK,
        candidate_source_layer=CAND, candidate_topk_blocks=CBLOCKS,
        candidate_block_size=CSIZE, hc_mult=HC, hc_sinkhorn_iters=20, hc_eps=1e-6,
        o_groups=GROUPS, o_lora_rank=ORANK, n_activated_experts=NUSED,
        route_scale=WSCALE, swiglu_limit=LIM, engram_layer_ids=ENG,
        engram_max_ngram_size=NGRAM, engram_n_heads=EHEADS, engram_token_map=tmap,
        engram_pad_id=2, engram_multipliers=mult, engram_primes=PRIMES,
        engram_offsets=offs)
    return w.write(tmp_path / "ds41.gguf", V), W, cfg


def _reference(W, cfg, tokens):
    ref = ds41_ref.Ref(cfg, W, lambda ids: W[ds41.TABLE][ids])
    return np.stack([ref.step(t) for t in tokens]), ref


def _err(got, want):
    return np.abs(got - want).max(-1) / np.abs(want).max(-1)


def test_the_small_floats_round_as_published():
    """8-bit and 4-bit floats, against the grids written out value by value."""
    lib = corelib.load()
    rng = np.random.default_rng(3)
    for scale in (1e-3, 0.3, 40.0):
        x = (rng.standard_normal(32 * 50) * scale).astype(np.float32)
        x[::7] = 0.0
        for group, bits, s8, want in (
                (32, 8, 0, lambda v: ds41_ref.q8(v)),
                (32, 4, 0, lambda v: ds41_ref.q4(v, 32, False)),
                (16, 4, 1, lambda v: ds41_ref.q4(v, 16, True))):
            y = x.copy()
            assert lib.rc_ds_round(y.ctypes.data, y.size, group, bits, s8) == 0
            assert np.array_equal(y.astype(np.float64), want(x.astype(np.float64)))
    # ties go to the even mantissa
    assert ds41_ref.to_fp4(np.array([0.25, 0.75, 2.5, 5.0])).tolist() == [0.0, 1.0, 2.0, 4.0]


def test_layout_matches_float64(tmp_path):
    rng = np.random.default_rng(11)
    path, W, cfg = _build(tmp_path, rng)
    assert can_run(path) == (True, ""), can_run(path)
    tokens = [int(t) for t in rng.integers(0, V, size=48)]
    want, ref = _reference(W, cfg, tokens)
    m = load_model(path, n_ctx=256)
    try:
        got = np.stack([m.forward([t])[0] for t in tokens]).astype(np.float64)
        err = _err(got, want)
        # what the model keeps is rounded to 4-bit floats, so a difference in
        # the last bit now and then lands on the other side of a rounding
        assert np.median(err) < 1e-4, err
        assert err.max() < 5e-2, err
        assert (got.argmax(-1) == want.argmax(-1)).mean() > 0.95
        assert m.pos == len(tokens)

        # going back a little, and reading the rest as one prompt
        assert m.truncate(40) == 40
        again = m.forward(tokens[40:], all_logits=True).astype(np.float64)
        assert np.abs(again - got[40:]).max() < 1e-5
        # going back further than the keys kept: to the copy made by the prompt
        m.reset()
        m.forward(tokens[:30])
        one = m.forward(tokens[30:31])[0].astype(np.float64)
        assert m.truncate(30) == 30
        assert np.abs(m.forward(tokens[30:31])[0] - one).max() < 1e-5
    finally:
        m.close()


def test_going_back_past_the_kept_keys_uses_a_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(ds41, "RING", 2 * WIN)
    rng = np.random.default_rng(5)
    path, W, cfg = _build(tmp_path, rng)
    tokens = [int(t) for t in rng.integers(0, V, size=44)]
    m = load_model(path, n_ctx=256)
    try:
        m.forward(tokens[:20])                    # copies at 16 and 20
        straight = np.stack([m.forward([t])[0] for t in tokens[20:]])
        assert m.truncate(22) == 20               # 22's keys are written over
        again = np.stack([m.forward([t])[0] for t in tokens[20:]])
        assert np.abs(again - straight).max() < 1e-5
        assert m.truncate(43) == 43               # one back is still there
        assert m.truncate(3) == 0
    finally:
        m.close()


def test_experts_read_from_the_drive_give_the_same_scores(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    path, W, cfg = _build(tmp_path, rng, quantised=True)
    tokens = [int(t) for t in rng.integers(0, V, size=32)]
    want, ref = _reference(W, cfg, tokens)
    m = load_model(path, n_ctx=128)
    try:
        assert not m.xc_on
        ram = np.stack([m.forward([t])[0] for t in tokens])
    finally:
        m.close()
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1")
    m = load_model(path, n_ctx=128, ram_cap_gb=1e-4)
    try:
        assert m.xc_on and 0 < m.xc_slots < NEXP
        drive = np.stack([m.forward([t])[0] for t in tokens])
        hits, misses = m.expert_cache_stats()
        assert misses > 0
    finally:
        m.close()
    assert np.abs(drive - ram).max() < 1e-4 * np.abs(ram).max()
    # The packed kernels round a matrix's input to 8 bits (about half a
    # percent on one expert layer), and this small random model then drifts:
    # one differently rounded 4-bit key or a different pick by an indexer is
    # a different model state. So only the first token is held to the
    # reference here; the float32 file above is held to it throughout.
    err = _err(ram.astype(np.float64), want)
    assert err[0] < 5e-2, err


def test_the_table_can_be_a_file_of_its_own(tmp_path, monkeypatch):
    """The cut-down builds: the model in one file, the n-gram table in
    another beside it (or named by REVO_PLE), a matrix stored as a stack."""
    rng = np.random.default_rng(23)
    path, W, cfg = _build(tmp_path, rng, table_apart=True)
    assert can_run(path) == (True, ""), can_run(path)
    tokens = [int(t) for t in rng.integers(0, V, size=24)]
    want, _ = _reference(W, cfg, tokens)
    for drive in ("0", "1"):             # in memory, and read from the drive
        monkeypatch.setenv("REVO_EXPERT_CACHE", drive)
        m = load_model(path, n_ctx=256)
        try:
            got = np.stack([m.forward([t])[0] for t in tokens]).astype(np.float64)
            assert np.median(_err(got, want)) < 1e-4
        finally:
            m.close()
    monkeypatch.delenv("REVO_EXPERT_CACHE")

    # moved away, the model says what is missing; named, it is found again
    away = tmp_path / "elsewhere"
    away.mkdir()
    table = away / "table.gguf"
    (tmp_path / "DS-Engram-F32.gguf").replace(table)
    ok, why = can_run(path)
    assert not ok and "table" in why
    monkeypatch.setenv("REVO_PLE", str(table))
    assert can_run(path) == (True, "")
    # a file that is not the table is passed over
    monkeypatch.setenv("REVO_PLE", str(path))
    assert not can_run(path)[0]


def test_the_hub_fetches_the_table_with_the_model(monkeypatch):
    from revo import hub
    tree = [
        {"path": "CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B-63.5GB-IQ1_M.gguf",
         "size": 63_523_932_416},
        {"path": "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf", "size": 110_595_290_720},
        {"path": "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf", "size": 972_208_096},
    ]
    monkeypatch.setattr(hub, "fetch_tree", lambda *a, **k: tree)
    files = hub.list_ggufs("someone/CodeSmith")
    assert [f.quant for f in files] == ["iq1_m"]
    f = files[0]
    assert f.shards == [tree[0]["path"], tree[1]["path"]] and f.path == tree[0]["path"]
    assert f.size == tree[0]["size"] + tree[1]["size"] and f.table_size == tree[1]["size"]
    assert not hub.is_table("DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00005-of-00005.gguf")
    assert not hub.is_table("Simple-7B-Q4_K_M.gguf")


def test_a_file_with_a_part_missing_is_refused(tmp_path):
    rng = np.random.default_rng(1)
    for part in ("indexer.attn_k.weight", "engram_kv.weight", "hc_ffn_fn.weight",
                 ds41.TABLE):
        path, _, _ = _build(tmp_path, rng, leave_out=part)
        ok, why = can_run(path)
        assert not ok and why, part


def test_its_tool_calls_are_read():
    """Several calls in one block, text taken as it is, the rest as JSON."""
    from revo.engine.core import DSML, CoreEngine, StreamSplitter
    text = (f'think</think>\n\nOk.\n\n<{DSML} calls>\n<{DSML} invoke name="write_file">\n'
            f'<{DSML} parameter name="path" string="true">a.py</{DSML} parameter>\n'
            f'<{DSML} parameter name="content" string="true">if x < 2:\n    y = "</p>"\n'
            f'</{DSML} parameter>\n<{DSML} parameter name="force" string="false">true'
            f'</{DSML} parameter>\n</{DSML} invoke>\n<{DSML} invoke name="read_file">\n'
            f'<{DSML} parameter name="limit" string="false">20</{DSML} parameter>\n'
            f'</{DSML} invoke>\n</{DSML} calls>')
    sp = StreamSplitter(thinking=True)
    out = []
    for i in range(0, len(text), 3):              # tags arrive in pieces
        out += sp.feed(text[i:i + 3])
    out += sp.flush()
    import json
    assert [c["name"] for c in sp.calls] == ["write_file", "read_file"]
    assert json.loads(sp.calls[0]["arguments"]) == {
        "path": "a.py", "content": 'if x < 2:\n    y = "</p>"\n', "force": True}
    assert json.loads(sp.calls[1]["arguments"]) == {"limit": 20}
    assert "".join(t for k, t in out if k == "text").strip() == "Ok."
    # for its template, true stays a value: it asks each argument if it is text
    msgs = [{"role": "assistant", "tool_calls": [
        {"id": "1", "function": {"name": "f", "arguments": '{"a": true}'}}]}]
    kept = CoreEngine._for_template(msgs, words=False)[0]["tool_calls"][0]["function"]
    assert kept["arguments"]["a"] is True


def test_guessed_tokens_go_through_in_one_pass(tmp_path, monkeypatch):
    """Several tokens to a pass, the later ones guesses: the bits of one
    token at a time, a wrong guess leaves nothing behind, and a prompt read
    eight tokens to a pass ends where one read token by token does."""
    from revo.native import draft
    rng = np.random.default_rng(17)
    path, W, cfg = _build(tmp_path, rng)
    tokens = [int(t) for t in rng.integers(0, V, size=44)]
    a, b = load_model(path, n_ctx=256), load_model(path, n_ctx=256)
    try:
        assert b.can_multi() and b.multi_max() >= 4
        monkeypatch.setattr(a, "batch", 1)
        la = a.forward(tokens[:30])[0].astype(np.float64)
        lb = b.forward(tokens[:30])[0].astype(np.float64)       # 8 to a pass
        assert np.array_equal(lb, la)
        one = np.stack([a.forward([t])[0] for t in tokens[30:38]]).astype(np.float64)

        rows = b.decode_multi(tokens[30:34]).astype(np.float64)
        assert rows.shape == (4, V) and b.pos == 31 and b.multi_pending() == 3
        assert np.array_equal(rows, one[:4])
        b.multi_accept()
        assert b.pos == 32 and b.multi_pending() == 2
        # the next guess was wrong: the model goes on from its own token
        b.multi_drop()
        assert b.multi_pending() == 0
        rest = np.stack([b.forward([t])[0] for t in tokens[32:38]]).astype(np.float64)
        assert np.array_equal(rest, one[2:])
        assert b.pos == a.pos == 38
        assert b.truncate(34) == 34 and a.truncate(34) == 34
        assert np.array_equal(b.forward(tokens[34:36]), a.forward(tokens[34:36]))

        # generating with guesses from the conversation itself
        def generate(m, spec=None):
            m.reset()
            lg = m.forward(tokens[:12] + tokens[:8])
            out = []
            for _ in range(24):
                out.append(int(np.argmax(lg[-1])))
                lg = spec.step(out[-1]) if spec else m.forward([out[-1]])
            if spec:
                spec.finish()
            return out
        plain = generate(a)
        assert isinstance(b.make_drafter(lookup=True), draft.LookupDrafter)

        class Knows(draft.Drafter):               # right twice, then wrong once
            def propose(self, token, n):
                at = b.pos - 20 + 1
                return [t if (at + i) % 3 else (t + 1) % V
                        for i, t in enumerate(plain[at:at + n])]
        for ahead in (1, 3):
            spec = draft.Speculator(b, Knows(), ahead)
            assert generate(b, spec) == plain
            assert b.pos == 20 + 24
            st = spec.stats()
            assert 0 < st["accepted"] < st["proposed"]
    finally:
        a.close(); b.close()


def test_a_model_larger_than_memory_gets_a_range_not_a_zero():
    """Experts partly from the drive: the plan says the slowest and the
    fastest it can be, and a smaller file is faster at both ends."""
    from revo import hw as H, models as M
    hw = H.HW(ram_mb=16384, ram_available_mb=14000, nvme=True, bandwidth_gbs=68.3)
    spec = M.ModelSpec("big", "x/y", 95.2, 6.7, 40, n_experts=512, n_experts_used=10)
    lo, hi, share = M._slots_tps(hw, spec, 26.8, 14.0)
    lo2, hi2, share2 = M._slots_tps(hw, spec, 41.4, 14.0)
    assert 0 < lo < hi and 0 < share < 1
    assert lo2 < lo and hi2 < hi and share2 < share
    # all of it in memory: the two ends meet
    a, b, s = M._slots_tps(hw, spec, 26.8, 64.0)
    assert s == 1.0 and abs(a - b) < 1e-9

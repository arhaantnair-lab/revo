"""/filectx: the model's window held in a file instead of memory."""
import asyncio
from types import SimpleNamespace

import numpy as np

from test_glm import _build, VOCAB


def _model(tmp_path, n_ctx=32):
    from revo.native.fast import FastModel
    first, _ = _build(tmp_path, np.random.default_rng(3))
    return FastModel(first, n_ctx=n_ctx, n_threads=2), first


def test_moving_the_cache_to_a_file_and_back_changes_no_answer(tmp_path):
    from revo.native.fast import FastModel
    rng = np.random.default_rng(5)
    toks = [int(t) for t in rng.integers(0, VOCAB, 60)]
    m, first = _model(tmp_path)                 # a window of 32
    ref = FastModel(first, n_ctx=64, n_threads=2)
    assert ref.n_ctx == 64 and m.n_ctx == 32
    want = [ref._decode_one(t)[0].copy() for t in toks]

    got = [m._decode_one(t)[0].copy() for t in toks[:20]]
    folder = tmp_path / "ctx"
    assert m.recache(64, folder) == 64 and m.cache_in_file      # mid-conversation
    assert isinstance(m.kq, np.memmap) and (folder / "kq.npy").exists()
    assert m.pos == 20
    got += [m._decode_one(t)[0].copy() for t in toks[20:45]]   # past the old 32
    assert m.recache(64, None) == 64 and not m.cache_in_file
    assert not folder.exists()                                  # the file is gone
    got += [m._decode_one(t)[0].copy() for t in toks[45:]]
    for a, b in zip(want, got):
        assert np.array_equal(a, b)
    m.close()


def test_limits_and_cleanup(tmp_path):
    m, _ = _model(tmp_path)
    import pytest
    assert m.max_window() == 64             # this model's own limit
    folder = tmp_path / "ctx"
    assert m.recache(10**9, folder) == 64
    for t in range(20):
        m._decode_one(t)
    assert m.recache(4, None) == 21         # never smaller than what is held
    m._decode_one(1)
    with pytest.raises(ValueError, match="full"):
        m._decode_one(1)                    # refused, not written past the end
    m.recache(64, folder)
    m.close()
    assert not folder.exists()


def test_the_engine_and_the_command(tmp_path, monkeypatch):
    from revo import cli, ui
    from revo.config import Config
    from revo.context import ContextManager
    from revo.engine.core import CoreEngine
    from revo.engine.base import GenParams
    monkeypatch.setenv("REVO_HOME", str(tmp_path / "home"))
    first, _ = _build(tmp_path, np.random.default_rng(3))

    async def go():
        eng = CoreEngine(SimpleNamespace(ctx=256), first, Config(), n_ctx=256, threads=2)
        await eng.start()
        await asyncio.to_thread(eng.model.recache, 32, None)   # start small
        eng.model.tok.encode = lambda text, **kw: [5, 9, 17, 3, 11, 20]

        async def reply():
            out = ""
            async for ch in eng.chat([{"role": "user", "content": "x"}],
                                     GenParams(max_tokens=10, temperature=0.0)):
                out += (ch.text or "") + (ch.reasoning or "")
            return out
        base = await reply()
        plan = eng.file_ctx_plan()
        assert plan["ok"] and plan["tokens"] == 64
        agent = SimpleNamespace(engine=eng, ctx=ContextManager(256))
        said = []
        monkeypatch.setattr(ui, "ok", lambda m_, *a, **k: said.append(str(m_)))
        monkeypatch.setattr(ui, "info", lambda m_, *a, **k: said.append(str(m_)))
        monkeypatch.setattr(ui, "error", lambda m_, *a, **k: said.append("ERR " + str(m_)))
        await cli._slash(agent, None, Config(), "/filectx", None)
        assert eng.model.cache_in_file and eng.n_ctx == 64 and eng.model.n_ctx == 64
        assert any("held in a file" in s for s in said)
        eng._cached = []                                   # read it again from scratch
        eng.model.reset()
        assert await reply() == base
        await cli._slash(agent, None, Config(), "/filectx status", None)
        assert "held in a file" in said[-1]
        await cli._slash(agent, None, Config(), "/filectx off", None)
        assert not eng.model.cache_in_file
        assert await reply() == base
        await cli._slash(agent, None, Config(), "/filectx many", None)
        assert said[-1].startswith("ERR usage")
        await cli._slash(agent, None, Config(), "/filectx", None)
        folder = eng.model._cache_dir
        assert folder.exists()
        await eng.stop()
        assert not folder.exists()
    asyncio.run(go())


def test_a_remote_engine_is_told_no(monkeypatch):
    from revo import cli, ui
    from revo.config import Config
    said = []
    monkeypatch.setattr(ui, "error", lambda m_, *a, **k: said.append(str(m_)))
    agent = SimpleNamespace(engine=SimpleNamespace(), ctx=None)
    asyncio.run(cli._slash(agent, None, Config(), "/filectx", None))
    assert "this computer's engine" in said[0]


def _dead_pid():
    import psutil
    dead = max(psutil.pids()) + 4321
    while psutil.pid_exists(dead):
        dead += 1
    return dead


def _engine(first, home, monkeypatch):
    from revo.config import Config
    from revo.engine.core import CoreEngine
    monkeypatch.setenv("REVO_HOME", str(home))
    return CoreEngine(SimpleNamespace(ctx=256), first, Config(), n_ctx=256, threads=2)


async def _say(eng, prompt_ids, n=8):
    from revo.engine.base import GenParams
    eng.model.tok.encode = lambda text, **kw: list(prompt_ids)
    out, done = "", None
    async for ch in eng.chat([{"role": "user", "content": "x"}],
                             GenParams(max_tokens=n, temperature=0.0)):
        out += (ch.text or "") + (ch.reasoning or "")
        if ch.done:
            done = ch
    return out, done


def test_a_session_window_survives_a_quit_and_is_taken_up_again(tmp_path, monkeypatch):
    """Quit with /filectx on, start again with the same session: the tokens
    already read are there, nothing is read twice, and the answer that
    follows is the one an uninterrupted session gives."""
    first, _ = _build(tmp_path, np.random.default_rng(3))
    home = tmp_path / "home"
    p1 = [5, 9, 17, 3, 11, 20]

    async def go():
        # the uninterrupted session, for comparison
        ref = _engine(first, home, monkeypatch)
        await ref.start()
        a1, _ = await _say(ref, p1)
        seen = list(ref._cached)
        p2 = seen + [7, 8]
        a2, _ = await _say(ref, p2)
        await ref.stop()

        e1 = _engine(first, home, monkeypatch)
        await e1.start()
        await e1.set_file_ctx(True, 0, session="sess-1")
        assert (await _say(e1, p1))[0] == a1
        folder = e1._fctx_home
        await e1.stop()                                   # a clean quit
        left = sorted(q.name for q in folder.iterdir())
        assert left == ["meta.json", "state.kv"]          # small, and still there

        e2 = _engine(first, home, monkeypatch)
        await e2.start()
        took = await e2.resume_file_ctx("sess-1")
        assert took == {"tokens": len(seen), "window": 64}
        assert e2.model.cache_in_file and e2._cached == seen
        out, done = await _say(e2, p2)
        assert out == a2
        assert done.timings["cache_n"] == len(seen)       # none of it read again
        await e2.stop()
        assert (folder / "meta.json").is_file()           # and resumable again

        e3 = _engine(first, home, monkeypatch)
        await e3.start()
        assert (await e3.resume_file_ctx("sess-1"))["tokens"] > len(seen)
        assert await e3.resume_file_ctx("no-such-session") == {}
        await e3.set_file_ctx(False)                      # /filectx off deletes it
        assert not folder.exists()
        await e3.stop()
    asyncio.run(go())


def test_a_session_window_survives_a_crash(tmp_path, monkeypatch):
    """Killed mid-session: the full-size files and the record written after
    the last reply are still there, and the next start takes them up."""
    import os
    first, _ = _build(tmp_path, np.random.default_rng(3))
    home = tmp_path / "home"
    p1 = [5, 9, 17, 3, 11, 20]

    async def go():
        ref = _engine(first, home, monkeypatch)
        await ref.start()
        await _say(ref, p1)
        seen = list(ref._cached)
        a2, _ = await _say(ref, seen + [7, 8])
        await ref.stop()

        e1 = _engine(first, home, monkeypatch)
        await e1.start()
        await e1.set_file_ctx(True, 0, session="sess-2")
        await _say(e1, p1)
        folder = e1._fctx_home
        # the crash: no stop(), the process is simply gone
        e1.model.keep_cache_files = True
        e1.model.close()
        e1.model = None
        (folder / "owner.pid").write_text(str(_dead_pid()))
        assert (folder / "meta.json").is_file()
        assert any(q.is_dir() for q in folder.iterdir())  # the full-size files

        e2 = _engine(first, home, monkeypatch)
        await e2.start()                                  # the start-up sweep runs here
        assert folder.exists()                            # ... and leaves it alone
        took = await e2.resume_file_ctx("sess-2")
        assert took["tokens"] == len(seen)
        out, done = await _say(e2, seen + [7, 8])
        assert out == a2 and done.timings["cache_n"] == len(seen)
        await e2.stop()
    asyncio.run(go())


def test_another_models_window_is_not_taken_up(tmp_path, monkeypatch):
    import json
    first, _ = _build(tmp_path, np.random.default_rng(3))
    home = tmp_path / "home"

    async def go():
        e1 = _engine(first, home, monkeypatch)
        await e1.start()
        await e1.set_file_ctx(True, 0, session="sess-3")
        await _say(e1, [5, 9, 17])
        folder = e1._fctx_home
        await e1.stop()
        meta = json.loads((folder / "meta.json").read_text())
        meta["size"] += 1                                 # a different file
        (folder / "meta.json").write_text(json.dumps(meta))
        e2 = _engine(first, home, monkeypatch)
        await e2.start()
        assert await e2.resume_file_ctx("sess-3") == {}
        assert not e2.model.cache_in_file and e2.model.pos == 0
        await e2.stop()
    asyncio.run(go())


def test_the_sweep_keeps_sessions_and_bounds_the_disk(tmp_path, monkeypatch):
    import os
    import time
    from revo.engine.core import CoreEngine
    monkeypatch.setenv("REVO_HOME", str(tmp_path / "home"))
    from revo.config import revo_home
    root = revo_home() / "state" / "filectx"
    now = time.time()

    def make(name, age_days=0, meta=True, owner=0):
        d = root / name
        d.mkdir(parents=True)
        (d / "state.kv").write_bytes(b"x" * 100)
        if meta:
            (d / "meta.json").write_text("{}")
            t = now - age_days * 86400
            os.utime(d / "meta.json", (t, t))
        if owner:
            (d / "owner.pid").write_text(str(owner))
        return d
    recent = [make(f"s{i}", age_days=i) for i in range(8)]      # 8 sessions
    old = make("ancient", age_days=45)
    nameless_dead = make(f"pid-{_dead_pid()}-abc", meta=False, owner=_dead_pid())
    mine = make("in-use", age_days=40, owner=os.getpid())
    removed = CoreEngine.sweep_file_ctx()
    assert all(d.exists() for d in recent[:6])            # the newest six stay
    assert not recent[6].exists() and not recent[7].exists()
    assert not old.exists() and not nameless_dead.exists()
    assert mine.exists()                                  # in use: never touched
    assert removed == 4

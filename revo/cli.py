"""revo command line."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

from . import __version__, bench as bench_mod, hub, models as M, profiles
from .config import Config, ensure_dirs, models_dir, revo_home
from .context import ContextManager
from .engine.base import GenParams
from .engine.remote import RemoteEngine
from .hw import detect, measure_bandwidth, summary as hw_summary
from .memory import ArtifactStore, Memory
from .router import Router
from .tools import load_all
from . import ui


# ---------------------------------------------------------------------------
# shared setup
# ---------------------------------------------------------------------------
def _session_id(args=None) -> tuple[str, bool]:
    """(session id, resuming). --resume names one, --continue takes the last."""
    want = (getattr(args, "resume", "") or "") if args else ""
    if want:
        return want, True
    if args is not None and getattr(args, "continue_", False):
        from .memory import Memory
        probe = Memory("_lookup", register=False)
        try:
            last = probe.latest_session(os.getcwd()) or probe.latest_session()
        finally:
            probe.close()
        if last:
            return last, True
        ui.warn("no earlier session to continue; starting a new one")
    return time.strftime("%Y%m%d-%H%M%S"), False


def ram_need_gb(plan) -> float:
    """What the plan occupies in system RAM (the rest is on a GPU)."""
    vram = float(getattr(plan.placement, "vram_gb", 0.0) or 0.0)
    return max(0.5, plan.total_gb - vram)


def fits_alternatives(hw, cfg, free_gb: float, exclude: str = "") -> list:
    """Downloaded models that fit in `free_gb`, most capable first."""
    out = []
    for m in M.REGISTRY.values():
        if m.alias == exclude or m.kind not in ("chat", "coder"):
            continue
        if hub.find_local_spec(m) is None:
            continue
        try:
            p = M.plan(hw, model=m.alias, cfg=cfg, offline=True)
        except Exception:
            continue
        if ram_need_gb(p) + 0.6 <= free_gb:
            out.append((m.capability, m.alias, p))
    out.sort(key=lambda t: -t[0])
    return [(a, p) for _, a, p in out]


def warn_if_it_will_not_fit(plan, hw, cfg, need_gb: float = 0.0) -> bool:
    """Say so, before the wait, when the model will run from swap."""
    from .hw import fit_now
    fit = fit_now(need_gb or ram_need_gb(plan), hw)
    if fit["fits"]:
        return False
    ui.warn(f"{plan.model.alias} needs {fit['need_gb']:.1f} GB of RAM and "
            f"{fit['free_gb']:.1f} GB is free right now.")
    ui.console.print(
        f"   It will still run, but from swap: expect a fraction of the usual "
        f"~{plan.predicted_tps:.0f} tok/s and a long first reply.")
    if fit["hogs"]:
        ui.console.print(
            "   Freeing " + f"{fit['short_gb']:.1f} GB fixes it. Largest now: "
            + ", ".join(f"{n} {g:.1f} GB" for n, g in fit["hogs"]))
    alts = fits_alternatives(hw, cfg, fit["free_gb"], exclude=plan.model.alias)
    if alts:
        a, p = alts[0]
        ui.console.print(
            f"   Fits as things are: [bold]revo -m {a}[/] "
            f"({ram_need_gb(p):.1f} GB, ~{p.predicted_tps:.0f} tok/s)")
    return True


# Experts per token that were measured against the model's own count and
# kept. Only models tested here are listed; nothing is assumed for the rest.
#   qwen3-30b-a3b (8 of 128 by design), UD-IQ2_M, 395 tokens of mixed text and
#   a 24-question quiz: 6 experts predicted text 3.4% worse (95% range -1% to
#   +8%) and answered 20/24 against 19/24, for about a fifth more speed.
#   4 experts was 21% worse and 16/24, so it is not offered.
TESTED_EXPERTS = {"qwen3-30b-a3b": 6}


def engine_experts(cfg: Config, args, alias: str) -> int:
    """Experts per token: what was asked for, else a setting measured to
    cost under 10% of quality for this model, else the model's own (0)."""
    asked = getattr(args, "experts", 0) or getattr(cfg, "experts", 0) or 0
    return int(asked or TESTED_EXPERTS.get(alias, 0))


def engine_threads(cfg: Config, hw) -> int:
    """Threads for revo's engine: the configured count, else one per core.

    Apple Silicon: the performance cores only (efficiency cores slow a
    memory-bound loop down). Elsewhere: every physical core.
    """
    auto = (hw.perf_cores if (hw.os == "Darwin" and hw.perf_cores)
            else hw.physical_cores) or 0
    return int(getattr(cfg, "core_threads", 0) or auto)


def runnable_downloads(exclude: str = "") -> list[str]:
    """Aliases of downloaded chat models revo's engine can run, best first."""
    from .native import fast as _fast
    out, seen = [], set()
    # registered names before repo-style ones, so each file is listed once
    # under its short alias
    for m in sorted(M.REGISTRY.values(), key=lambda m: "/" in m.alias):
        if m.alias == exclude or m.kind not in ("chat", "coder"):
            continue
        try:
            p = hub.find_local_spec(m)
            if p is None or str(p) in seen:
                continue
            seen.add(str(p))
            if _fast.can_run(p)[0]:
                # curated models first: hub-added ones are less tested
                out.append((not m.custom, m.capability, m.alias))
        except Exception:
            continue
    return [a for *_, a in sorted(out, reverse=True)]


async def _build_engine(cfg: Config, args, *, need_model: bool = True):
    """Return (engine, label, plan_or_None, fast_engine_or_None)."""
    remote = getattr(args, "remote", "") or cfg.remote
    if remote:
        eng = RemoteEngine(remote, token=cfg.token,
                           model=getattr(args, "model", "") or cfg.model)
        try:
            await eng.start()
        except Exception as e:
            ui.error(f"cannot reach {remote}: {e}")
            raise SystemExit(1)
        info = await eng.info()
        loaded = info.get("loaded") or []
        name = loaded[0].get("alias") if loaded else (cfg.model or "auto")
        return eng, f"{name} @ {remote}", None, None

    hw = detect()
    plan = M.plan(hw, model=getattr(args, "model", "") or cfg.model,
                  quant=getattr(args, "quant", "") or cfg.quant,
                  ctx=getattr(args, "ctx", 0) or cfg.ctx,
                  prefer=getattr(args, "prefer", "") or "balanced")

    asked = getattr(args, "model", "") or cfg.model
    if not asked and hub.find_local_spec(plan.model) is None:
        # Nothing was asked for and the planner's ideal is not on disk: start
        # the best model that is, rather than stop and ask for a download.
        have = await asyncio.to_thread(runnable_downloads)
        if have:
            plan = M.plan(hw, model=have[0],
                          ctx=getattr(args, "ctx", 0) or cfg.ctx,
                          prefer=getattr(args, "prefer", "") or "balanced")

    path = hub.find_local_spec(plan.model, plan.quant) or \
        hub.find_local_spec(plan.model)
    if path is None:
        if not need_model:
            return None, plan.model.alias, plan, None
        if not asked and _interactive():
            got = await asyncio.to_thread(first_run_pick, hw)
            if got is None:
                raise SystemExit(1)
            plan = M.plan(hw, model=got[0], quant=got[1],
                          ctx=getattr(args, "ctx", 0) or cfg.ctx,
                          prefer=getattr(args, "prefer", "") or "balanced")
            path = hub.find_local_spec(plan.model, got[1])
    if path is None:
        ui.warn(f"{plan.model.alias} @ {plan.quant} is not downloaded")
        ui.info(f"run:  revo pull {plan.model.alias} --quant {plan.quant}"
                f"   ({plan.weights_gb:.1f} GB)")
        raise SystemExit(1)

    engine_choice = (getattr(args, "engine", "") or cfg.engine or "auto").lower()
    # "auto" and the old aliases (core, own, native) all mean revo's engine,
    # and so does any value left in a config file by an earlier version.
    if engine_choice != "numpy":
        engine_choice = "revo"

    # revo's own engine. It runs the file in this process, as stored.
    if engine_choice == "revo":
        from .native import fast as _fast
        ok, why = await asyncio.to_thread(_fast.can_run, path)
        if ok:
            from .engine.core import CoreEngine
            # this engine needs the file in RAM plus well under a gigabyte
            try:
                need = Path(path).stat().st_size / 1e9 + 0.7
            except Exception:
                need = 0.0
            warn_if_it_will_not_fit(plan, hw, cfg, need_gb=need)
            from .hw import on_battery
            if on_battery():
                from . import power
                if getattr(cfg, "battery_full_speed", True) and power.full_speed():
                    ui.info("on battery: the processor is not held back while "
                            "this model is loaded (the system's battery "
                            "settings come back when revo closes)")
                else:
                    ui.warn("this computer is on battery, so the processor is "
                            "held back: expect it slower until it is plugged in")
            else:
                from . import power
                weak = power.weak_charger()
                if weak:
                    ui.warn(weak)
            cap = float(getattr(args, "ram", 0) or getattr(cfg, "ram_gb", 0) or 0)
            dv = str(getattr(args, "device", "") or "")
            if dv:
                cfg.device = dv
            mt = float(getattr(args, "max_temp", 0) or 0)
            if mt:
                cfg.temp_pause_c = mt if mt > 0 else 0.0      # -1 turns it off
                cfg.temp_resume_c = min(cfg.temp_resume_c, cfg.temp_pause_c - 10)
            from .native.ramcap import fits_in_ram, limit_ram, ram_budget_gb
            if cap == 0:
                # no number given: the budget for a model this size on a
                # machine this size (all but 2 GB of a machine over 20 GB;
                # 12 GB on a 16 GB laptop)
                budget = ram_budget_gb(plan.model.params_b, hw.ram_mb / 1024)
                # A budget is a ceiling, not a claim: taking memory other
                # programs are using pushes them into the page file and stalls
                # the whole machine (measured: 400 s to the first token).
                # So never more than is free at this moment.
                try:
                    import psutil
                    free_now = psutil.virtual_memory().available / (1 << 30) - 0.5
                    if budget and fits_in_ram(need, hw.ram_mb / 1024, free_now):
                        budget = 0.0          # a bigger machine: all of it in RAM
                    # Never more than is free at this moment. Lifting this was
                    # tried (2026-12-23) and measured on the real 41 GB Mistral
                    # 5 Nano with 9.8 GB free: a 13 GB limit gave 0.5-0.7
                    # tok/s, an 8 GB one 1.06, though it read twice as many
                    # experts from the drive. Memory that is not free comes
                    # out of the page file, which is slower than the model's
                    # own file. Closing programs raises the figure by itself.
                    if budget and free_now < budget:
                        budget = max(2.0, round(free_now, 1))
                except Exception:
                    pass
                if budget and need > budget:
                    cap = budget
                    ui.info(f"{plan.model.alias} is {need:.1f} GB; holding it to "
                            f"its {budget:g} GB RAM budget, so part is read from "
                            f"the SSD and it runs slower. `--ram -1` lifts the "
                            f"limit, `--ram N` sets another.")
            if cap > 0:
                applied, msg = limit_ram(cap)
                if applied:
                    ui.info(msg)
                elif sys.platform == "win32":
                    ui.warn(msg)
                else:
                    # no per-process ceiling on this system: the engine's own
                    # expert cache does the limiting instead
                    ui.info(f"RAM limit {cap:g} GB, kept by the engine's "
                            f"expert cache")
            eng = CoreEngine(plan, path, cfg, n_ctx=plan.ctx,
                             threads=engine_threads(cfg, hw),
                             experts=engine_experts(cfg, args, plan.model.alias),
                             ram_cap_gb=max(cap, 0.0))
            try:
                with ui.console.status(
                        f"opening {plan.model.alias} @ {plan.quant}...",
                        spinner="dots"):
                    await eng.start()
                fm = eng.model
                if getattr(fm, "on_gpu", False):
                    ui.info(f"running on the GPU: {fm._gpu.describe()}")
                elif eng._gpu_worth_a_line(fm):
                    ui.info(f"running on the processor: {fm.gpu_note}")
                if getattr(eng, "drafter", None) is not None:
                    ui.info(f"drafting on ({eng.drafter.describe()}): guesses "
                            f"tokens ahead, the model checks them; "
                            f"REVO_DRAFT=0 turns it off")
                for note in getattr(eng, "draft_notes", []):
                    ui.info(f"drafting: {note}")
                if getattr(fm, "xc_slots", 0):
                    if fm.xc_note:
                        ui.warn(fm.xc_note)
                    per = ("an average of " if getattr(fm, "_xc_pool", 0) else "") + \
                        f"{fm.xc_slots} per layer"
                    ui.info(f"experts held in a fixed cache: {per}, "
                            f"{fm.xc_gb:.1f} GB; the rest are read from "
                            f"disk when a token picks them")
                return eng, f"{plan.model.alias} @ {plan.quant}", plan, None
            except Exception as e:
                why = str(e) or type(e).__name__
        ui.error(f"revo's engine cannot run {plan.model.alias} @ {plan.quant}: "
                 f"{why}")
        can = await asyncio.to_thread(runnable_downloads, plan.model.alias)
        if can:
            ui.info("downloaded models it can run: " + ", ".join(can[:6])
                    + f"   (revo -m {can[0]})")
        else:
            ui.info("`revo hub` lists the models revo's engine can run")
        raise SystemExit(1)

    from .engine import NativeEngine
    eng = NativeEngine(plan, path, cfg, n_ctx=plan.ctx)
    try:
        await eng.start(on_log=lambda m: ui.info(m))
    except NotImplementedError as e:
        ui.error(str(e))
        raise SystemExit(1)
    return eng, f"{plan.model.alias} @ {plan.quant} (numpy)", plan, None


async def _start_embedder(cfg: Config, args, primary_plan):
    """Open the embedding model if it is already downloaded.

    Opt-in by presence: vector recall materially improves retrieval of
    paraphrased history, but it costs a second model and ~0.6 GB, so revo
    does not download the model behind your back. `revo pull embed` enables it.
    """
    if not cfg.embed_model or cfg.remote or getattr(args, "remote", ""):
        return None, None
    try:
        spec = M.resolve(cfg.embed_model)
    except KeyError:
        return None, None
    path = hub.find_local_spec(spec)
    if path is None:
        return None, None
    hw = detect()
    try:
        from .native import fast as _fast
        if not _fast.can_run(path)[0]:
            return None, None
        from .engine.core import CoreEngine
        eplan = M.plan(hw, model=spec.alias, ctx=8192)
        eng = CoreEngine(eplan, path, cfg, n_ctx=eplan.ctx,
                         threads=engine_threads(cfg, hw))
        await eng.start(timeout=240)
    except Exception:
        return None, None

    async def embed(texts: list[str]):
        return await eng.embed(texts)

    return eng, embed


async def _build_agent(cfg: Config, args, interactive: bool = True):
    from .agent import Agent, ToolContext
    eng, label, plan, fast = await _build_engine(cfg, args)
    ctx_size = plan.ctx if plan else 32768
    if not plan:
        try:
            info = await eng.info()
            loaded = info.get("loaded") or []
            if loaded:
                ctx_size = int(loaded[0].get("ctx") or ctx_size)
        except Exception:
            pass

    artifacts = ArtifactStore()
    embed_engine, embedder = await _start_embedder(cfg, args, plan)
    if embedder is not None:
        ui.info("vector recall enabled (qwen3 embeddings)")
    sid, resuming = _session_id(args)
    mem = Memory(sid, embedder=embedder, cwd=os.getcwd(), model=label)
    cm = ContextManager(
        ctx_size=ctx_size, memory=mem, artifacts=artifacts,
        token_counter=eng.count_tokens,
        keep_recent=cfg.keep_recent_turns,
        compact_at=cfg.summarize_after_pct,
        max_tool_output=cfg.max_tool_output)

    tctx = ToolContext.from_config(cfg, memory=mem, artifacts=artifacts)
    router = Router(enabled=cfg.router, threshold=cfg.router_threshold,
                    reasoning=cfg.reasoning, has_fast_tier=fast is not None,
                    primary_thinking=plan.model.thinking if plan else "hybrid")
    approver = ui.ask_approval if (interactive and cfg.approval == "ask") else None
    agent = Agent(eng, cfg, cm, tools=load_all(), tool_ctx=tctx, router=router,
                  fast_engine=fast, approver=approver, model_label=label)
    cm.summarizer = agent.make_summarizer()

    # MCP servers, if any are configured. Failures are reported and skipped:
    # one broken server must not stop the session, but it must not be silent
    # either, or a tool the user is waiting on just never appears.
    from .mcp import attach as _mcp_attach
    try:
        agent._mcp_servers, mcp_problems = await _mcp_attach(
            agent.tools, agent.tool_ctx.cwd, revo_home(),
            on_status=(ui.info if interactive else None))
        for mp in mcp_problems:
            ui.warn(mp)
    except Exception as e:
        agent._mcp_servers = []
        ui.warn(f"mcp: {type(e).__name__}: {e}")

    # A resumed session that kept its window in a file takes it up again
    # before anything else is read, so that nothing has to be read twice.
    if resuming and hasattr(eng, "resume_file_ctx"):
        try:
            took = await eng.resume_file_ctx(sid)
        except Exception:
            took = {}
        if took:
            cm.full_ctx = max(2048, took["window"])
            cm.resize(0)
            ui.info(f"took up this session's window file: {took['tokens']:,} "
                    f"tokens already read, window {took['window']:,}")
    # After MCP, because its tools are part of what gets cached.
    start_warming(agent)
    if resuming:
        restored = await cm.restore(mem.replay())
        if restored:
            ui.info(f"resumed session {sid}: {restored} turns "
                    f"({cm.used():,} tokens of {cm.budget:,})")
        else:
            ui.warn(f"session {sid} had nothing to replay")
    agent._embed_engine = embed_engine     # kept so shutdown can stop it
    return agent, plan


async def _warm_engines(agent) -> Optional[dict]:
    """Restore (or compute once and save) the prompt prefix for each engine."""
    system = agent.ctx.system
    tools = agent._schemas() or None
    result = None
    for eng in (agent.engine, getattr(agent, "fast_engine", None)):
        fn = getattr(eng, "warm_prefix", None) if eng is not None else None
        if fn is None:
            continue
        try:
            r = await fn(system, tools,
                         on_progress=lambda p: agent.__dict__.update(
                             _warm_progress=dict(p)))
        except Exception:
            r = None
        if result is None:
            result = r
    return result


def start_warming(agent) -> None:
    """Begin warming in the background, so it overlaps with the user typing."""
    agent._warm_progress = {}
    agent._warm_reported = False
    try:
        agent._warm = asyncio.get_running_loop().create_task(_warm_engines(agent))
    except Exception:
        agent._warm = None


async def _await_warm(agent, w) -> None:
    warm = getattr(agent, "_warm", None)
    if warm is None:
        return
    what = "first launch with this model: reading the system prompt once,"
    if not warm.done():
        w.start("getting ready")
    while not warm.done():
        p = getattr(agent, "_warm_progress", None)
        if p and (p.get("total", 0) - p.get("cache", 0)) >= 48:
            w.update(ui.progress_label(p, what))
        await asyncio.sleep(0.25)
    if not getattr(agent, "_warm_reported", True):
        agent._warm_reported = True
        try:
            res = warm.result()
        except Exception:
            res = None
        if res and res.get("source") == "computed" and res.get("seconds", 0) > 5:
            w.stop()
            ui.info(f"read {res.get('tokens', 0):,} tokens of system prompt in "
                    f"{res['seconds']:.0f}s and saved the result: every later "
                    f"launch of this model skips that")


async def _drive(agent, text: str, show_reasoning: bool = False) -> str:
    """Run one agent turn, rendering as it goes."""
    meter = ui.Meter()
    r = ui.StreamRenderer(show_reasoning=show_reasoning, meter=meter)
    w = ui.Waiting()
    final = ""
    timings: dict = {}
    thought = 0
    try:
        await _await_warm(agent, w)
        w.start("thinking")
        async for ev in agent.run(text):
            if ev.type == "progress":
                p = ev.data or {}
                th = p.get("thermal")
                if th:
                    # a line when the pause starts and when it ends; the
                    # seconds in between tick on the status line
                    if r.live:
                        # mid-reply: the speed line under the text says it
                        r.note = th["label"] if th.get("paused") else ""
                    elif not th.get("paused"):
                        w.stop()
                        (ui.warn if th.get("gave_up") else ui.info)(th["label"])
                        w.start("thinking")
                    elif th.get("waited", 0) < 0.5:   # the pause has just begun
                        w.stop()
                        ui.warn(th["label"] + "  (Ctrl-C stops the reply)")
                        w.start("cooling down")
                    else:
                        w.update(th["label"])
                    continue
                tc = p.get("tool_call")
                if tc:
                    # the model is writing a call (a whole file, say): none
                    # of it prints until it is done, so say that and how far
                    meter.tick()
                    rate = meter.rate()
                    about = f" {tc['about']}" if tc.get("about") else ""
                    w.update(f"writing {tc.get('name') or 'a tool call'}{about}: "
                             f"{tc['tokens']:,} tokens"
                             + (f", {rate:.1f} tok/s" if rate else ""))
                    continue
                if p.get("read"):
                    if w.active:
                        w.update("thinking")
                    continue
                # only worth a line when there is real reading to do
                if (p.get("total", 0) - p.get("cache", 0)) >= 48:
                    w.update(ui.progress_label(p))
            elif ev.type == "text":
                w.stop()
                meter.tick()
                r.text(ev.text)
            elif ev.type == "reasoning":
                meter.tick()
                if show_reasoning:
                    w.stop()
                elif not r.live:
                    thought += 1
                    rate = meter.rate()
                    speed = f", {rate:.1f} tok/s" if rate else ""
                    w.update(f"thinking ({thought} tokens so far{speed}; "
                             f"thinking is hidden)")
                r.reason(ev.text)
            elif ev.type == "tool_call":
                w.stop()
                if r.buf or r.live:
                    r.finish(render_markdown=False)
                    r = ui.StreamRenderer(show_reasoning=show_reasoning,
                                          meter=meter)
                ui.tool_call(ev.name, ev.args)
            elif ev.type == "tool_result":
                ui.tool_result(ev.name, ev.result)
                if ev.name == "todo" and ev.result and ev.result.ok:
                    ui.todos(agent.tool_ctx.todos)
                thought = 0
                w.start("reading the result")
            elif ev.type == "status":
                t = (ev.data or {}).get("timings") if ev.data else None
                if t:
                    timings = t
                if ev.text:
                    was = w.active
                    w.stop()
                    ui.info(ev.text)
                    if was:
                        w.start("thinking")
            elif ev.type == "route":
                if os.environ.get("REVO_DEBUG"):
                    ui.info(f"route: {ev.text}")
            elif ev.type == "error":
                w.stop()
                r.finish(render_markdown=False)
                ui.error(ev.text)
            elif ev.type == "done":
                w.stop()
                final = r.finish()
                ui.turn_footer(timings, agent.ctx.stats())
    except (KeyboardInterrupt, asyncio.CancelledError):
        w.stop()
        partial = r.finish(render_markdown=False) or r.buf or ""
        if isinstance(partial, list):
            partial = "".join(partial)
        # The agent records the assistant turn only once generation finishes,
        # so interrupting leaves a user turn with no reply. The next turn then
        # sends two user messages in a row, which several chat templates
        # reject outright. Close the exchange with whatever was produced.
        try:
            note = (partial.strip() or "") + "\n\n[interrupted by the user]"
            await agent.ctx.add_assistant(note.strip())
        except Exception:
            pass
        ui.warn("interrupted" + (" (partial reply kept)" if partial.strip() else ""))
        final = partial
    finally:
        w.stop()
    return final


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
CONTINUE_PROMPT = ("Continue from exactly where you stopped. Do not repeat "
                   "what you have already written or done; carry on with the "
                   "next step.")

SLASH_HELP = """
/help              this list
/continue [note]   carry on from where the last reply stopped
/model [name]      switch to a downloaded model; alone, list them
/hub [info|add|rm|search] [model]   the model hub: sizes, download, delete
/models            list every model and what is downloaded
/models switch     pick a downloaded model from a numbered list and switch to it
/plan              the launch plan and why it was chosen
/stats             context pressure, throughput, tool calls
/tools             available tools
/approve <mode>    ask | auto | readonly | deny
/yolo [on|off]     stop asking before writes and commands (the same as
                   /approve auto); /yolo off asks again
/think <mode>      auto | always | never
/filectx [tokens]  hold the model's window in a file instead of RAM: a much
                   larger window and less memory, but slower (e.g.
                   /filectx, /filectx 64k); /filectx off returns to RAM
/compact           summarise history now
/fastctx [tokens]  work in a smaller window for speed (e.g. /fastctx 8k);
                   /fastctx off goes back to the full window. The
                   conversation stays unlimited either way
/clear             forget this conversation (memory is kept)
/recall <query>    search memory by hand
/resume [id]       list sessions, or reload one into this conversation
/diff              re-show the last file change
/init              write a REVO.md describing this project
/commands          your own slash commands, and where they live
/hooks             shell hooks around tool calls
/mcp               connected MCP servers and their tools
/cwd [path]        show or change the working directory
/bench             measure live throughput
/quit              exit
"""


_AT_RE = re.compile(r"(?<![\w@])@([~./\w\-][^\s`\"\']*)")
_AT_MAX_BYTES = 64 << 10


def expand_at_mentions(text: str, cwd: str = "") -> tuple[str, list[str]]:
    """Inline the contents of any @path the user typed.

    Attaching a file by name is the single most common thing anyone does with
    a coding CLI, and making the model call read_file for it costs a whole
    round trip -- on a local model that is seconds, not milliseconds. The file
    is pasted into the message instead, so the first reply already has it.

    A path that does not resolve is left exactly as typed: "@" is ordinary
    text in an email address or a decorator, and rewriting it would be worse
    than ignoring it.
    """
    attached: list[str] = []
    base = Path(cwd or os.getcwd())

    def sub(m: re.Match) -> str:
        raw = m.group(1).rstrip(".,;:)!?")
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = base / p
        try:
            if not p.is_file():
                return m.group(0)
            data = p.read_bytes()
        except Exception:
            return m.group(0)
        if b"\0" in data[:4096]:
            return m.group(0)              # binary: leave the text alone
        body = data[:_AT_MAX_BYTES].decode("utf-8", "replace")
        more = ("\n... truncated, the rest is readable with read_file"
                if len(data) > _AT_MAX_BYTES else "")
        try:
            shown = str(p.relative_to(base))
        except ValueError:
            shown = str(p)
        attached.append(shown)
        lang = p.suffix.lstrip(".") or ""
        return (f"\n\n```{lang} path={shown}\n{body}{more}\n```\n")

    return _AT_RE.sub(sub, text), attached


def commands_dirs(cwd: str) -> list[Path]:
    """Where user-written slash commands live: project first, then personal."""
    return [Path(cwd) / ".revo" / "commands", revo_home() / "commands"]


def load_commands(cwd: str) -> dict:
    """name -> (prompt template, source path).

    A command is a markdown file: `.revo/commands/review.md` becomes
    `/review`. The file body is sent as the prompt, with `$ARGUMENTS`
    replaced by whatever followed the command. A project copy shadows a
    personal one of the same name, which is the order people expect from
    every other tool that does this.
    """
    out: dict = {}
    for d in reversed(commands_dirs(cwd)):      # personal first, project wins
        try:
            files = sorted(d.glob("*.md"))
        except Exception:
            continue
        for f in files:
            try:
                body = f.read_text(encoding="utf-8").strip()
            except Exception:
                continue
            if body:
                out[f.stem.lower()] = (body, str(f))
    return out


def expand_command(body: str, rest: str) -> str:
    """Fill a command template. `$ARGUMENTS` anywhere, else append."""
    if "$ARGUMENTS" in body:
        return body.replace("$ARGUMENTS", rest.strip())
    return (body + ("\n\n" + rest.strip() if rest.strip() else "")).strip()


def needs_more_input(text: str) -> bool:
    """True when the user is mid-paste and we should keep reading.

    Two cases, both chosen because they are unambiguous in a terminal: a line
    ending in a backslash, and an unclosed triple-quoted block. Guessing at
    unbalanced brackets would strand anyone who typed a lone `)` in prose.
    """
    if text.rstrip().endswith("\\"):
        return True
    tq, sq = chr(34) * 3, chr(39) * 3
    return text.count(tq) % 2 == 1 or text.count(sq) % 2 == 1


def _repl_completer(cwd_of):
    """Complete `/commands` at the start of a line and `@paths` anywhere.

    `cwd_of` is a callable rather than a string because `/cwd` can move the
    working directory mid-session, and a completer holding a stale copy would
    quietly offer paths from the old folder.
    """
    try:
        from prompt_toolkit.completion import Completer, Completion
    except Exception:
        return None

    slash = sorted({ln.split()[0].lstrip("/")
                    for ln in SLASH_HELP.splitlines()
                    if ln.startswith("/")})

    class _C(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor

            if text.startswith("/") and " " not in text:
                word = text[1:]
                # user-written commands complete alongside the built-ins
                try:
                    names = sorted(set(slash) | set(load_commands(cwd_of())))
                except Exception:
                    names = slash
                for name in names:
                    if name.startswith(word):
                        yield Completion(
                            name, start_position=-len(word),
                            display=name + ("" if name in slash else "  (yours)"))
                return

            at = text.rfind("@")
            if at < 0:
                return
            frag = text[at + 1:]
            if any(ch.isspace() for ch in frag):
                return                       # the mention is finished
            base = Path(cwd_of())
            head, _, tail = frag.rpartition("/")
            folder = (base / head) if head else base
            try:
                entries = sorted(folder.iterdir(),
                                 key=lambda p: (not p.is_dir(), p.name.lower()))
            except Exception:
                return
            shown = 0
            for p in entries:
                if p.name.startswith(".") and not tail.startswith("."):
                    continue                 # dotfiles only when asked for
                if not p.name.lower().startswith(tail.lower()):
                    continue
                suffix = "/" if p.is_dir() else ""
                yield Completion(p.name + suffix, start_position=-len(tail),
                                 display=p.name + suffix)
                shown += 1
                if shown >= 60:
                    return

    return _C()


async def cmd_chat(cfg: Config, args) -> int:
    agent, plan = await _build_agent(cfg, args, interactive=True)
    ui.banner(agent.model_label, plan.ctx if plan else 0,
              plan.backend if plan else "remote",
              plan.predicted_tps if plan else 0.0,
              remote=getattr(args, "remote", "") or cfg.remote)
    if cfg.approval == "auto":
        ui.info("yolo: writes and commands run without asking "
                "(/yolo off asks again)")

    if args.prompt:
        first, attached = expand_at_mentions(" ".join(args.prompt))
        if attached:
            ui.info(f"attached {', '.join(attached[:6])}")
        ui.console.print()
        await _drive(agent, first, args.show_reasoning)
        await _shutdown(agent)
        return 0

    session = None
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
        session = PromptSession(
            history=FileHistory(str(revo_home() / "history")),
            auto_suggest=AutoSuggestFromHistory(),
            completer=_repl_completer(lambda: agent.tool_ctx.cwd),
            complete_while_typing=True)
    except Exception:
        session = None

    loop = asyncio.get_running_loop()
    while True:
        try:
            if session is not None:
                text = await session.prompt_async("\n> ")
            else:
                text = await loop.run_in_executor(None, lambda: input("\n> "))
            # Pasting a function or a stack trace is routine, so finish
            # reading it instead of sending the first line on its own.
            while needs_more_input(text):
                more = (await session.prompt_async("... ") if session is not None
                        else await loop.run_in_executor(None, lambda: input("... ")))
                if more == "":
                    break
                text = text.rstrip()
                text = (text[:-1] if text.endswith("\\") else text) + "\n" + more
        except (EOFError, KeyboardInterrupt):
            ui.console.print()
            break
        text = (text or "").strip()
        if not text:
            continue
        if text.startswith("/"):
            word, _, rest = text[1:].partition(" ")
            custom = load_commands(agent.tool_ctx.cwd)
            builtin = {ln.split()[0].lstrip("/")
                       for ln in SLASH_HELP.splitlines() if ln.startswith("/")}
            if word.lower() in custom and word.lower() not in builtin:
                body, src = custom[word.lower()]
                ui.info(f"/{word.lower()} from {src}")
                text = expand_command(body, rest)
            else:
                sw = rest.strip().split(None, 1)
                if word.lower() == "models" and sw and sw[0].lower() == "switch":
                    # /models switch [name or number]: pick from what is downloaded
                    have = _downloaded_models()
                    pick = sw[1].strip() if len(sw) > 1 else ""
                    if not pick:
                        for i, a in enumerate(have, 1):
                            ui.info(f"  {i}. {a}" + ("   (loaded)" if a == getattr(
                                plan.model if plan else None, "alias", "") else ""))
                        try:
                            ask = "number or name (Enter to cancel): "
                            pick = (await session.prompt_async(ask) if session is not None
                                    else await loop.run_in_executor(None, lambda: input(ask))).strip()
                        except (EOFError, KeyboardInterrupt):
                            pick = ""
                    if pick.isdigit():
                        if not 1 <= int(pick) <= len(have):
                            ui.error(f"there is no number {pick}; "
                                     f"/models switch lists 1 to {len(have)}")
                            continue
                        pick = have[int(pick) - 1]
                    if pick:
                        got = await _switch_model(agent, cfg, args, pick)
                        if got is not None:
                            agent, plan = got
                    continue
                if word.lower() == "model" and rest.strip():
                    got = await _switch_model(agent, cfg, args, rest.strip())
                    if got is not None:
                        agent, plan = got
                    continue
                if word.lower() != "continue":
                    if await _slash(agent, plan, cfg, text, args):
                        break
                    continue
                # /continue: a reply that was cut off, interrupted or simply
                # stopped short is taken up where it ended
                text = CONTINUE_PROMPT + (" " + rest.strip() if rest.strip() else "")
        text, attached = expand_at_mentions(text)
        if attached:
            ui.info(f"attached {', '.join(attached[:6])}"
                    + (f" (+{len(attached)-6} more)" if len(attached) > 6 else ""))
        ui.console.print()
        await _drive(agent, text, args.show_reasoning)
    await _shutdown(agent)
    return 0


def _downloaded_models() -> list[str]:
    """Names of the chat models on the drive, smallest first."""
    out = []
    for _, spec in sorted(M.REGISTRY.items(), key=lambda kv: kv[1].params_b):
        if spec.kind != "embed" and spec.alias not in out \
                and hub.find_local_spec(spec) is not None:
            out.append(spec.alias)
    return out


async def _switch_model(agent, cfg: Config, args, name: str):
    """/model <name>: close the loaded model and open another one that is
    already downloaded. Returns (agent, plan), or None when nothing changed.
    The conversation starts again: the new model has read none of it."""
    try:
        spec = M.resolve(name)
    except KeyError:
        ui.error(f"no model called {name!r}; /model lists the ones on the drive")
        return None
    if hub.find_local_spec(spec) is None:
        ui.error(f"{spec.alias} is not downloaded; get it with:  revo pull {spec.alias}")
        return None
    old = getattr(args, "model", "")
    await _shutdown(agent)                 # two big models do not fit at once
    args.model = spec.alias
    try:
        new, plan = await _build_agent(cfg, args, interactive=True)
    except BaseException as e:
        ui.error(f"{spec.alias} did not start ({e}); going back")
        args.model = old
        new, plan = await _build_agent(cfg, args, interactive=True)
    ui.banner(new.model_label, plan.ctx if plan else 0,
              plan.backend if plan else "remote",
              plan.predicted_tps if plan else 0.0,
              remote=getattr(args, "remote", "") or cfg.remote)
    ui.info("new conversation: this model has not read the earlier messages")
    return new, plan


async def _shutdown(agent) -> None:
    warm = getattr(agent, "_warm", None)
    if warm is not None and not warm.done():
        warm.cancel()
        try:
            await warm
        except BaseException:
            pass
    servers = getattr(agent, "_mcp_servers", None)
    if servers:
        from .mcp import detach as _mcp_detach
        try:
            await _mcp_detach(servers)
        except Exception:
            pass
    try:
        await agent.engine.stop()
    except Exception:
        pass
    extra = getattr(agent, "_embed_engine", None)
    if extra is not None:
        try:
            await extra.stop()
        except Exception:
            pass
    try:
        if agent.tool_ctx.memory:
            agent.tool_ctx.memory.close()
    except Exception:
        pass


async def _slash(agent, plan, cfg: Config, line: str, args) -> bool:
    parts = line[1:].split()
    cmd = parts[0].lower() if parts else ""
    rest = " ".join(parts[1:])

    if cmd in ("quit", "exit", "q"):
        return True
    if cmd in ("help", "h", "?"):
        ui.console.print(SLASH_HELP.strip())
    elif cmd == "stats":
        ui.kv({k: v for k, v in agent.stats().items()}, "session")
    elif cmd == "plan":
        if plan:
            ui.plan_panel(plan)
        else:
            info = await agent.engine.info()
            ui.kv(info.get("hardware", {}), "remote host")
    elif cmd == "tools":
        rows = [[t.name, t.group, "write" if t.writes else "read",
                 t.description[:58]] for t in agent.tools.all()]
        ui.table("tools", ["name", "group", "kind", "what it does"], rows)
    elif cmd == "models":
        _print_models()
    elif cmd == "hub":
        # the model hub without leaving the chat: /hub, /hub info 30b,
        # /hub add 80b, /hub rm qwen3-1.7b, /hub search <words>
        from types import SimpleNamespace
        words = [w for w in parts[1:] if not w.startswith("--")]
        quant = next((w.split("=", 1)[1] for w in parts[1:]
                      if w.startswith("--quant=")), "")
        ns = SimpleNamespace(action=words[0] if words else "list", target=words[1:],
                             quant=quant, limit=20, yes=False, fit=None,
                             dry_run=False, vision=False)
        await asyncio.to_thread(cmd_hub, cfg, ns)
    elif cmd == "continue":
        # the chat loop sends this one to the model itself (see cmd_chat)
        ui.info("/continue carries on the last reply; type it at the prompt")
    elif cmd == "yolo":
        # A plain /yolo flips it, so the same word turns it back off.
        on = (rest.lower() not in ("off", "no", "0", "false") if rest
              else cfg.approval != "auto")
        cfg.approval = agent.cfg.approval = "auto" if on else "ask"
        agent.approver = None if on else ui.ask_approval
        if on:
            ui.ok("yolo on: writes and commands run without asking "
                  "(/yolo off asks again)")
        else:
            ui.ok("yolo off: asking before each write or command")
    elif cmd == "approve":
        if rest == "yolo":
            rest = "auto"
        if rest in ("ask", "auto", "readonly", "deny"):
            cfg.approval = rest
            agent.cfg.approval = rest
            agent.approver = ui.ask_approval if rest == "ask" else None
            ui.ok(f"approval mode: {rest}")
        else:
            ui.info(f"approval mode is {cfg.approval}; "
                    f"use ask | auto | readonly | deny")
    elif cmd == "think":
        if rest in ("auto", "always", "never"):
            cfg.reasoning = rest
            agent.router.reasoning = rest
            ui.ok(f"reasoning: {rest}")
        else:
            ui.info(f"reasoning is {cfg.reasoning}; use auto | always | never")
    elif cmd == "filectx":
        eng = agent.engine
        if not hasattr(eng, "set_file_ctx") or getattr(eng, "model", None) is None:
            ui.error("/filectx needs a model running on this computer's engine")
            return False
        word = rest.strip().lower().replace(",", "").replace("_", "")
        m = eng.model
        per = m.cache_bytes_per_token()
        if word in ("status", "?"):
            where = "a file" if m.cache_in_file else "memory"
            ui.info(f"the window is {m.n_ctx:,} tokens, held in {where} "
                    f"({m.n_ctx * per / 1e9:.1f} GB at most, "
                    f"{m.pos * per / 1e9:.2f} GB written); this model's own "
                    f"limit is {m.max_window():,}")
            return False
        try:
            off = word in ("off", "ram", "memory")
            want = 0 if (off or word in ("", "on", "max")) else (
                int(float(word[:-1]) * 1024) if word.endswith("k") else int(word))
            if want < 0:
                raise ValueError
        except ValueError:
            ui.error("usage: /filectx   /filectx 64k   /filectx off   /filectx status")
            return False
        try:
            if not off:
                plan_ = eng.file_ctx_plan(want)
                if plan_["limit"] and plan_["ok"]:
                    ui.info(f"limited to {plan_['tokens']:,} tokens by "
                            f"{plan_['limit']}")
            mem_ = getattr(agent.tool_ctx, "memory", None) if hasattr(agent, "tool_ctx") else None
            got = await eng.set_file_ctx(not off, want,
                                         session=getattr(mem_, "session", "") or "")
        except Exception as e:
            ui.error(str(e) or type(e).__name__)
            return False
        # the conversation manager works inside whatever the engine holds
        agent.ctx.full_ctx = max(2048, got["tokens"])
        agent.ctx.resize(0)
        if got["in_file"]:
            ui.ok(f"window: {got['tokens']:,} tokens, held in a file of up to "
                  f"{got['gb']:.1f} GB. Less RAM, slower replies; the "
                  f"conversation was kept. The file stays with this session, "
                  f"so `revo --continue` picks it up; `/filectx off` returns "
                  f"to memory and deletes it.")
        else:
            ui.ok(f"window: {got['tokens']:,} tokens, held in memory")
            if await agent.ctx.maybe_compact():
                ui.info("summarised older turns to fit")
    elif cmd == "fastctx":
        c = agent.ctx
        word = rest.strip().lower().replace(",", "").replace("_", "")
        if not word:
            mode = ("the full window" if c.ctx_size >= c.full_ctx
                    else f"a fast window of {c.ctx_size:,} tokens")
            ui.info(f"working in {mode} (the engine holds {c.full_ctx:,}); "
                    f"{c.used():,} in use. The conversation is unlimited: older "
                    f"turns are summarised and recalled when needed. "
                    f"`/fastctx 8k` sets a window, `/fastctx off` removes it.")
        else:
            try:
                if word in ("off", "max", "full", "infinite", "inf", "0"):
                    want = 0
                elif word.endswith("k"):
                    want = int(float(word[:-1]) * 1024)
                else:
                    want = int(word)
                if want < 0:
                    raise ValueError
            except ValueError:
                ui.error("usage: /fastctx 8k   /fastctx 4096   /fastctx off")
                return False
            got = c.resize(want)
            if want == 0:
                ui.ok(f"full window: {got:,} tokens")
            else:
                why = ""
                if want < 2048:
                    why = " (2,048 is the smallest)"
                elif want > c.full_ctx:
                    why = f" (the engine holds {c.full_ctx:,} at most)"
                ui.ok(f"fast window: {got:,} tokens{why}; older turns are "
                      f"summarised sooner and replies are quicker")
            before = c.used()
            if await c.maybe_compact():
                ui.info(f"summarised older turns to fit: {before:,} -> "
                        f"{c.used():,} tokens")
    elif cmd == "compact":
        before = agent.ctx.used()
        did = await agent.ctx.maybe_compact(force=True)
        ui.ok(f"compacted {before} -> {agent.ctx.used()} tokens" if did
              else "nothing to compact")
    elif cmd == "clear":
        agent.ctx.turns.clear()
        agent.ctx.chronicle = ""
        ui.ok("conversation cleared")
    elif cmd == "recall":
        if not rest:
            ui.info("usage: /recall <query>")
        else:
            hits = await agent.tool_ctx.memory.search(rest, limit=5)
            for h in hits:
                ui.console.print(f"[grey50][{h.kind} {h.when}][/] {h.text[:300]}")
            if not hits:
                ui.info("nothing found")
    elif cmd == "resume":
        mem = agent.tool_ctx.memory
        if not rest:
            rows = mem.sessions(limit=12)
            if not rows:
                ui.info("no earlier sessions")
            else:
                ui.table("sessions", ["id", "turns", "model", "folder"],
                         [[r["id"], str(r.get("n", 0)),
                           (r.get("model") or "")[:22],
                           (r.get("cwd") or "")[-34:]] for r in rows])
                ui.info("/resume <id> loads one into this conversation")
        else:
            from .memory import Memory
            other = Memory(rest.strip(), register=False)
            try:
                pairs = other.replay()
            finally:
                other.close()
            if not pairs:
                ui.error(f"session {rest.strip()} has no turns to replay")
            else:
                n = await agent.ctx.restore(pairs)
                ui.ok(f"loaded {n} turns from {rest.strip()} "
                      f"({agent.ctx.used():,} of {agent.ctx.budget:,} tokens)")
    elif cmd == "commands":
        cmds = load_commands(agent.tool_ctx.cwd)
        if not cmds:
            ui.info("no slash commands of your own yet. Put a markdown file "
                    f"in {revo_home() / 'commands'} (or .revo/commands here) "
                    "and its name becomes the command; $ARGUMENTS is filled in.")
        else:
            ui.table("your slash commands", ["command", "from", "first line"],
                     [["/" + k, Path(v[1]).parent.name,
                       v[0].splitlines()[0][:48]]
                      for k, v in sorted(cmds.items())])
    elif cmd == "hooks":
        from .hooks import load_hooks, hooks_files
        hooks, problems = load_hooks(agent.tool_ctx.cwd, revo_home())
        for hp in problems:
            ui.error(hp)
        if not hooks:
            ui.info("no hooks. Write one of "
                    + " or ".join(str(f) for f in
                                  hooks_files(agent.tool_ctx.cwd, revo_home())))
        else:
            ui.table("hooks", ["event", "match", "command", "blocking"],
                     [[h.event, h.match, h.command[:40],
                       "yes" if h.blocking else "no"] for h in hooks])
    elif cmd == "mcp":
        from .mcp import load_server_specs, mcp_files
        specs, problems = load_server_specs(agent.tool_ctx.cwd, revo_home())
        for mp in problems:
            ui.error(mp)
        live = getattr(agent, "_mcp_servers", []) or []
        if not specs and not live:
            ui.info("no MCP servers. Configure one in "
                    + " or ".join(str(f) for f in
                                  mcp_files(agent.tool_ctx.cwd, revo_home())))
        else:
            rows = []
            for s in live:
                rows.append([s.name, "connected",
                             ", ".join(t.get("name", "?") for t in s.tools)[:52]])
            for name in sorted(specs):
                if not any(s.name == name for s in live):
                    rows.append([name, "not connected", ""])
            ui.table("MCP servers", ["server", "state", "tools"], rows)
    elif cmd == "diff":
        last = getattr(agent.tool_ctx, "last_diff", "")
        if last:
            ui.diff(last)
        else:
            ui.info("no file has been changed in this session yet")
    elif cmd == "init":
        target = Path(agent.tool_ctx.cwd) / "REVO.md"
        if target.exists():
            ui.warn(f"{target.name} already exists; "
                    f"ask me to update it instead")
        else:
            ui.info(f"writing {target.name} from a look around the project")
            await _drive(agent,
                         "Look around this project -- its layout, build and "
                         "test commands, and conventions -- then write a "
                         "concise REVO.md at the top level recording what a "
                         "newcomer would need to know. Keep it under 60 "
                         "lines and only state what you verified.",
                         False)
    elif cmd == "cwd":
        if rest:
            p = Path(rest).expanduser()
            if p.is_dir():
                os.chdir(p)
                agent.tool_ctx.cwd = str(p.resolve())
                agent.set_system_prompt()
                ui.ok(f"cwd: {p.resolve()}")
            else:
                ui.error(f"{p} is not a directory")
        else:
            ui.info(agent.tool_ctx.cwd)
    elif cmd == "bench":
        with ui.console.status("measuring..."):
            r = await bench_mod.live_bench(agent.engine)
        ui.kv(r, "live throughput")
    elif cmd == "model":
        ui.info(f"loaded: {agent.model_label}")
        for a in _downloaded_models():
            ui.info(f"  /model {a}")
        ui.info("/model <name> switches to one of these; revo pull <name> gets another")
    else:
        ui.error(f"unknown command /{cmd}; try /help")
    return False


def _print_models() -> None:
    rows = []
    for alias, spec in sorted(M.REGISTRY.items(), key=lambda kv: kv[1].params_b):
        local = hub.find_local_spec(spec)
        tag = f"MoE {spec.n_experts_used}/{spec.n_experts}" if spec.is_moe else "dense"
        rows.append([
            alias,
            f"{spec.params_b:g}B" + (f"/{spec.active_b:g}B" if spec.is_moe else ""),
            tag, spec.kind, f"{spec.max_ctx // 1024}K",
            "yes" if local else "",
        ])
    ui.table("Qwen models", ["alias", "params", "arch", "kind", "ctx",
                             "downloaded"], rows)


async def cmd_run(cfg: Config, args) -> int:
    # `run` is non-interactive, so "ask" cannot be honoured -- there is nobody
    # to ask. Silently promoting it to "auto" would let a one-line command run
    # arbitrary shell, so instead we drop to readonly unless the user opts in
    # with --yes. Explicit is better than surprising.
    if cfg.approval == "ask":
        if getattr(args, "yes", False):
            cfg.approval = "auto"
        else:
            cfg.approval = "readonly"
            ui.info("non-interactive: read-only tools only "
                    "(pass --yes to allow writes and commands)")
    agent, plan = await _build_agent(cfg, args, interactive=False)
    out = await _drive(agent, " ".join(args.prompt), args.show_reasoning)
    await _shutdown(agent)
    return 0 if out else 1


def cmd_hw(cfg: Config, args) -> int:
    hw = detect(refresh=True)
    ui.console.print(hw_summary(hw))
    if args.measure:
        with ui.console.status("measuring memory bandwidth..."):
            bw = measure_bandwidth()
        ui.info(f"microbenchmark floor: {bw:.1f} GB/s (numpy overhead means "
                f"hand-written kernels go faster)")
    return 0


def cmd_plan(cfg: Config, args) -> int:
    if args.profile:
        if args.profile in ("list", "ls"):
            ui.console.print("\n".join(profiles.names()))
            return 0
        try:
            hw = profiles.get(args.profile)
        except KeyError as e:
            ui.error(str(e))
            return 1
        ui.info(f"planning for profile {args.profile}")
    else:
        hw = detect()

    if args.all:
        rows = []
        for name in profiles.names():
            h = profiles.get(name)
            p = M.plan(h, model=args.model, quant=args.quant, ctx=args.ctx,
                       prefer=args.prefer)
            rows.append([name, f"{h.ram_mb // 1024}G", f"{h.vram_mb // 1024}G",
                         p.model.alias, p.quant, f"{p.total_gb:.1f}G",
                         f"{p.ctx // 1024}K", f"{p.predicted_tps:.0f}"])
        ui.table("plan on every machine class",
                 ["profile", "ram", "vram", "model", "quant", "size", "ctx",
                  "tok/s"], rows)
        return 0

    plan = M.plan(hw, model=args.model, quant=args.quant, ctx=args.ctx,
                  prefer=args.prefer)
    ui.plan_panel(plan)
    return 0


def cmd_models(cfg: Config, args) -> int:
    if args.installed:
        inst = hub.installed()
        if not inst:
            ui.info(f"nothing downloaded yet in {models_dir()}")
            return 0
        rows = [[name, q, f"{gb:.2f} GB", str(p)] for name, q, p, gb in inst]
        ui.table("downloaded", ["model", "quant", "size", "path"], rows)
        ui.info(f"{sum(gb for *_, gb in inst):.1f} GB total")
        return 0
    if args.quants:
        try:
            spec = M.resolve(args.quants)
        except KeyError as e:
            ui.error(str(e))
            return 1
        files = hub.list_ggufs(spec.repo)
        if not files:
            ui.error(f"could not reach {spec.repo}")
            return 1
        budget = detect().budget_mb() / 1024
        rows = []
        for f in sorted(files, key=lambda x: x.size):
            note = "risky" if f.quant in hub.RISKY else (
                "not for serving" if f.quant in hub.SERVING_EXCLUDED else "")
            rows.append([f.quant, f"{f.size_gb:.2f} GB",
                         f"{hub.quality(f.quant):.3f}",
                         "yes" if f.size_gb <= budget else "", note])
        ui.table(f"{spec.alias} quants  (budget {budget:.1f} GB)",
                 ["quant", "size", "quality", "fits", "note"], rows)
        return 0
    _print_models()
    return 0


def cmd_setup(cfg: Config, args) -> int:
    """Build (if needed) and load revo's compiled core, and say how it went."""
    ensure_dirs()
    hw = detect()
    ui.info(f"{hw.os} {hw.arch}: building and loading revo's engine")
    from .native import corelib
    try:
        with ui.console.status("compiling revo's engine...", spinner="dots"):
            lib = corelib.load()
    except Exception as e:
        ui.error(f"revo's engine could not be built: {e}")
        return 1
    if lib is None:
        reason = (corelib.error() or "no reason given").strip()
        ui.error("revo's engine could not be built")
        for line in reason.splitlines()[:12]:
            ui.console.print(f"   {line}", markup=False, highlight=False)
        ui.info("a C compiler is needed once; `revo doctor` shows what is missing")
        return 1
    ui.ok(f"revo's engine is ready: {corelib.describe()}")
    simd = corelib.simd_line()
    (ui.warn if "FAILED" in simd else ui.info)(simd)
    return 0


# ---------------------------------------------------------------------------
# the model hub
# ---------------------------------------------------------------------------
_REVO_ARCH = ("qwen3", "qwen2", "qwen3moe", "gpt-oss", "llama")
_REVO_FAMILY = ("qwen3", "qwen2", "qwen2.5", "qwen3.5", "glm5", "qwen4")
_REVO_QUANT = re.compile(r"(f32|f16|q8_k|q2_k|q3_k|q4_0|iq4_nl|iq2_xxs|iq1_s|iq1_m|q4_k|q5_k|q6_k|q8_0|iq2_xs|iq2_s|iq2_m|iq3_xxs|iq3_xs|iq3_s|iq3_m|iq4_xs)")


def engine_for(spec, quant: str, path=None) -> str:
    """"revo" when revo's engine can run this, else "unsupported": checked on
    the file if it is here, else judged from the architecture and the quant's
    name."""
    if path is not None:
        try:
            from .native import fast as _fast
            return "revo" if _fast.can_run(path)[0] else "unsupported"
        except Exception:
            return "unsupported"
    if (spec.arch in M.RUNNABLE_ARCH and spec.family not in M.UNRUNNABLE_FAMILY
            and _REVO_QUANT.search(quant or "")):
        return "revo"
    return "unsupported"


def hub_search(query: str, limit: int = 20) -> list[dict]:
    """GGUF repos on HuggingFace matching a query, most downloaded first."""
    import httpx
    r = httpx.get(f"{hub.HF_ENDPOINT}/api/models",
                  params={"search": query, "filter": "gguf", "sort": "downloads",
                          "direction": "-1", "limit": str(limit)},
                  timeout=15.0, follow_redirects=True)
    r.raise_for_status()
    return [{"repo": m.get("id") or m.get("modelId") or "",
             "downloads": int(m.get("downloads") or 0),
             "likes": int(m.get("likes") or 0)} for m in r.json()]


def _hub_files(spec) -> list:
    """Every servable file of a model, smallest first, mirrors included."""
    return sorted((f for f in M.available_quants(spec)
                   if f.quant not in hub.SERVING_EXCLUDED), key=lambda f: f.size)


def _recommended(files: list, hw, spec=None):
    """The file to suggest on this machine: the best one the engine runs that
    fits in RAM, else the smallest."""
    if spec is not None:
        files = [f for f in files if engine_for(spec, f.quant) == "revo"] or files
    if not files:
        return None
    runs = [f for f in files if f.quant not in hub.RISKY] or files
    # what a model only ever reads from the drive (Qwen4's n-gram table)
    # does not count against RAM
    spare = float(getattr(spec, "disk_only_gb", 0.0) or 0.0)
    return hub.best_fit(runs, hw.budget_mb() / 1024 + spare) or \
        min(files, key=lambda f: f.size)


def _hub_rows_for(spec, hw, free_gb: float, ram_gb: float,
                  files=None, numbered: bool = False) -> list[list[str]]:
    files = _hub_files(spec) if files is None else files
    rec = _recommended(files, hw, spec)
    rows = []
    for n, f in enumerate(files, 1):
        local = hub.find_local(f.repo, f.quant)
        try:
            p_ = M.plan(hw, model=spec.alias, quant=f.quant)
            tps = f"{p_.predicted_tps:.0f}" + (
                f"-{p_.predicted_tps_max:.0f}" if p_.predicted_tps_max > 0 else "")
        except Exception:
            tps = "?"
        need = f.size_gb + 0.7
        fit = ("yes" if need <= free_gb else
               "tight" if need <= ram_gb - 2.0 else "no: SSD")
        note = [x for x in (
            "recommended here" if rec is not None and f.quant == rec.quant else "",
            "installed" if local else "",
            "low quality" if f.quant in hub.RISKY else "",
            "no disk space" if hub.disk_room_gb(f.size_gb, hw.disk_free_gb) < 0
            and not local else "") if x]
        row = [f.quant, f"{f.size_gb:.1f} GB", hub.tier(f.size_gb), fit, tps,
               engine_for(spec, f.quant, local), ", ".join(note)]
        rows.append(([str(n)] if numbered else []) + row)
    return rows


_HUB_COLS = ["quant", "size", "made for", "in RAM", "tok/s", "engine", ""]


def _interactive() -> bool:
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except Exception:
        return False


def pick_quant(spec, hw):
    """Show every size of a model and ask which to download. Returns the
    file, or None if the user backs out."""
    from .hw import fit_now
    files = _hub_files(spec)
    if not files:
        ui.error(f"could not list {spec.repo} (offline?)")
        return None
    rec = _recommended(files, hw, spec)
    ram_gb = hw.ram_mb / 1024
    ui.table(f"{spec.alias}: pick a size  ({ram_gb:.0f} GB RAM, "
             f"{hw.disk_free_gb:.0f} GB of disk free)", ["#"] + _HUB_COLS,
             _hub_rows_for(spec, hw, fit_now(0.0, hw)["free_gb"], ram_gb,
                           files=files, numbered=True))
    default = files.index(rec) + 1 if rec in files else 1
    while True:
        try:
            ans = input(f"number or quant name [{default} = {files[default - 1].quant}], "
                        f"q to cancel: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if ans in ("q", "quit", "n", "no"):
            return None
        if not ans:
            return files[default - 1]
        if ans.isdigit() and 1 <= int(ans) <= len(files):
            return files[int(ans) - 1]
        hit = hub.best_fit(files, 1e9, want=ans)
        if hit:
            return hit
        ui.warn("not one of the rows above")


def _starter_models(hw) -> list:
    """Models worth offering on a first run: ones the engine runs, best first."""
    ram_gb = hw.ram_mb / 1024
    out = []
    for m in M.REGISTRY.values():
        if (m.kind not in ("chat", "coder") or m.custom
                or m.arch not in M.RUNNABLE_ARCH or m.family in M.UNRUNNABLE_FAMILY):
            continue
        out.append(m)
    out.sort(key=lambda m: (-(m.params_b * 2.0 / 8 <= ram_gb), -m.capability))
    return out


def first_run_pick(hw):
    """Nothing is downloaded: show the hub, let the user pick a model and a
    size, download it. Returns (alias, quant) or None."""
    ui.console.print("[bold]Welcome to revo.[/] No model is downloaded yet, "
                     "so pick one. Any size of any model can be chosen; the "
                     "label says which class of computer it is made for.")
    ms = _starter_models(hw)[:16]
    best = M.plan(hw).model.alias
    rows = [[str(n), m.alias, f"{m.params_b:g}B" + (" MoE" if m.is_moe else ""),
             (m.notes or "")[:58], "recommended for this PC" if m.alias == best else ""]
            for n, m in enumerate(ms, 1)]
    ui.table("model hub", ["#", "model", "size", "", ""], rows)
    default = next((n for n, m in enumerate(ms, 1) if m.alias == best), 1)
    while True:
        try:
            ans = input(f"number, a model name, or a HuggingFace user/repo "
                        f"[{default} = {ms[default - 1].alias}], q to quit: ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if ans.lower() in ("q", "quit"):
            return None
        try:
            spec = (ms[default - 1] if not ans else
                    ms[int(ans) - 1] if ans.isdigit() and 1 <= int(ans) <= len(ms)
                    else M.resolve(ans))
            break
        except Exception as e:
            ui.warn(str(e))
    f = pick_quant(spec, hw)
    if f is None:
        return None
    from types import SimpleNamespace
    rc = cmd_pull(None, SimpleNamespace(model=spec.alias, quant=f.quant, fit=None,
                                        vision=False, dry_run=False))
    return (spec.alias, f.quant) if rc == 0 else None


def cmd_hub(cfg: Config, args) -> int:
    ensure_dirs()
    hw = detect()
    action = (args.action or "list").lower()
    target = " ".join(args.target or []).strip()
    from .hw import fit_now
    free_gb = fit_now(0.0, hw)["free_gb"]
    ram_gb = hw.ram_mb / 1024

    if action in ("list", "ls"):
        inst = hub.installed()
        if inst:
            rows = []
            for name, q, path, gb in inst:
                spec = next((m for m in M.REGISTRY.values()
                             if m.repo.split("/")[-1] == name
                             or name in [r.split("/")[-1] for r in m.alt_repos]), None)
                alias = spec.alias if spec else name
                try:
                    tps = f"{M.plan(hw, model=alias, quant=q).predicted_tps:.0f}" if spec else "?"
                except Exception:
                    tps = "?"
                rows.append([alias, q, f"{gb:.1f} GB",
                             "yes" if gb + 0.7 <= free_gb else "tight", tps,
                             engine_for(spec, q, path) if spec else "?"])
            ui.table("on this machine", ["model", "quant", "size", "fits now",
                                         "~tok/s", "engine"], rows)
        else:
            ui.info("nothing downloaded yet")
        picks = []
        for m in M.REGISTRY.values():
            if m.kind not in ("chat", "coder") or m.experimental or m.custom:
                continue
            try:
                pl = M.plan(hw, model=m.alias)
            except Exception:
                continue
            if pl.weights_gb + 0.7 > ram_gb - 2.0:
                continue
            picks.append((m.capability, m, pl))
        picks.sort(key=lambda t: -t[0])
        rows = [[m.alias, f"{m.params_b:g}B" + (" MoE" if m.is_moe else ""),
                 pl.quant, f"{pl.weights_gb:.1f} GB", f"{pl.predicted_tps:.0f}",
                 engine_for(m, pl.quant),
                 "installed" if hub.find_local_spec(m, pl.quant) else ""]
                for _, m, pl in picks[:14]]
        ui.table(f"recommended for this machine ({ram_gb:.0f} GB RAM)",
                 ["model", "size", "quant", "download", "~tok/s", "engine", ""],
                 rows)
        ui.info("revo hub catalog            gpt-oss, DeepSeek, Kimi: what runs here")
        ui.info("revo hub search <words>     find any GGUF model on HuggingFace")
        ui.info("revo hub info <model>       every size of one model, and what fits")
        ui.info("revo hub add <model>        download it      revo -m <model> to run")
        return 0

    if action in ("catalog", "catalogue", "all"):
        from . import catalog
        hub.prefetch([e.repo for e in catalog.CATALOG])
        for fam in catalog.families():
            rows = []
            for e in catalog.CATALOG:
                if e.family != fam:
                    continue
                try:
                    files = [f for f in hub.list_ggufs(e.repo)
                             if f.quant not in hub.SERVING_EXCLUDED]
                except Exception:
                    files = []
                small = min((f.size_gb for f in files), default=0.0)
                local = hub.find_local(e.repo)
                kind = (f"{e.params_b:g}B, {e.active_b:g}B per token"
                        if e.is_moe else f"{e.params_b:g}B")
                rows.append([e.alias, kind,
                             f"{small:.1f} GB" if small else "?",
                             catalog.verdict(small, ram_gb, hw.disk_free_gb,
                                             local is not None),
                             "installed" if local else ""])
            ui.table(fam, ["model", "size", "smallest file", "on this machine", ""],
                     rows)
        ui.info("revo hub info <model>   every file of one model     "
                "revo hub add <model>   download")
        return 0

    if action == "search":
        if not target:
            ui.error("usage: revo hub search <words>")
            return 1
        try:
            hits = hub_search(target, limit=args.limit)
        except Exception as e:
            ui.error(f"could not search HuggingFace: {e}")
            return 1
        if not hits:
            ui.info("no GGUF repos match")
            return 0
        ui.table(f"GGUF models matching '{target}'", ["repo", "downloads", "likes"],
                 [[h["repo"], f"{h['downloads']:,}", f"{h['likes']:,}"] for h in hits])
        ui.info("revo hub info <repo>   to see sizes and what fits here")
        return 0

    if action in ("info", "show", "add", "install", "pull", "rm", "remove"):
        if not target:
            ui.error(f"usage: revo hub {action} <model or user/repo>")
            return 1
        try:
            spec = M.resolve(target.split()[0])
        except Exception as e:
            ui.error(str(e))
            return 1

    if action in ("info", "show"):
        kind = (f"mixture of experts, {spec.n_experts_used} of {spec.n_experts} "
                f"per token" if spec.is_moe else "dense")
        ui.console.print(f"[bold]{spec.alias}[/]  {spec.repo}")
        ui.console.print(f"  {spec.params_b:g}B parameters, {kind}, "
                         f"{spec.layers} layers, architecture {spec.arch}, "
                         f"context up to {spec.max_ctx:,}")
        if spec.notes:
            ui.console.print(f"  [dim]{spec.notes}[/]")
        try:
            rows = _hub_rows_for(spec, hw, free_gb, ram_gb)
        except Exception as e:
            ui.error(f"could not list files: {e}")
            return 1
        ui.table(f"sizes  ({free_gb:.1f} GB of RAM free now, "
                 f"{ram_gb:.0f} GB installed)", _HUB_COLS, rows)
        ui.info("made for: low end = 8 GB RAM, mid range = 16 GB, "
                "high end = 32-64 GB, workstation = more")
        ui.info(f"revo hub add {spec.alias} [--quant Q]")
        return 0

    if action in ("add", "install", "pull"):
        args.model = spec.alias
        return cmd_pull(cfg, args)

    if action in ("rm", "remove"):
        import shutil
        gone = 0
        names = {r.split("/")[-1] for r in (spec.repo,) + tuple(spec.alt_repos)}
        for name, q, path, gb in hub.installed():
            if name not in names:
                continue
            if args.quant and q != args.quant.lower():
                continue
            folder = Path(path).parent
            if not args.yes:
                try:
                    ans = input(f"delete {name} @ {q} ({gb:.1f} GB)? [y/N] ")
                except EOFError:
                    ans = ""
                if ans.strip().lower() not in ("y", "yes"):
                    continue
            shutil.rmtree(folder, ignore_errors=True)
            ui.ok(f"removed {name} @ {q}, freed {gb:.1f} GB")
            gone += 1
        if not gone:
            ui.info(f"nothing of {spec.alias} to remove")
        elif "/" in spec.alias and hub.find_local_spec(spec) is None:
            M.forget_custom(spec.alias)
        return 0

    ui.error(f"unknown hub action {action!r}: list, search, info, add, rm")
    return 1


def cmd_app(cfg: Config, args) -> int:
    from . import app as app_mod
    return app_mod.serve(cfg, args)


def cmd_modulator(cfg: Config, args) -> int:
    from . import modulator
    if args.action in ("on", "off"):
        cfg.modulator = args.action == "on"
        cfg.save()
    if args.action in ("install", "on") and not modulator.installed():
        try:
            with ui.console.status("fetching and building Modulator"):
                modulator.install()
        except (modulator.Problem, OSError) as e:
            ui.error(f"Modulator was not installed: {e}")
            return 1
    state = ("not installed (`revo modulator install`)" if not modulator.installed()
             else "on" if cfg.modulator else "installed, switched off")
    ui.info(f"Modulator: {state}; self-review {'on' if cfg.modulator_review else 'off'}")
    return 0


def cmd_claude(cfg: Config, args) -> int:
    from . import claude_code
    return claude_code.run(cfg, args)


def pull_draft_head(cfg: Config, spec, gguf, args, free_gb: float):
    """A model whose architecture the engine can draft for: fetch its draft
    head too, into the place the engine looks (hub.draft_dir). Skipped with
    --no-draft, REVO_DRAFT=0 or draft = false. Never fails the pull.
    Returns the head's path, the file it would fetch (--dry-run), or None."""
    from .native import draft
    if getattr(args, "no_draft", False) or not draft.enabled(cfg) \
            or spec.arch not in draft.DRAFT_ARCHS:
        return None
    repo = gguf.repo or spec.repo
    have = hub.find_local(repo, draft_head=True)
    if have is not None:
        return have
    head = None
    for r in dict.fromkeys(x for x in (spec.draft_repo, repo, spec.repo) if x):
        head = hub.best_draft_head(hub.list_draft_heads(r))
        if head is not None:
            break
    if head is None:
        return None
    if hub.disk_room_gb(head.size_gb, free_gb) < 0:
        ui.warn(f"no room for the draft head ({head.size_gb:.1f} GB); the model "
                f"runs without it, only slower")
        return None
    if getattr(args, "dry_run", False):
        ui.info(f"would also download its draft head {head.path} "
                f"({head.size_gb:.1f} GB): it guesses tokens ahead for the model "
                f"to check (--no-draft to skip)")
        return head
    ui.info(f"also fetching its draft head {head.path} ({head.size_gb:.1f} GB): "
            f"it guesses tokens ahead for the model to check")
    try:
        # under the model's own folder, whichever repo the head came from
        p = hub.download(head.repo, head, dest=hub.draft_dir(repo))
    except Exception as e:
        ui.warn(f"draft head download failed ({e}); the model runs without it")
        return None
    ui.ok(f"draft head at {p}")
    return p


def pull_draft_model(cfg: Config, spec, args, free_gb: float):
    """A big model gets a small one that drafts for it: the 4B of its family
    (M.default_drafter), fetched with it. Skipped with --no-draft,
    REVO_DRAFT=0, draft = false or a draft_model of your own. Never fails
    the pull. Returns its path, the file it would fetch (--dry-run) or None."""
    from .native import draft
    if getattr(args, "no_draft", False) or not draft.enabled(cfg) \
            or (cfg.draft_model or "").strip().lower() not in ("", "auto"):
        return None
    small = M.default_drafter(spec)
    if small is None:
        return None
    have = hub.find_local_spec(small)
    if have is not None:
        return have
    try:
        files = M.available_quants(small)
    except Exception:
        files = []
    ok = [f for f in files if engine_for(small, f.quant) == "revo"]
    g = hub.best_fit(ok, 1e9, want="q4_k_m") or hub.best_fit(ok, 4.0)
    if g is None:
        return None
    why = (f"{small.alias} @ {g.quant} ({g.size_gb:.1f} GB): a small model "
           f"that guesses tokens ahead for {spec.alias} to check")
    if hub.disk_room_gb(g.size_gb, free_gb) < 0:
        ui.warn(f"no room on the drive for {why}")
        return None
    if getattr(args, "dry_run", False):
        ui.info(f"would also download {why} (--no-draft to skip)")
        return g
    ui.info(f"also fetching {why} (--no-draft to skip)")
    try:
        p = hub.download(g.repo or small.repo, g)
    except Exception as e:
        ui.warn(f"its download failed ({e}); {spec.alias} runs without it")
        return None
    ui.ok(f"draft model at {p}")
    return p


def cmd_pull(cfg: Config, args) -> int:
    ensure_dirs()
    hw = detect()
    try:
        spec = M.resolve(args.model)
    except KeyError as e:
        ui.error(str(e))
        return 1
    files = M.available_quants(spec)       # its own repo, then its mirrors
    if not files:
        ui.error(f"could not list {spec.repo} (offline?)")
        return 1
    budget = hw.budget_mb() / 1024
    free = hw.disk_free_gb
    if args.quant and args.quant.lower() in ("full", "max", "uncompressed"):
        # the model as it was released: the largest file that is served
        args.quant = max((f for f in files if f.quant not in hub.SERVING_EXCLUDED),
                         key=lambda f: f.size, default=None)
        args.quant = args.quant.quant if args.quant else "full"
    if args.quant:
        gguf = hub.best_fit(files, 1e9, want=args.quant)
        if not gguf:
            ui.error(f"{args.quant} is not published for {spec.repo}")
            ui.info("available: " + ", ".join(sorted(f.quant for f in files)))
            return 1
    elif getattr(args, "fit", None) is None and _interactive() \
            and not getattr(args, "yes", False):
        gguf = pick_quant(spec, hw)        # no size named: ask
        if gguf is None:
            return 1
    elif getattr(args, "fit", None) == "ram":
        plan = M.plan(hw, model=spec.alias)
        gguf = hub.best_fit(files, 1e9, want=plan.quant) or \
            hub.best_fit(files, budget)
        if not gguf:
            ui.error(f"nothing in {spec.repo} fits {budget:.1f} GB")
            return 1
    else:
        # Default: the best file this disk can hold, whatever the RAM. Only
        # files the engine can read count; if it reads none, take the best
        # anyway and say so below.
        gguf = hub.best_for_disk(
            files, free, lambda q: engine_for(spec, q) == "revo") or \
            hub.best_for_disk(files, free)
        if not gguf:
            small = min(files, key=lambda f: f.size)
            ui.error(f"no file of {spec.alias} fits: the smallest is "
                     f"{small.size_gb:.1f} GB and {free:.0f} GB is free"
                     + (f" (files over {hub.BIG_FILE_GB:g} GB must leave "
                        f"{hub.BIG_FILE_RESERVE_GB:g} GB)"
                        if small.size_gb > hub.BIG_FILE_GB else ""))
            return 1

    ui.info(f"{spec.alias} @ {gguf.quant}  {gguf.size_gb:.2f} GB"
            f"  ({len(gguf.shards)} file(s))")
    if hub.find_local(gguf.repo, gguf.quant) is not None:
        ui.ok("already downloaded")
        pull_draft_head(cfg, spec, gguf, args, free)
        pull_draft_model(cfg, spec, args, free)
        return 0
    room = hub.disk_room_gb(gguf.size_gb, free)
    if room < 0:
        if gguf.size_gb > hub.BIG_FILE_GB and gguf.size_gb <= free:
            ui.error(f"{free:.0f} GB is free; a file over {hub.BIG_FILE_GB:g} GB "
                     f"must leave {hub.BIG_FILE_RESERVE_GB:g} GB, so this needs "
                     f"{gguf.size_gb + hub.BIG_FILE_RESERVE_GB:.0f} GB")
        else:
            ui.error(f"only {free:.0f} GB free on disk")
        return 1
    if engine_for(spec, gguf.quant) != "revo":
        ui.warn("revo's engine cannot run this file yet; it will download "
                "but not start")
    if gguf.size_gb > budget:
        ui.warn(f"larger than the {budget:.1f} GB memory budget; it will page "
                f"from disk while running")
    if gguf.quant in hub.RISKY:
        ui.warn(f"{gguf.quant} is an aggressive quant; quality will suffer")

    if getattr(args, "dry_run", False):
        ui.info(f"would download from {gguf.repo or spec.repo}; "
                f"{room:.0f} GB would stay free")
        pull_draft_head(cfg, spec, gguf, args, free - gguf.size_gb)
        pull_draft_model(cfg, spec, args, free - gguf.size_gb)
        return 0

    def prog(i, n, rel):
        ui.info(f"  [{i + 1}/{n}] {rel}")

    try:
        path = hub.download(gguf.repo or spec.repo, gguf, on_progress=prog)
    except Exception as e:
        ui.error(f"download failed: {e}")
        return 1
    ui.ok(f"downloaded to {path}")
    pull_draft_head(cfg, spec, gguf, args, free - gguf.size_gb)
    pull_draft_model(cfg, spec, args, free - gguf.size_gb)

    if spec.vision or getattr(args, "vision", False):
        projs = hub.list_projectors(spec.repo)
        if projs:
            ui.info(f"vision model: also fetching projector {projs[0].path}")
            try:
                hub.download(spec.repo, projs[0])
            except Exception as e:
                ui.warn(f"projector download failed: {e}")

    try:
        from . import gguf as gg
        ui.console.print()
        ui.console.print(gg.describe(gg.read_local(path)))
    except Exception:
        pass
    return 0


async def cmd_bench(cfg: Config, args) -> int:
    """Measure the engine the way a session uses it: load, prompt, decode."""
    agent, plan = await _build_agent(cfg, args, interactive=False)
    with ui.console.status("measuring end-to-end..."):
        r = await bench_mod.live_bench(agent.engine, gen_tokens=args.gen)
    ui.kv(r, "live throughput")
    await _shutdown(agent)
    return 0


def cmd_serve(cfg: Config, args) -> int:
    from .server import lan_addresses, serve
    ensure_dirs()
    host = args.host or ("0.0.0.0" if args.lan else cfg.host)
    port = args.port or cfg.port
    cfg.host, cfg.port = host, port
    if args.model:
        cfg.model = args.model
    cfg.save()

    hw = detect()
    ui.console.print(f"[bold magenta]revo serve[/] {__version__}")
    ui.info(f"{hw.cpu}  {hw.ram_mb / 1024:.0f} GB  {hw.backend}")
    if host in ("0.0.0.0", "::"):
        ui.console.print()
        ui.console.print("[bold]connect from another machine:[/]")
        for addr in lan_addresses(port):
            ui.console.print(f"  revo connect {addr} --token {cfg.token} --save")
        ui.console.print()
        ui.warn("anyone with that token can run inference here. It does not "
                "give them access to this machine's files.")
    else:
        ui.info(f"listening on http://{host}:{port} "
                f"(loopback only; pass --lan to expose)")
    ui.info("tools execute on the client, not here")
    ui.info("Claude Code can use this server: `revo claude --print-env` "
            "prints its settings")
    try:
        serve(cfg, host=host, port=port)
    except KeyboardInterrupt:
        pass
    return 0


async def cmd_connect(cfg: Config, args) -> int:
    token = args.token or cfg.token
    eng = RemoteEngine(args.url, token=token)
    try:
        await eng.start()
    except Exception as e:
        ui.error(f"cannot reach {args.url}: {e}")
        return 1
    info = await eng.info()
    ui.ok(f"connected to {info.get('host', '?')} "
          f"({info.get('name')} {info.get('version')})")
    hwd = info.get("hardware") or {}
    ui.kv({"cpu": hwd.get("cpu", "?"),
           "ram": f"{(hwd.get('ram_mb') or 0) / 1024:.0f} GB",
           "backend": hwd.get("backend", "?"),
           "bandwidth": f"{hwd.get('bandwidth_gbs', 0):.0f} GB/s",
           "loaded": ", ".join(l["alias"] for l in info.get("loaded") or [])
                     or "none",
           "tools run on": info.get("tools_run_on", "client")}, "host")
    if args.save:
        cfg.remote = args.url
        cfg.token = token
        cfg.save()
        ui.ok(f"saved; `revo chat` now uses {args.url}")
        ui.info("run  revo config set remote \"\"  to go back to local")
    await eng.stop()
    return 0


def cmd_config(cfg: Config, args) -> int:
    from dataclasses import asdict
    if args.key and args.value is not None:
        try:
            cfg.set(args.key, args.value)
        except KeyError:
            ui.error(f"unknown setting {args.key!r}")
            return 1
        cfg.save()
        ui.ok(f"{args.key} = {getattr(cfg, args.key)!r}")
        return 0
    data = asdict(cfg)
    if args.key:
        if args.key not in data:
            ui.error(f"unknown setting {args.key!r}")
            return 1
        ui.console.print(f"{args.key} = {data[args.key]!r}")
        return 0
    redacted = dict(data)
    if redacted.get("token"):
        redacted["token"] = redacted["token"][:6] + "..."
    ui.kv({k: repr(v) for k, v in sorted(redacted.items())},
          f"config  ({revo_home() / 'config.json'})")
    return 0


def cmd_doctor(cfg: Config, args) -> int:
    hw = detect(refresh=True)
    problems: list[str] = []
    notes: list[str] = []

    ui.console.print("[bold]hardware[/]")
    ui.console.print(hw_summary(hw))
    from . import thermal
    reading = thermal.read()
    if not reading.known:
        ui.warn("temperature: this machine reports none, so revo cannot "
                "pause when it overheats")
    elif cfg.temp_pause_c <= 0:
        ui.info(f"temperature: {thermal.describe(reading)}; pausing is off")
    elif reading.temp_c is None:
        ui.ok(f"temperature: {thermal.describe(reading)}; revo pauses when "
              f"the system reports serious heat")
    else:
        ui.ok(f"temperature: {thermal.describe(reading)}; revo pauses at "
              f"{cfg.temp_pause_c:g}°C and carries on at {cfg.temp_resume_c:g}°C")
        if sys.platform == "win32" and cfg.rest_when_slow:
            ui.info("  on some laptops this sensor is not the processor's and "
                    "never moves; revo also pauses when the processor's clock "
                    "collapses under load, which needs no sensor")
    from . import power as _power
    _bat = _power.battery()
    _weak = _power.weak_charger(_bat)
    if _weak:
        ui.warn("power: " + _weak)
        problems.append("the charger is giving the laptop little power")
    elif _bat and _bat["mains"]:
        ui.ok("power: on mains" + (f", the battery charging at {_bat['watts']:.0f} W"
                                   if _bat["charging"] else ""))

    ui.console.print()
    ui.console.print("[bold]models[/]")
    inst = hub.installed()
    if not inst:
        problems.append("no models downloaded - run `revo pull 30b`")
        ui.error("none downloaded")
    else:
        for name, q, p, gb in inst:
            ui.ok(f"{name} @ {q}  {gb:.1f} GB")

    ui.console.print()
    ui.console.print("[bold]python environment[/]")
    for mod, why in (("httpx", "HTTP"), ("fastapi", "serve"),
                     ("uvicorn", "serve"), ("rich", "output"),
                     ("huggingface_hub", "pull"), ("numpy", "bandwidth test"),
                     ("prompt_toolkit", "line editing")):
        try:
            __import__(mod)
            ui.ok(mod)
        except ImportError:
            msg = f"{mod} missing (needed for {why})"
            (problems if mod in ("httpx", "rich", "huggingface_hub")
             else notes).append(msg)
            ui.warn(msg)

    ui.console.print()
    ui.console.print("[bold]revo's engine[/]")
    from .native import corelib as _corelib
    if _corelib.load() is not None:
        ui.ok(f"compiled and loaded: {_corelib.describe()}")
        # each hand-written kernel is compared with plain C when the core loads
        _simd = _corelib.simd_line()
        (ui.warn if "FAILED" in _simd else ui.ok)(_simd)
        try:
            from .native import gpu as _gpu
            found = _gpu.adapters()
            if not found:
                ui.info("GPU: none found; models run on the processor")
            else:
                try:
                    _gpu.choose("auto")
                    ui.ok(f"GPU: {found[0]['name']} ({found[0]['backend']}) is used "
                          f"for models that fit on it")
                except _gpu.GpuUnavailable as e:
                    ui.info(f"GPU: {e}")
        except Exception as e:
            ui.info(f"GPU: not used ({e})")
    else:
        why = (_corelib.error() or "no reason given").strip().splitlines()[0]
        msg = f"revo's engine is not available: {why} - run `revo setup`"
        problems.append(msg)
        ui.error(msg)

    ui.console.print()
    ui.console.print("[bold]extensions[/]")
    cmds = load_commands(os.getcwd())
    if cmds:
        ui.ok(f"{len(cmds)} slash command(s): "
              + ", ".join("/" + k for k in sorted(cmds)))
    else:
        ui.console.print(f"   [grey50]no slash commands; add a .md file to "
                         f"{revo_home() / 'commands'}[/]")
    from .hooks import load_hooks
    hooks, hook_problems = load_hooks(os.getcwd(), revo_home())
    if hooks:
        ui.ok(f"{len(hooks)} hook(s): "
              + ", ".join(f"{h.event}:{h.match}" for h in hooks[:6]))
    else:
        ui.console.print("   [grey50]no hooks configured[/]")
    from .mcp import load_server_specs
    specs, mcp_problems = load_server_specs(os.getcwd(), revo_home())
    if specs:
        ui.ok(f"{len(specs)} MCP server(s): " + ", ".join(sorted(specs)))
    else:
        ui.console.print("   [grey50]no MCP servers configured[/]")
    for mp in mcp_problems:
        problems.append(f"mcp: {mp}")
        ui.error(f"mcp: {mp}")
    for hp in hook_problems:
        # A broken hooks file is worth a loud complaint: a guard that fails to
        # load looks exactly like a guard that passed.
        problems.append(f"hooks: {hp}")
        ui.error(f"hooks: {hp}")

    ui.console.print()
    ui.console.print("[bold]numpy reference engine[/]  (--engine numpy)")
    try:
        import numpy as _np
        from .native import quants as _q
        from .native.gguf_file import TYPE_NAMES as _TN
        formats = sorted(_TN[t] for t in _q.SUPPORTED if t in _TN)
        ui.ok(f"available: numpy {_np.__version__}, "
              f"{len(formats)} quant formats ({', '.join(formats[:6])}...)")
        try:
            import threadpoolctl                      # noqa: F401
            ui.ok("threadpoolctl (BLAS thread control: 6.6x faster prefill)")
        except ImportError:
            msg = ("threadpoolctl missing: the native engine cannot cap BLAS "
                   "threads, which measured 6.6x slower prefill")
            notes.append(msg)
            ui.warn(msg)
        try:
            import regex                              # noqa: F401
            ui.ok("regex (exact BPE pre-tokenisation)")
        except ImportError:
            msg = ("regex missing: the native tokenizer falls back to `re`, "
                   "which cannot match \\p{L} and will produce wrong ids")
            notes.append(msg)
            ui.warn(msg)
    except Exception as e:
        notes.append(f"native engine unavailable: {e}")
        ui.warn(f"native engine unavailable: {e}")

    import sqlite3
    try:
        sqlite3.connect(":memory:").execute(
            "CREATE VIRTUAL TABLE t USING fts5(x)")
        ui.ok("sqlite FTS5 (keyword recall)")
    except Exception:
        notes.append("sqlite lacks FTS5; recall falls back to LIKE matching")

    ui.console.print()
    ui.console.print("[bold]storage[/]")
    ui.kv({"home": str(revo_home()), "models": str(models_dir()),
           "disk free": f"{hw.disk_free_gb:.0f} GB"})

    if hw.apple_silicon:
        notes.append("to let Metal address more than ~75% of unified memory: "
                     "sudo sysctl iogpu.wired_limit_mb=<mb>")
    if hw.ram_mb < 8192:
        notes.append(f"{hw.ram_mb / 1024:.1f} GB RAM is tight; expect small models")
    if hw.compute_gpus and hw.compute_gpus[0].shared_memory and hw.backend != "cpu":
        notes.append("integrated GPU: offloading helps prefill, not decode - "
                     "decode speed is set by system memory bandwidth")

    ui.console.print()
    if problems:
        ui.console.print("[bold red]problems[/]")
        for p in problems:
            ui.error(p)
    if notes:
        ui.console.print("[bold yellow]notes[/]")
        for n in notes:
            ui.warn(n)
    if not problems:
        ui.ok("ready")
    return 1 if problems else 0


def cmd_sessions(cfg: Config, args) -> int:
    mem = Memory("_list", cwd=os.getcwd(), register=False)
    rows = []
    for s in mem.sessions(limit=args.limit):
        rows.append([s["id"],
                     time.strftime("%Y-%m-%d %H:%M",
                                   time.localtime(s["started"] or 0)),
                     s.get("model") or "", str(s.get("n") or 0),
                     (s.get("cwd") or "")[-40:]])
    if rows:
        ui.table("sessions", ["id", "started", "model", "entries", "cwd"], rows)
    else:
        ui.info("no sessions recorded yet")
    ui.kv(mem.stats(), "memory")
    mem.close()
    return 0


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------
EPILOG = """examples:
  revo                              start chatting (picks the best model)
  revo "summarise README.md"        one-shot, with tools
  revo setup                        build revo's engine for this machine
  revo pull 30b                     download Qwen3-30B-A3B at a fitting quant
  revo plan --all                   what revo would run on every machine class
  revo bench                        measure the engine's real throughput
  revo serve --lan                  host models for other machines
  revo connect http://box:8777 --save
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="revo",
        description="revo - a local Qwen LLM in your terminal, tuned to the "
                    "machine it runs on.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EPILOG)
    p.add_argument("-v", "--version", action="version",
                   version=f"revo {__version__}")
    sub = p.add_subparsers(dest="cmd")

    def common(sp):
        sp.add_argument("-m", "--model", default="", help="model alias")
        sp.add_argument("-q", "--quant", default="", help="quantisation")
        sp.add_argument("-c", "--ctx", type=int, default=0, help="context size")
        sp.add_argument("--prefer", default="balanced",
                        choices=["balanced", "speed", "quality", "code",
                                 "vision"])
        sp.add_argument("--show-reasoning", action="store_true",
                        help="print the model's thinking, in grey above the "
                             "answer (the default)")
        sp.add_argument("--hide-reasoning", action="store_true",
                        help="show a count of thinking tokens instead of "
                             "the thinking")
        sp.add_argument("--remote", default="", help="use a revo host")
        sp.add_argument("--continue", dest="continue_", action="store_true",
                        help="pick up the most recent session in this folder")
        sp.add_argument("--resume", default="", metavar="ID",
                        help="pick up a named session (see `revo sessions`)")
        sp.add_argument("--engine", default="",
                        choices=("auto", "revo", "numpy",
                                 "core", "own", "native"),
                        metavar="{auto,revo,numpy}",
                        help="inference engine. 'revo' (the default, same as "
                             "'auto') is revo's own compiled engine; 'numpy' "
                             "is the slow pure-numpy reference")
        sp.add_argument("--ram", type=float, default=0,
                        help="cap, in GB, on the RAM revo may hold. The "
                             "rest of the model is read from the SSD as "
                             "needed, which is slower (a mixture of experts "
                             "holding half its experts ran at about 0.6 of "
                             "its RAM speed). Default: all of the machine's "
                             "RAM but 2 GB (32 GB: 30), or 12 on a machine "
                             "of up to 20 GB; -1 for no limit")
        sp.add_argument("--device", choices=["auto", "cpu", "gpu"], default="",
                        help="where the model is computed. auto (the default): "
                             "the graphics processor when there is one and the "
                             "model fits on it, else the processor. gpu: the "
                             "graphics processor even when memory looks too "
                             "small. cpu: the processor")
        sp.add_argument("--max-temp", type=float, default=0, dest="max_temp",
                        help="pause generating when the machine reaches this "
                             "temperature in °C and carry on once it is 10 "
                             "below. Default 92; -1 never pauses")
        sp.add_argument("--yolo", action="store_true",
                        help="never ask before a write or a command (the "
                             "same as approval mode 'auto'). The short list "
                             "of unrecoverable commands is still refused, "
                             "and file tools stay inside the working folder")
        sp.add_argument("--experts", type=int, default=0,
                        help="mixture-of-experts models: experts to run per "
                             "token (fewer is faster and less accurate)")

    c = sub.add_parser("chat", help="interactive session (the default)")
    common(c)
    c.add_argument("prompt", nargs="*")

    r = sub.add_parser("run", help="one-shot prompt with tools, then exit")
    common(r)
    r.add_argument("-y", "--yes", action="store_true",
                   help="allow writes and commands without asking "
                        "(there is no prompt in non-interactive mode)")
    r.add_argument("prompt", nargs="+")

    sub.add_parser("setup", help="build and check revo's engine")

    pl = sub.add_parser("pull", help="download a model")
    pl.add_argument("model")
    pl.add_argument("-q", "--quant", default="")
    pl.add_argument("--vision", action="store_true",
                    help="also fetch the vision projector")
    pl.add_argument("--fit", choices=("disk", "ram"), default=None,
                    help="choose without asking. disk: the best file the free "
                         "disk space can hold (the default when not at a "
                         "terminal). ram: the best that fits in memory")
    pl.add_argument("--dry-run", action="store_true",
                    help="say what would be downloaded and stop")
    pl.add_argument("--no-draft", action="store_true",
                    help="do not also fetch the model's draft head")

    m = sub.add_parser("models", help="list models")
    m.add_argument("--installed", action="store_true", help="only what is local")
    m.add_argument("--quants", default="", metavar="MODEL",
                   help="list every quant published for a model")

    pp = sub.add_parser("plan", help="show the launch plan and the reasoning")
    pp.add_argument("-m", "--model", default="")
    pp.add_argument("-q", "--quant", default="")
    pp.add_argument("-c", "--ctx", type=int, default=0)
    pp.add_argument("--prefer", default="balanced",
                    choices=["balanced", "speed", "quality", "code", "vision"])
    pp.add_argument("--for", dest="profile", default="",
                    help="plan for another machine (or 'list')")
    pp.add_argument("--all", action="store_true",
                    help="plan for every known machine class")

    h = sub.add_parser("hw", help="hardware report")
    h.add_argument("--measure", action="store_true",
                   help="run the memory bandwidth microbenchmark")

    b = sub.add_parser("bench", help="measure the engine's throughput")
    common(b)
    b.add_argument("--gen", type=int, default=64, help="tokens to generate")
    b.add_argument("--live", action="store_true",
                   help="accepted for compatibility: bench always measures "
                        "the running engine")

    sv = sub.add_parser("serve", help="host models for other machines")
    sv.add_argument("--host", default="")
    sv.add_argument("--port", type=int, default=0)
    sv.add_argument("--lan", action="store_true",
                    help="bind 0.0.0.0 so other machines can connect")
    sv.add_argument("-m", "--model", default="", help="default model to serve")

    cc = sub.add_parser("claude", help="run Claude Code with a revo model "
                                       "on this machine answering")
    cc.add_argument("-m", "--model", default="", help="the model to use")
    cc.add_argument("-c", "--ctx", type=int, default=0)
    cc.add_argument("--port", type=int, default=0)
    cc.add_argument("--print-env", action="store_true",
                    help="print the settings for use with `revo serve` "
                         "and stop")
    cc.add_argument("--no-modulator", action="store_true",
                    help="without Modulator's checks")
    cc.add_argument("--no-review", action="store_true",
                    help="with the checks, without the self-review")
    cc.add_argument("claude_args", nargs=argparse.REMAINDER,
                    help="everything else is passed to claude")

    mo = sub.add_parser("modulator", help="checks for `revo claude` that catch "
                                          "a model's mistakes")
    mo.add_argument("action", nargs="?", default="status",
                    choices=["status", "install", "on", "off"])

    cn = sub.add_parser("connect", help="test and save a remote host")
    cn.add_argument("url")
    cn.add_argument("--token", default="")
    cn.add_argument("--save", action="store_true", help="make it the default")

    cf = sub.add_parser("config", help="show or change settings")
    cf.add_argument("key", nargs="?")
    cf.add_argument("value", nargs="?")

    sub.add_parser("doctor", help="check the installation")

    hb = sub.add_parser("hub", help="browse, search, install and remove models")
    hb.add_argument("action", nargs="?", default="list",
                    help="list | search | info | add | rm")
    hb.add_argument("target", nargs="*", help="search words, a model name or "
                                              "a HuggingFace user/repo")
    hb.add_argument("--quant", default="", help="a specific size, e.g. q4_k_m")
    hb.add_argument("--limit", type=int, default=20)
    hb.add_argument("--yes", "-y", action="store_true")
    hb.add_argument("--fit", choices=("disk", "ram"), default=None,
                    help="choose without asking. disk: the best file the free "
                         "disk space can hold (the default when not at a "
                         "terminal). ram: the best that fits in memory")
    hb.add_argument("--dry-run", action="store_true",
                    help="say what would be downloaded and stop")
    hb.add_argument("--no-draft", action="store_true",
                    help="do not also fetch the model's draft head")

    ap = sub.add_parser("app", help="the desktop app: chat, files, terminal "
                                    "and the model hub in one window")
    ap.add_argument("-m", "--model", default="", help="model to load first")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--ram", type=float, default=0)
    ap.add_argument("-c", "--ctx", type=int, default=0)
    ap.add_argument("--browser", action="store_true",
                    help="open in the default browser instead of an app window")
    ap.add_argument("--no-open", action="store_true", help="do not open a window")

    rm = sub.add_parser("rm", help="delete a downloaded model")
    rm.add_argument("target", nargs="+", help="model name or user/repo")
    rm.add_argument("--quant", default="", help="only this size")
    rm.add_argument("--yes", "-y", action="store_true", help="do not ask")
    rm.set_defaults(action="rm", limit=20)

    ss = sub.add_parser("sessions", help="past sessions and memory stats")
    ss.add_argument("--limit", type=int, default=20)

    return p


KNOWN = {"claude", "modulator", "app", "rm", "chat", "run", "setup", "pull", "models", "plan", "hw", "bench", "hub",
         "serve", "connect", "config", "doctor", "sessions"}


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()

    # bare `revo "prompt"` means chat -- and so does `revo --continue`, or any
    # other leading option that belongs to chat rather than to revo itself.
    # Without this second case a flag in first position skips the implicit
    # subcommand and argparse rejects it, which made the documented
    # `revo --continue` fail while `revo chat --continue` worked.
    TOP_LEVEL = {"-h", "--help", "-v", "--version"}
    if argv and argv[0] not in KNOWN and argv[0] not in TOP_LEVEL:
        argv = ["chat"] + argv
    if not argv:
        argv = ["chat"]

    for_claude: list[str] = []
    if argv[0] == "claude":
        # what follows revo's own options belongs to Claude Code, dashes and all
        from .claude_code import split_args
        own, for_claude = split_args(argv[1:])
        argv = ["claude"] + own
    args = parser.parse_args(argv)
    if for_claude:
        args.claude_args = for_claude
    cfg = Config.load()
    if getattr(args, "remote", ""):
        cfg.remote = args.remote
    if getattr(args, "yolo", False):
        cfg.approval = "auto"
    if hasattr(args, "show_reasoning"):
        args.show_reasoning = ((args.show_reasoning or cfg.show_reasoning)
                               and not getattr(args, "hide_reasoning", False))

    cmd = args.cmd or "chat"
    sync = {"hw": cmd_hw, "plan": cmd_plan, "models": cmd_models,
            "setup": cmd_setup, "pull": cmd_pull, "serve": cmd_serve,
            "config": cmd_config, "doctor": cmd_doctor, "hub": cmd_hub,
            "rm": cmd_hub, "sessions": cmd_sessions, "app": cmd_app,
            "claude": cmd_claude, "modulator": cmd_modulator}
    acmd = {"chat": cmd_chat, "run": cmd_run, "bench": cmd_bench,
            "connect": cmd_connect}

    try:
        if cmd in sync:
            return sync[cmd](cfg, args)
        if cmd in acmd:
            return asyncio.run(acmd[cmd](cfg, args))
    except KeyboardInterrupt:
        ui.console.print()
        return 130
    except SystemExit as e:
        return int(e.code or 0)
    except Exception as e:
        if os.environ.get("REVO_DEBUG"):
            raise
        ui.error(f"{type(e).__name__}: {e}")
        ui.info("set REVO_DEBUG=1 for a traceback")
        return 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

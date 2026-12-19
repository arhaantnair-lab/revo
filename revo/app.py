"""revo's desktop app: chat, files, a terminal and the model hub in one window.

`revo app` starts a small web server bound to this computer only and opens it
in an app window. It is a different face on the same thing the terminal runs:
the same engine, the same planner, the same tools, the same memory. Nothing
here re-implements any of them.

The page can read and write files and run commands, so every request must
carry a token that only the window revo opened knows. Without that, any web
page open in a browser on this machine could ask localhost to run a command.
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

# At module level, not inside create_app: with postponed annotations FastAPI
# resolves `request: Request` against this module's globals.
try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
except ImportError:                      # reported when the app is started
    FastAPI = None

from . import hub, models as M
from .config import Config, ensure_dirs, revo_home
from .hw import detect

MAX_EDIT_BYTES = 2_000_000
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache",
             ".pytest_cache", "dist", "build", ".idea", ".vs"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _inside(root: Path, rel: str) -> Path:
    """The path `rel` under root, refusing anything that escapes it."""
    p = (root / (rel or "")).resolve()
    if p != root and root not in p.parents:
        raise ValueError("outside the project folder")
    return p


class Session:
    """The one model and conversation the window is talking to."""

    def __init__(self, cfg: Config, args):
        self.cfg, self.args = cfg, args
        self.root = Path(os.getcwd()).resolve()
        self.agent = None
        self.plan = None
        self.status = "starting"          # starting | loading | ready | no-model | error
        self.detail = ""
        self.busy = False
        self.queue: Optional[asyncio.Queue] = None
        self.task: Optional[asyncio.Task] = None
        self.pending: dict[str, asyncio.Future] = {}
        self.jobs: dict[str, dict] = {}
        self.lock = asyncio.Lock()

    # -- model ---------------------------------------------------------------
    async def load(self, model: str = "", quant: str = "") -> None:
        from . import cli, ui
        async with self.lock:
            await self.unload()
            self.status, self.detail = "loading", model or "best downloaded model"
            args = cli.build_parser().parse_args(["chat"])
            for k, v in vars(self.args).items():
                if k in ("ctx", "ram", "engine", "experts", "prefer") and v:
                    setattr(args, k, v)
            args.model = model or getattr(self.args, "model", "") or ""
            args.quant = quant or ""
            if not args.model and not self.cfg.model \
                    and not await asyncio.to_thread(cli.runnable_downloads):
                self.status, self.detail = "no-model", "nothing downloaded yet"
                return
            try:
                with ui.console.capture() as cap:
                    self.agent, self.plan = await cli._build_agent(
                        self.cfg, args, interactive=False)
                self.agent.approver = self._approver \
                    if self.cfg.approval == "ask" else None
                self.status, self.detail = "ready", cap.get().strip()
            except SystemExit:
                self.agent = None
                self.status = "error"
                self.detail = cap.get().strip() or "the model could not be loaded"
            except Exception as e:
                self.agent = None
                self.status, self.detail = "error", f"{type(e).__name__}: {e}"

    async def unload(self) -> None:
        if self.task and not self.task.done():
            self.task.cancel()
        if self.agent is not None:
            from . import cli
            try:
                await cli._shutdown(self.agent)
            except Exception:
                pass
        self.agent, self.plan = None, None

    def label(self) -> str:
        if self.agent is None:
            return ""
        return getattr(self.agent, "model_label", "") or ""

    # -- chat ----------------------------------------------------------------
    async def _approver(self, tool, args: dict) -> str:
        if self.queue is None:
            return "no"
        aid = secrets.token_hex(6)
        fut = asyncio.get_running_loop().create_future()
        self.pending[aid] = fut
        await self.queue.put({"type": "approval", "id": aid, "name": tool.name,
                              "args": _clip(args)})
        try:
            return await fut
        finally:
            self.pending.pop(aid, None)

    async def _run(self, text: str, q: asyncio.Queue) -> None:
        t0, n = time.time(), 0
        try:
            async for ev in self.agent.run(text):
                if ev.type in ("text", "reasoning"):
                    n += 1
                    await q.put({"type": ev.type, "text": ev.text})
                elif ev.type == "tool_call":
                    await q.put({"type": "tool_call", "name": ev.name,
                                 "args": _clip(ev.args)})
                elif ev.type == "tool_result":
                    r = ev.result
                    await q.put({"type": "tool_result", "name": ev.name,
                                 "ok": bool(r.ok) if r else False,
                                 "text": ((r.display or r.error or r.content)
                                          if r else "")[:4000]})
                elif ev.type == "progress":
                    await q.put({"type": "progress", **(ev.data or {})})
                elif ev.type == "error":
                    await q.put({"type": "error", "text": ev.text})
                elif ev.type in ("status", "route"):
                    await q.put({"type": "status", "text": ev.text})
            dt = max(1e-6, time.time() - t0)
            await q.put({"type": "done", "seconds": round(dt, 1), "chunks": n})
        except asyncio.CancelledError:
            await q.put({"type": "done", "stopped": True})
        except Exception as e:
            await q.put({"type": "error", "text": f"{type(e).__name__}: {e}"})
            await q.put({"type": "done"})
        finally:
            for fut in list(self.pending.values()):
                if not fut.done():
                    fut.set_result("no")
            self.busy = False

    def start_chat(self, text: str) -> asyncio.Queue:
        self.busy = True
        self.queue = q = asyncio.Queue()
        self.task = asyncio.create_task(self._run(text, q))
        return q

    # -- downloads -----------------------------------------------------------
    def start_download(self, spec, gguf) -> dict:
        jid = secrets.token_hex(4)
        dest = hub.local_path(gguf.repo, gguf.quant)
        job = {"id": jid, "model": spec.alias, "quant": gguf.quant,
               "total": gguf.size, "state": "downloading", "error": "",
               "dest": str(dest)}
        self.jobs[jid] = job

        def work():
            try:
                hub.download(gguf.repo, gguf)
                job["state"] = "done"
            except Exception as e:
                job["state"], job["error"] = "failed", f"{type(e).__name__}: {e}"
        threading.Thread(target=work, daemon=True).start()
        return job


def _clip(args: dict) -> dict:
    out = {}
    for k, v in (args or {}).items():
        s = v if isinstance(v, str) else json.dumps(v, default=str)
        out[k] = s if len(s) <= 1500 else s[:1500] + f"... ({len(s)} chars)"
    return out


def _folder_bytes(path: str) -> int:
    total = 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            try:
                total += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return total


def create_app(cfg: Config, args, token: str):
    if FastAPI is None:
        raise RuntimeError("the app needs fastapi and uvicorn: pip install 'revo[serve]'")
    ensure_dirs()
    app = FastAPI(title="revo app", docs_url=None, redoc_url=None, openapi_url=None)
    S = Session(cfg, args)
    app.state.session = S
    hw = detect()
    page = (Path(__file__).parent / "app.html").read_text(encoding="utf-8")

    def check(request: Request) -> None:
        if not secrets.compare_digest(request.headers.get("x-revo-token", ""), token):
            raise HTTPException(403, "bad token")
        # a page from another site cannot set this header without a preflight,
        # and no CORS headers are ever sent, so the preflight fails

    @app.on_event("startup")
    async def _start():
        asyncio.create_task(S.load())

    @app.on_event("shutdown")
    async def _stop():
        await S.unload()

    @app.get("/", response_class=HTMLResponse)
    async def index(t: str = ""):
        if not secrets.compare_digest(t, token):
            raise HTTPException(403, "open revo with `revo app`")
        return HTMLResponse(page.replace("__REVO_TOKEN__", token),
                            headers={"Cache-Control": "no-store",
                                     "Referrer-Policy": "no-referrer"})

    @app.get("/api/state")
    async def state(request: Request):
        check(request)
        from .hw import on_battery
        return {"status": S.status, "detail": S.detail, "model": S.label(),
                "busy": S.busy, "root": str(S.root), "approval": cfg.approval,
                "ram_gb": round(hw.ram_mb / 1024), "disk_free_gb": round(detect().disk_free_gb),
                "cpu": getattr(hw, "cpu", "") or "", "battery": bool(on_battery()),
                "ctx": getattr(S.plan, "ctx", 0) if S.plan else 0,
                "tps": round(getattr(S.plan, "predicted_tps", 0) or 0) if S.plan else 0}

    # -- files ---------------------------------------------------------------
    @app.get("/api/tree")
    async def tree(request: Request, path: str = ""):
        check(request)
        try:
            d = _inside(S.root, path)
            items = []
            for e in sorted(os.scandir(d), key=lambda e: (not e.is_dir(), e.name.lower())):
                if e.is_dir() and e.name in SKIP_DIRS:
                    continue
                items.append({"name": e.name, "dir": e.is_dir(),
                              "path": str(Path(e.path).resolve().relative_to(S.root)).replace("\\", "/")})
            return {"path": path, "items": items[:2000]}
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))

    @app.get("/api/file")
    async def read_file(request: Request, path: str):
        check(request)
        try:
            p = _inside(S.root, path)
            if p.stat().st_size > MAX_EDIT_BYTES:
                raise HTTPException(400, "too large to open in the editor")
            raw = p.read_bytes()
            if b"\x00" in raw[:8000]:
                raise HTTPException(400, "not a text file")
            return {"path": path, "text": raw.decode("utf-8", errors="replace")}
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))

    @app.put("/api/file")
    async def write_file(request: Request):
        check(request)
        body = await request.json()
        try:
            p = _inside(S.root, body.get("path", ""))
            if p == S.root or p.is_dir():
                raise ValueError("not a file")
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".revo-tmp")
            tmp.write_text(body.get("text", ""), encoding="utf-8", newline="")
            os.replace(tmp, p)
            return {"ok": True, "bytes": p.stat().st_size}
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))

    @app.post("/api/root")
    async def set_root(request: Request):
        check(request)
        body = await request.json()
        p = Path(body.get("path", "")).expanduser()
        if not p.is_dir():
            raise HTTPException(400, "not a folder")
        if S.busy:
            raise HTTPException(409, "wait for the reply to finish")
        S.root = p.resolve()
        os.chdir(S.root)
        if S.agent is not None:
            S.agent.tool_ctx.cwd = str(S.root)
            if getattr(S.agent.tool_ctx, "sandbox_root", None) and not cfg.sandbox_root:
                S.agent.tool_ctx.sandbox_root = str(S.root)
        return {"root": str(S.root)}

    # -- terminal ------------------------------------------------------------
    @app.post("/api/run")
    async def run_cmd(request: Request):
        check(request)
        body = await request.json()
        cmd = (body.get("command") or "").strip()
        if not cmd:
            raise HTTPException(400, "empty command")

        def work():
            try:
                r = subprocess.run(cmd, shell=True, cwd=str(S.root), capture_output=True,
                                   timeout=120, stdin=subprocess.DEVNULL)
                out = (r.stdout + r.stderr).decode("utf-8", errors="replace")
                return {"code": r.returncode, "output": out[-60000:]}
            except subprocess.TimeoutExpired:
                return {"code": -1, "output": "stopped after 120 seconds"}
            except Exception as e:
                return {"code": -1, "output": f"{type(e).__name__}: {e}"}
        return await asyncio.to_thread(work)

    # -- chat ----------------------------------------------------------------
    @app.post("/api/chat")
    async def chat(request: Request):
        check(request)
        body = await request.json()
        text = (body.get("text") or "").strip()
        if not text:
            raise HTTPException(400, "empty message")
        if S.agent is None:
            raise HTTPException(409, S.detail or "no model is loaded")
        if S.busy:
            raise HTTPException(409, "still answering the last message")
        q = S.start_chat(text)

        async def stream():
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                yield "data: " + json.dumps(ev) + "\n\n"
                if ev.get("type") == "done":
                    break
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store"})

    @app.post("/api/approve")
    async def approve(request: Request):
        check(request)
        body = await request.json()
        fut = S.pending.get(body.get("id", ""))
        ans = body.get("answer", "no")
        if fut is None or fut.done() or ans not in ("yes", "no", "always"):
            raise HTTPException(400, "nothing is waiting for that answer")
        fut.set_result(ans)
        return {"ok": True}

    @app.post("/api/stop")
    async def stop(request: Request):
        check(request)
        if S.task and not S.task.done():
            S.task.cancel()
        return {"ok": True}

    @app.post("/api/settings")
    async def settings(request: Request):
        check(request)
        body = await request.json()
        mode = body.get("approval")
        if mode not in ("ask", "auto", "readonly", "deny"):
            raise HTTPException(400, "approval is ask, auto, readonly or deny")
        cfg.approval = mode
        if S.agent is not None:
            S.agent.cfg.approval = mode
            S.agent.approver = S._approver if mode == "ask" else None
        return {"approval": mode}

    # -- model hub -----------------------------------------------------------
    @app.get("/api/hub")
    async def hub_home(request: Request):
        check(request)
        from . import cli

        def work():
            inst = []
            for name, q, path, gb in hub.installed():
                spec = next((m for m in M.REGISTRY.values()
                             if m.repo.split("/")[-1] == name
                             or name in [r.split("/")[-1] for r in m.alt_repos]), None)
                inst.append({"model": spec.alias if spec else name, "quant": q,
                             "gb": round(gb, 1), "tier": hub.tier(gb),
                             "runs": _file_runs(spec, q, path) if spec else False,
                             "known": spec is not None})
            try:
                best = M.plan(hw).model.alias
            except Exception:
                best = ""
            ram_gb = hw.ram_mb / 1024
            have = {(d["model"], d["quant"]) for d in inst}
            models = []
            for m in M.REGISTRY.values():
                if m.kind not in ("chat", "coder") or ("/" in m.alias):
                    continue
                runs = m.arch in M.RUNNABLE_ARCH and m.family not in M.UNRUNNABLE_FAMILY
                quant, gb = _pick_for_pc(m) if runs else ("", 0.0)
                # "for this computer": the file fits in RAM, or it is a
                # mixture of experts small enough to run from the SSD
                in_ram = bool(quant) and gb + 0.7 <= ram_gb - 2.0
                here = in_ram or (bool(quant) and m.is_moe and gb <= ram_gb * 1.5)
                models.append({"alias": m.alias, "params": m.params_b,
                               "moe": bool(m.is_moe), "runs": runs,
                               "note": (m.notes or "")[:90], "best": m.alias == best,
                               "quant": quant, "gb": round(gb, 1),
                               "tier": hub.tier(gb) if quant else "",
                               "here": here, "ssd": here and not in_ram,
                               "installed": (m.alias, quant) in have})
            models.sort(key=lambda d: (not d["runs"], not d["here"], not d["best"],
                                       -d["params"] if d["here"] else d["params"]))
            return {"installed": inst, "models": models,
                    "jobs": [_job_view(j) for j in S.jobs.values()]}
        return await asyncio.to_thread(work)

    _picks: dict[str, tuple[str, float]] = {}
    _runs: dict[tuple, bool] = {}
    _runs_file = revo_home() / "state" / "app_file_checks.json"

    def _file_runs(spec, quant: str, path) -> bool:
        """Whether the engine can run a downloaded file. Checking means
        reading the file's header, which is slow for a big one, and the hub
        page refreshes every few seconds -- so each file is checked once."""
        from . import cli
        try:
            key = (str(path), Path(path).stat().st_mtime_ns)
        except OSError:
            return False
        if not _runs:
            try:                                   # remembered between launches
                for k, v in json.loads(_runs_file.read_text("utf-8")).items():
                    f, _, ns = k.rpartition("|")
                    _runs[(f, int(ns))] = bool(v)
            except (OSError, ValueError):
                pass
        if key not in _runs:
            _runs[key] = cli.engine_for(spec, quant, path) == "revo"
            try:
                _runs_file.parent.mkdir(parents=True, exist_ok=True)
                _runs_file.write_text(json.dumps(
                    {f"{f}|{ns}": v for (f, ns), v in _runs.items()}), "utf-8")
            except OSError:
                pass
        return _runs[key]

    def _pick_for_pc(m) -> tuple[str, float]:
        """The size the planner would download for this computer, and roughly
        how big it is. Worked out once per model: it needs no network."""
        if m.alias not in _picks:
            try:
                from . import cli
                pl = M.plan(hw, model=m.alias)
                if cli.engine_for(m, pl.quant) != "revo":
                    raise ValueError("the planner's size is one the engine cannot run")
                _picks[m.alias] = (pl.quant, pl.weights_gb or
                                   m.params_b * M.bits_per_weight(pl.quant) / 8.0)
            except Exception:
                _picks[m.alias] = ("", 0.0)
        return _picks[m.alias]

    def _job_view(j: dict) -> dict:
        done = _folder_bytes(j["dest"]) if j["state"] == "downloading" else \
            (j["total"] if j["state"] == "done" else 0)
        return {k: j[k] for k in ("id", "model", "quant", "total", "state", "error")} \
            | {"done": min(done, j["total"])}

    @app.get("/api/hub/files")
    async def hub_files(request: Request, model: str):
        check(request)
        from . import cli
        from .hw import fit_now

        def work():
            spec = M.resolve(model.strip())
            now = detect()
            files = cli._hub_files(spec)
            rec = cli._recommended(files, now, spec)
            free_ram = fit_now(0.0, now)["free_gb"]
            rows = []
            for f in files:
                local = hub.find_local(f.repo, f.quant)
                need = f.size_gb + 0.7
                rows.append({
                    "quant": f.quant, "gb": round(f.size_gb, 1), "tier": hub.tier(f.size_gb),
                    "ram": ("yes" if need <= free_ram else
                            "tight" if need <= now.ram_mb / 1024 - 2.0 else "no"),
                    "runs": cli.engine_for(spec, f.quant, local) == "revo",
                    "installed": local is not None,
                    "recommended": rec is not None and f.quant == rec.quant,
                    "risky": f.quant in hub.RISKY,
                    "room": round(hub.disk_room_gb(f.size_gb, now.disk_free_gb))})
            return {"alias": spec.alias, "repo": spec.repo, "params": spec.params_b,
                    "note": spec.notes or "", "files": rows,
                    "disk_free_gb": round(now.disk_free_gb)}
        try:
            return await asyncio.to_thread(work)
        except Exception as e:
            raise HTTPException(400, str(e).strip("'\""))

    @app.post("/api/hub/download")
    async def hub_download(request: Request):
        check(request)
        body = await request.json()
        from . import cli

        def work():
            spec = M.resolve(body.get("model", ""))
            f = hub.best_fit(cli._hub_files(spec), 1e9, want=body.get("quant", ""))
            if f is None:
                raise ValueError("that size is not published for this model")
            if hub.find_local(f.repo, f.quant) is not None:
                raise ValueError("already downloaded")
            if hub.disk_room_gb(f.size_gb, detect().disk_free_gb) < 0:
                raise ValueError(
                    f"not enough disk space for {f.size_gb:.0f} GB"
                    + (f" (a file over {hub.BIG_FILE_GB:g} GB must leave "
                       f"{hub.BIG_FILE_RESERVE_GB:g} GB free)"
                       if f.size_gb > hub.BIG_FILE_GB else ""))
            if any(j["state"] == "downloading" and j["model"] == spec.alias
                   and j["quant"] == f.quant for j in S.jobs.values()):
                raise ValueError("already downloading")
            return _job_view(S.start_download(spec, f))
        try:
            return await asyncio.to_thread(work)
        except Exception as e:
            raise HTTPException(400, str(e).strip("'\""))

    @app.post("/api/hub/delete")
    async def hub_delete(request: Request):
        check(request)
        body = await request.json()
        model, quant = body.get("model", ""), (body.get("quant") or "").lower()
        if not quant:
            raise HTTPException(400, "say which size to delete")
        try:
            spec = M.resolve(model)
            names = {r.split("/")[-1] for r in (spec.repo,) + tuple(spec.alt_repos)}
        except Exception:
            names = {model}
        loaded = S.label()
        freed = 0.0
        for name, q, path, gb in hub.installed():
            if name in names and q == quant:
                if S.plan is not None and loaded and Path(path) == \
                        (hub.find_local_spec(S.plan.model, S.plan.quant) or Path()):
                    raise HTTPException(409, "that model is loaded; switch to "
                                             "another one first")
                shutil.rmtree(Path(path).parent, ignore_errors=True)
                freed += gb
        if not freed:
            raise HTTPException(404, "that file is not downloaded")
        return {"freed_gb": round(freed, 1)}

    @app.post("/api/model")
    async def use_model(request: Request):
        check(request)
        body = await request.json()
        if S.busy:
            raise HTTPException(409, "wait for the reply to finish")
        asyncio.create_task(S.load(body.get("model", ""), body.get("quant", "")))
        return {"ok": True}

    @app.exception_handler(HTTPException)
    async def _err(request: Request, exc: HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    return app


def _browser_app_command(url: str) -> Optional[list[str]]:
    """A Chromium browser's "app window" mode: no tabs, no address bar."""
    cands = []
    if sys.platform == "win32":
        for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"),
                     os.environ.get("LOCALAPPDATA")):
            if base:
                cands += [Path(base) / "Microsoft/Edge/Application/msedge.exe",
                          Path(base) / "Google/Chrome/Application/chrome.exe"]
    elif sys.platform == "darwin":
        cands += [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
                  Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
                  Path("/Applications/Chromium.app/Contents/MacOS/Chromium")]
    else:
        for n in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
            w = shutil.which(n)
            if w:
                cands.append(Path(w))
    for c in cands:
        if c.exists():
            return [str(c), f"--app={url}", "--new-window"]
    return None


def serve(cfg: Config, args) -> int:
    try:
        import uvicorn
    except ImportError:
        print("the app needs fastapi and uvicorn: pip install 'revo[serve]'")
        return 1
    token = secrets.token_urlsafe(24)
    port = int(getattr(args, "port", 0) or 0) or _free_port()
    app = create_app(cfg, args, token)
    url = f"http://127.0.0.1:{port}/?t={token}"

    def open_window():
        time.sleep(1.0)
        cmd = None if getattr(args, "browser", False) else _browser_app_command(url)
        try:
            if cmd:
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                import webbrowser
                webbrowser.open(url)
        except Exception:
            pass
    if not getattr(args, "no_open", False):
        threading.Thread(target=open_window, daemon=True).start()
    print(f"revo app is running. Keep this window open; Ctrl-C here to quit.\n  {url}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    return 0

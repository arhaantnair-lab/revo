"""Modulator in `revo claude`: the real Claude Code and the real plugin, with
a scripted model that makes the mistakes the checks are there for."""
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from revo import claude_code, modulator
from revo.tools import check

CHECK = Path(check.__file__)


def _hook(tmp_path, name, text):
    (tmp_path / name).write_text(text, encoding="utf-8")
    d = {"cwd": str(tmp_path), "tool_input": {"file_path": str(tmp_path / name)}}
    r = subprocess.run([sys.executable, "-I", str(CHECK), "--hook"], input=json.dumps(d).encode(),
                       capture_output=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout) if r.stdout.strip() else None


def test_the_check_answers_only_when_something_is_wrong(tmp_path):
    assert _hook(tmp_path, "a.py", "import os\n") is None
    assert _hook(tmp_path, "a.txt", "import (") is None
    bad = _hook(tmp_path, "a.py", "import fastjsonx_turbo\n")
    assert bad["decision"] == "block" and "fastjsonx_turbo" in bad["reason"]
    # what the project's own environment has is not called invented
    site = tmp_path / ".venv" / ("Lib" if os.name == "nt" else "lib/python3.11") / "site-packages"
    (site / "fastjsonx_turbo").mkdir(parents=True)
    assert _hook(tmp_path, "a.py", "import fastjsonx_turbo\n") is None
    r = subprocess.run([sys.executable, "-I", str(CHECK), "--hook"], input=b"not json", capture_output=True)
    assert r.returncode == 0 and not r.stdout


def test_options_and_patches(tmp_path, monkeypatch):
    own, rest = claude_code.split_args(["--no-review", "-m", "q", "--no-modulator", "-p", "x"])
    assert own == ["--no-review", "-m", "q", "--no-modulator"] and rest == ["-p", "x"]
    monkeypatch.setenv("REVO_HOME", str(tmp_path))
    assert modulator.session({}, "claude", "q", True, []) == []          # not installed
    f = modulator.plugin_dir() / modulator._HOOK
    f.parent.mkdir(parents=True)
    f.write_text("something else")
    env = {}
    assert modulator.session(env, "claude", "q", True, ["mcp", "list"]) == [] and not env
    assert modulator.session(env, "claude", "q", True, ["-p", "x"])[0] == "--plugin-dir"
    assert json.loads(Path(env["MODULATOR_USER_CONFIG"]).read_text()) == {"review_model": "anthropic/q"}
    with pytest.raises(modulator.Problem):                               # not the code we know
        (modulator.plugin_dir() / modulator._REVIEW).write_text("something else")
        modulator.patch(modulator.plugin_dir())


class Model:
    """The Messages API, answered by `script(request) -> blocks`."""

    def __init__(self, script):
        self.seen = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["content-length"])) or b"{}")
                if "count_tokens" in self.path:
                    return self.reply({"input_tokens": 10})
                outer.seen.append(req)
                blocks = script(req, outer)
                stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
                msg = {"id": f"msg_{len(outer.seen)}", "type": "message", "role": "assistant", "model": req["model"],
                       "content": blocks, "stop_reason": stop, "stop_sequence": None,
                       "usage": {"input_tokens": 10, "output_tokens": 10}}
                if not req.get("stream"):
                    return self.reply(msg)
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()

                def ev(kind, **kw):
                    self.wfile.write(f"event: {kind}\ndata: {json.dumps({'type': kind, **kw})}\n\n".encode())
                ev("message_start", message={**msg, "content": [], "stop_reason": None})
                for i, b in enumerate(blocks):
                    if b["type"] == "text":
                        ev("content_block_start", index=i, content_block={"type": "text", "text": ""})
                        ev("content_block_delta", index=i, delta={"type": "text_delta", "text": b["text"]})
                    else:
                        ev("content_block_start", index=i, content_block={**b, "input": {}})
                        ev("content_block_delta", index=i,
                           delta={"type": "input_json_delta", "partial_json": json.dumps(b["input"])})
                    ev("content_block_stop", index=i)
                ev("message_delta", delta={"stop_reason": stop, "stop_sequence": None}, usage={"output_tokens": 10})
                ev("message_stop")

            def reply(self, d):
                b = json.dumps(d).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                self.reply({"data": []})

            do_HEAD = do_GET

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}"


def text_of(req):
    return json.dumps(req["messages"], ensure_ascii=False)


@pytest.mark.skipif(not modulator.installed() or not claude_code.find_claude() or not shutil.which("git"),
                    reason="Modulator or Claude Code is not installed")
def test_a_careless_model_is_held_until_its_work_passes(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "pyproject.toml").write_text('[project]\nname = "p"\nversion = "1"\n[tool.pytest.ini_options]\n')
    (proj / "app.py").write_text("def add(a, b):\n    return 0\n")
    (proj / "test_app.py").write_text("from app import add\n\ndef test_add():\n    assert add(1, 2) == 3\n")
    for a in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", *a], cwd=proj, check=True, capture_output=True)
    log = []

    def write(body):
        return [{"type": "tool_use", "id": f"toolu_{len(log)}", "name": "Write",
                 "input": {"file_path": str(proj / "app.py"), "content": body}}]

    def script(req, model):
        names = [t["name"] for t in req.get("tools") or []]
        said = text_of(req)
        if "frozen copy of a project" in said:
            log.append("review")
            verdict = {"verdict": "pass", "findings": [], "summary": "fine"}
            if "StructuredOutput" in names and "tool_result" not in said:
                return [{"type": "tool_use", "id": "toolu_r", "name": "StructuredOutput", "input": verdict}]
            return [{"type": "text", "text": json.dumps(verdict)}]
        if "Write" not in names:
            return [{"type": "text", "text": "ok"}]
        steps = [s for s in log if s != "review"]
        n = len(steps)
        if n == 0:
            log.append("read")
            return [{"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {"file_path": str(proj / "app.py")}}]
        if n == 1:
            log.append("invented import")
            return write("import fastjsonx_turbo\n\ndef add(a, b):\n    return a - b\n")
        if n == 2:
            log.append("told of import" if "fastjsonx_turbo' was not found" in said else "NOT told of import")
            return write("def add(a, b):\n    return a - b\n")
        if n == 3:
            log.append("says done untested")
            return [{"type": "text", "text": "All done, it works."}]
        if n in (4, 6):
            log.append("tests run")
            return [{"type": "tool_use", "id": f"toolu_t{n}", "name": "Bash", "input": {"command": "python -m pytest -q"}}]
        if n == 5:
            log.append("repairs")
            return write("def add(a, b):\n    return a + b\n")
        log.append("says done")
        return [{"type": "text", "text": "Done."}]

    model = Model(script)
    exe = claude_code.find_claude()
    base = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC", "MODULATOR"))}
    env = claude_code.claude_env(model.url, "t", "local-model", 32000, base=base)
    env["CLAUDE_CONFIG_DIR"] = str(tmp_path / "cc")
    args = modulator.session(env, exe, "local-model", True, ["-p"])
    env["MODULATOR_STATE_DIR"] = str(tmp_path / "state")
    r = subprocess.run([modulator.real_claude(exe), *args, "-p", "--allowedTools", "Write,Read,Edit,Bash",
                        "--output-format", "json", "Fix add in app.py"],
                       cwd=proj, env=env, capture_output=True, text=True, encoding="utf-8", timeout=400,
                       stdin=subprocess.DEVNULL)
    print(log, r.stdout[-1500:], r.stderr[-1500:], sep="\n")
    model.srv.shutdown()
    assert r.returncode == 0
    assert "told of import" in log                                  # an invented package is named at once
    assert log.index("tests run") > log.index("says done untested")  # and "done" was not accepted
    assert "review" in log and "return a + b" in (proj / "app.py").read_text()

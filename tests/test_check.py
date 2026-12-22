"""What the machine tells the model about a file it just wrote."""
import shutil

import pytest

from revo.tools.check import check_code, note


def test_python_syntax_and_invented_imports(tmp_path):
    (tmp_path / "helpers.py").write_text("x = 1\n")
    (tmp_path / "pkg").mkdir()
    good = "import os, json\nimport helpers\nfrom pkg import thing\nfrom . import sibling\nprint(os.sep)\n"
    assert check_code(tmp_path / "a.py", good, tmp_path) == (True, [])
    ok, problems = check_code(tmp_path / "a.py", "import fastjsonx_turbo\nimport os\n", tmp_path)
    assert ok and len(problems) == 1 and "fastjsonx_turbo" in problems[0] and "line 1" in problems[0]
    ok, problems = check_code(tmp_path / "a.py", "def f(:\n    pass\n", tmp_path)
    assert ok and "syntax error at line 1" in problems[0]


def test_json_toml_and_unknown_kinds(tmp_path):
    assert check_code(tmp_path / "a.json", '{"a": 1}') == (True, [])
    assert "line 1" in check_code(tmp_path / "a.json", '{"a": 1,}')[1][0]
    assert check_code(tmp_path / "a.toml", 'a = 1\n') == (True, [])
    assert check_code(tmp_path / "a.toml", 'a = = 1\n')[1]
    assert check_code(tmp_path / "notes.txt", "anything (") == (False, [])
    assert note(tmp_path / "notes.txt", "anything (") == ("", [])


def test_the_write_tools_report_it(tmp_path, monkeypatch):
    from revo.tools import fs

    class Ctx:
        cwd = tmp_path
    monkeypatch.setattr(fs, "resolve", lambda ctx, path, must_exist=False: tmp_path / path)
    monkeypatch.setattr(fs, "rel", lambda ctx, p: p.name)
    r = fs.write_file(Ctx(), "m.py", "import not_a_real_module_xyz\n")
    assert "CHECK FAILED" in r.content and r.meta["check"] and "problem" in r.display
    r = fs.write_file(Ctx(), "m.py", "import os\n")
    assert "checked: no syntax errors" in r.content and "check" not in r.meta
    monkeypatch.setenv("REVO_CHECK", "0")
    assert "CHECK" not in fs.write_file(Ctx(), "m.py", "import not_a_real_module_xyz\n").content


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_javascript_with_node(tmp_path):
    p = tmp_path / "a.js"
    p.write_text("const a = 1;\n")
    assert check_code(p, p.read_text()) == (True, [])
    p.write_text("const a = ;\n")
    ok, problems = check_code(p, p.read_text())
    assert ok and problems and "SyntaxError" in problems[0]

"""The reply a model gave stays in the cache as it gave it.

After a tool call the conversation is written out again from its parts, and
that seldom matches what the model wrote to the token ("false" comes back as
"False", a blank line moves). The cache then parted from the prompt inside
the reply, and for a model with running state the whole reply (a file it had
just written, say) was read again."""
import json
from types import SimpleNamespace as NS

from revo.engine.core import (CoreEngine, StreamSplitter, _call_so_far, _same_turn,
                              splice_own_turn)

STOP = {99}


def test_what_follows_the_reply_is_put_after_the_reply_as_generated():
    prompt = [1, 2, 3, 4]
    cached = prompt + [10, 11, 12]                    # the model's words
    again = prompt + [10, 77, 12, 13, 99, 5, 6]       # written out again: differs
    assert splice_own_turn(cached, again, 4, STOP) == cached + [99, 5, 6]
    # not a continuation of that prompt, or no reply in it, or nothing cached
    assert splice_own_turn(cached, [1, 2, 8, 4, 10, 99, 5], 4, STOP) is None
    assert splice_own_turn(cached, prompt + [5, 6], 4, STOP) is None
    assert splice_own_turn(prompt, again, 4, STOP) is None
    assert splice_own_turn(prompt + [10, 99, 11], again, 4, STOP) is None


def test_only_the_engines_own_reply_is_kept():
    calls = [{"id": "call_1", "name": "edit_file",
              "arguments": json.dumps({"path": "a.py", "replace_all": False})}]
    back = {"role": "assistant", "content": " Let me\nfix it. ",
            "tool_calls": [{"id": "x", "type": "function", "function": {
                "name": "edit_file", "arguments": {"replace_all": False, "path": "a.py"}}}]}
    assert _same_turn(back, "Let me fix it.", calls)
    assert not _same_turn(back, "Let me fix this.", calls)
    assert not _same_turn(dict(back, tool_calls=[]), "Let me fix it.", calls)
    assert not _same_turn(dict(back, role="user"), "Let me fix it.", calls)
    other = json.loads(json.dumps(back))
    other["tool_calls"][0]["function"]["arguments"]["path"] = "b.py"
    assert not _same_turn(other, "Let me fix it.", calls)


def test_true_false_and_null_go_back_as_the_model_wrote_them():
    raw = ("{% for c in messages[0].tool_calls %}{% for k, v in c.function.arguments|items %}"
           "{{ k }}={{ v | tojson if v is mapping or (v is sequence and v is not string) "
           "else v | string }};{% endfor %}{{ c.function.arguments | tojson }}{% endfor %}")
    e = NS(model=NS(file=NS(meta={"tokenizer.chat_template": raw})))
    msgs = CoreEngine._for_template([{"role": "assistant", "content": "", "tool_calls": [
        {"id": "1", "name": "f", "arguments": json.dumps(
            {"a": False, "b": True, "c": None, "d": 3, "e": [True], "f": "x"})}]}])
    got = CoreEngine._build_template(e).render(messages=msgs)
    text, _, js = got.rpartition(";")
    assert text == 'a=false;b=true;c=null;d=3;e=[true];f=x'
    assert json.loads(js) == {"a": False, "b": True, "c": None, "d": 3, "e": [True], "f": "x"}


def test_a_call_being_written_can_be_described():
    s = StreamSplitter(tools=None)
    s.feed("ok <tool_call>\n<function=write_file>\n<parameter=path>\nsrc/a.py\n</parameter>\n"
           "<parameter=content>\nimport os\n")
    assert _call_so_far(s.tool_buf, 40) == {"name": "write_file", "about": "src/a.py",
                                            "tokens": 40, "lines": 7}
    assert _call_so_far('{"name": "run", "arguments": {"command": "ls"', 9)["about"] == "ls"
    assert _call_so_far("<fun", 1)["name"] == ""

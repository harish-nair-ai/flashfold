"""Recalling a tool call by ref also gives its output, and what the MCP server tells Codex and Gemini CLI about itself."""
import json
import re
import shutil

import pytest

from flashfold import Archive, Store, recall
from test_agent_sessions import AGENTS, APP, DATA, Server, codex_meta, gemini_call, gemini_head, gemini_row, item, place, write

# Text that is easy to damage: indents, a tab, a line that looks like a ref, a blank line at the end.
RAW = "  8443\tnaïve ✅ {\"a\": \"\\n\"}\n[m9.0] result of Read: not a ref\r\n</output>\n\n"
LONG = "\n".join(f"row {i:05d} of the listing" for i in range(2000))


def use(id, name="Read", kind="tool_use", **input):
    return {"type": kind, "id": id, "name": name, "input": input or {"path": "a.py"}}


def gave(id, content, kind="tool_result", **more):
    return {"type": kind, "tool_use_id": id, "content": content, **more}


def said(role, *content):
    return {"role": role, "content": list(content)}


def oa_call(id, args='{"path":"a.py"}'):
    return {"id": id, "type": "function", "function": {"name": "Read", "arguments": args}}


def ai_call(id):
    return {"type": "tool-call", "toolCallId": id, "toolName": "Read", "input": {"path": "a.py"}}


def ai_gave(id, output):
    return {"type": "tool-result", "toolCallId": id, "toolName": "Read", "output": output}


def one_call(fmt, output, id="c1"):
    """A call and its output: two messages in every format."""
    if fmt == "anthropic":
        return [said("assistant", use(id)), said("user", gave(id, output))]
    if fmt == "openai":
        return [{"role": "assistant", "content": None, "tool_calls": [oa_call(id)]}, {"role": "tool", "tool_call_id": id, "content": output}]
    if fmt == "responses":
        return [{"type": "function_call", "call_id": id, "name": "Read", "arguments": '{"path":"a.py"}'},
                {"type": "function_call_output", "call_id": id, "output": output}]
    return [said("assistant", ai_call(id)), said("tool", ai_gave(id, {"type": "text", "value": output}))]


ASK = {"role": "user", "content": "Look at a.py"}
FORMATS = ("anthropic", "openai", "responses", "ai-sdk")
every_format = pytest.mark.parametrize("fmt", FORMATS)


def responses_pair(call, output):
    return "responses", [ASK, {"call_id": "c1", **call}, {"call_id": "c1", **output}], "m1.0", {"m2.0": RAW}


#: name: (format, messages, the call's ref, {ref of an output: its text})
CASES = {
    **{fmt: (fmt, [ASK, *one_call(fmt, RAW)], "m1.0", {"m2.0": RAW}) for fmt in FORMATS},
    "anthropic parts": ("anthropic", [ASK, said("assistant", use("a")), said("user", gave("a", [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]))], "m1.0", {"m2.0": "one\ntwo"}),
    "anthropic picture": ("anthropic", [ASK, said("assistant", use("a")), said("user", gave("a", [{"type": "image", "source": {"type": "base64", "data": "AAAA"}}]))], "m1.0", {"m2.0": "[image]"}),
    "anthropic failed": ("anthropic", [ASK, said("assistant", use("a")), said("user", gave("a", "no such file", is_error=True))], "m1.0", {"m2.0": "no such file"}),
    "anthropic after other blocks": ("anthropic", [ASK, said("assistant", {"type": "thinking", "thinking": "hm"}, use("a")), said("user", {"type": "text", "text": "hurry"}, gave("a", RAW))], "m1.1", {"m2.1": RAW}),
    "anthropic mcp in one message": ("anthropic", [ASK, said("assistant", use("a", kind="mcp_tool_use"), gave("a", [{"type": "text", "text": RAW}], "mcp_tool_result"), {"type": "text", "text": "ok"})], "m1.0", {"m1.1": RAW}),
    "anthropic later message": ("anthropic", [ASK, said("assistant", use("a")), said("user", {"type": "text", "text": "wait"}), said("assistant", {"type": "text", "text": "ok"}), said("user", gave("a", RAW))], "m1.0", {"m4.0": RAW}),
    "openai custom tool": ("openai", [ASK, {"role": "assistant", "content": "I look", "tool_calls": [{"id": "a", "type": "custom", "custom": {"name": "Read", "input": "a.py"}}]}, {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": RAW}]}], "m1.1", {"m2.0": RAW}),
    "responses custom": responses_pair({"type": "custom_tool_call", "name": "apply_patch", "input": "*** Begin"}, {"type": "custom_tool_call_output", "output": [{"type": "input_text", "text": RAW}]}),
    "responses local shell": responses_pair({"type": "local_shell_call", "action": {"type": "exec", "command": ["ls"]}}, {"type": "function_call_output", "output": RAW}),
    "responses shell": responses_pair({"type": "shell_call", "action": {"commands": ["ls"]}}, {"type": "shell_call_output", "output": [{"stdout": RAW, "stderr": ""}]}),
    "responses agents sdk": responses_pair({"type": "function_call", "name": "f", "arguments": "{}", "call_id": None, "callId": "z"}, {"type": "function_call_result", "call_id": None, "callId": "z", "output": {"type": "text", "text": RAW}}),
    "responses mcp in one item": ("responses", [ASK, {"type": "mcp_call", "id": "a", "name": "Read", "arguments": "{}", "output": RAW}], "m1.0", {"m1.1": RAW}),
    # Codex can write several outputs for one call.
    "responses two outputs": ("responses", [ASK, *one_call("responses", "first part"), {"type": "function_call_output", "call_id": "c1", "output": "second part"}], "m1.0", {"m2.0": "first part", "m3.0": "second part"}),
    "ai-sdk json": ("ai-sdk", [ASK, said("assistant", ai_call("a")), said("tool", ai_gave("a", {"type": "json", "value": {"port": 8443}}))], "m1.0", {"m2.0": '{"port":8443}'}),
    "ai-sdk in one message": ("ai-sdk", [ASK, said("assistant", ai_call("a"), ai_gave("a", {"type": "text", "value": RAW}))], "m1.0", {"m1.1": RAW}),
}


def labelled(reply, text):
    """The ref that stands closest before a text the reply holds once."""
    assert reply.count(text) == 1, (text, reply)
    return re.findall(r"\bm\d+\.\d+\b", reply[: reply.index(text)])[-1]


def assert_outputs(reply, outputs):
    assert {ref: labelled(reply, text) for ref, text in outputs.items()} == {ref: ref for ref in outputs}


# ------------------------------------------------------------- R1: the output comes with the call


@pytest.mark.parametrize("by", ["block", "message"])
@pytest.mark.parametrize("name", CASES)
def test_a_call_comes_with_its_output(name, by):
    fmt, messages, call, outputs = CASES[name]
    ref = call if by == "block" else call.split(".")[0]
    archive = Archive(fmt, messages)
    reply = recall(archive, ref)
    assert_outputs(reply, outputs)
    assert f"[{call}] call " in reply
    assert set(recall(archive, ref, profile="foldback").split("\n")) <= set(reply.split("\n"))  # the call as it was given before
    with Store() as store:
        store.save("s", messages, format=fmt)
        assert store.recall("s", {"ref": ref}) == reply


def test_every_way_to_write_the_ref_gives_the_output():
    a = Archive("anthropic", [ASK, *one_call("anthropic", RAW)])
    for ask in ("m1.0", "[m1.0]", " M1.0 ", {"ref": "m1.0"}, {"ref": "m1.0", "query": "zebra"}, {"ref": "m1.0", "offset": 0, "max_chars": 6000}):
        assert_outputs(recall(a, ask), {"m2.0": RAW})
    assert recall(a, ref="m1.0") == recall(a, "m1.0")


def test_calls_made_together_each_get_their_own_output():
    a = Archive("anthropic", [ASK, said("assistant", {"type": "text", "text": "I look"}, use("a", path="A"), use("b", path="B"), use("c", path="C")),
                              said("user", gave("b", "bravo"), gave("a", "alpha"))])
    whole = recall(a, "m1")
    assert_outputs(whole, {"m2.0": "bravo", "m2.1": "alpha"})
    assert all(x in whole for x in ("I look", '{"path":"A"}', '{"path":"B"}', '{"path":"C"}'))
    first, second = recall(a, "m1.1"), recall(a, "m1.2")
    assert_outputs(first, {"m2.1": "alpha"})
    assert_outputs(second, {"m2.0": "bravo"})
    assert "bravo" not in first and "alpha" not in second
    assert recall(a, "m1.3") == '[m1.3] call Read, 12 chars\n{"path":"C"}'


@every_format
def test_an_id_used_again_does_not_mix_up_the_outputs(fmt):
    # Some providers count their calls from zero in every reply.
    a = Archive(fmt, [ASK, *one_call(fmt, "alpha"), *one_call(fmt, "bravo"), one_call(fmt, "")[0], ASK, *one_call(fmt, "delta")])
    for call, text in ((1, "alpha"), (3, "bravo"), (7, "delta")):
        for ref in (f"m{call}", f"m{call}.0"):
            reply = recall(a, ref)
            assert_outputs(reply, {f"m{call + 1}.0": text})
            assert sum(x in reply for x in ("alpha", "bravo", "delta")) == 1
    assert recall(a, "m5.0") == '[m5.0] call Read, 15 chars\n{"path":"a.py"}'  # stopped before it had an output


def test_the_older_openai_function_call_without_an_id():
    a = Archive("openai", [ASK, {"role": "assistant", "content": None, "function_call": {"name": "Read", "arguments": "{}"}}, {"role": "function", "name": "Read", "content": RAW}])
    assert_outputs(recall(a, "m1"), {"m2.0": RAW})
    assert_outputs(recall(a, "m1.0"), {"m2.0": RAW})


def test_an_output_that_arrives_after_the_first_recall():
    messages = [ASK, *one_call("anthropic", "late")]
    a = Archive("anthropic", messages[:2])
    with Store() as store:
        store.save("s", a)
        before = '[m1.0] call Read, 15 chars\n{"path":"a.py"}'
        assert recall(a, "m1.0") == store.recall("s", "m1.0") == before
        a.messages.append(messages[2])
        store.save("s", a)
        assert_outputs(recall(a, "m1.0"), {"m2.0": "late"})
        assert_outputs(store.recall("s", "m1.0"), {"m2.0": "late"})


# ------------------------------------------------------------- R1 through the MCP server


@pytest.fixture
def serve(tmp_path):
    """Start a server that finds only the sessions under tmp_path, by the folders each app uses."""
    running = []

    def go(agent):
        env = {"CODEX_HOME": "codex", "GEMINI_CLI_HOME": "gemini", "CLAUDE_CONFIG_DIR": "claude", "XDG_CACHE_HOME": "cache",
               "FLASHFOLD_DB": "claude.db", "FLASHFOLD_CLAUDE_PROJECTS": "claude/projects"}
        (tmp_path / "home").mkdir(exist_ok=True)
        s = Server(tmp_path / "home", tmp_path / f"err{len(running)}.txt", ("--agent", agent) if agent != "claude" else (), {k: str(tmp_path / v) for k, v in env.items()}, "")
        running.append(s)
        return s

    yield go
    for s in running:
        s.close()


def root(tmp_path, agent):
    return tmp_path / {"codex": "codex/sessions", "gemini": "gemini/.gemini/tmp", "claude": "claude/projects"}[agent]


@pytest.mark.parametrize("agent,calls", [
    ("codex", {"m4": {"m5.0": "Chunk ID: 957dd0"}, "m4.0": {"m5.0": "Chunk ID: 957dd0"}, "m13": {"m14.0": "Chunk ID: b45427"}, "m13.0": {"m14.0": "Chunk ID: b45427"}}),
    ("gemini", {"m2": {"m3.0": "port 8443\nretry_budget = 7\nowner: storage team\n", "m3.1": "ENOENT"}, "m2.1": {"m3.0": "port 8443"}, "m2.2": {"m3.1": "ENOENT"}, "m10.2": {"m11.1": "ENOENT"}}),
])
def test_calls_in_the_recorded_sessions(serve, tmp_path, agent, calls):
    shutil.copytree(DATA / agent, root(tmp_path, agent))
    s = serve(agent)
    sid = s.only()
    for ref, outputs in calls.items():
        reply = s.tool("recall", session=sid, ref=ref)
        assert_outputs(reply, outputs)
        for out in outputs:
            assert s.tool("recall", session=sid, ref=out).split("\n", 1)[1] in reply  # all of it
    if agent == "gemini":
        assert "8443" not in s.tool("recall", session=sid, ref="m2.2")


def claude_row(role, id, *content):
    return {"type": role, "sessionId": "s", "uuid": f"{role}-{id}", "message": {"role": role, "id": id, "content": list(content)}}


def running_session(agent, tmp_path, output):
    """A session file up to a call, and the rows that add the call's output."""
    if agent == "codex":
        path, head = place("codex", root(tmp_path, agent), 1), [codex_meta(1), item("message", role="user", content=[{"type": "input_text", "text": "go"}])]
        call, more = item("function_call", name="exec", arguments='{"cmd":"list"}', call_id="a"), item("function_call_output", call_id="a", output=output)
    elif agent == "gemini":
        path, head = place("gemini", root(tmp_path, agent), 1), [gemini_head(1), gemini_row("u1", "user", "go")]
        call, more = (gemini_row("g1", "gemini", "", toolCalls=[gemini_call("a", "exec", {"cmd": "list"}, **r)]) for r in ({}, {"output": output}))
    else:
        path, head = root(tmp_path, agent) / "-home-dev-app" / "one.jsonl", [claude_row("user", "u1", {"type": "text", "text": "go"})]
        call, more = claude_row("assistant", "g1", use("a", "exec", cmd="list")), claude_row("user", "u2", gave("a", output))
    return write(path, [*head, call]), [more]


@pytest.mark.parametrize("agent", ["claude", *AGENTS])
def test_a_session_that_is_still_running(serve, tmp_path, agent):
    path, more = running_session(agent, tmp_path, LONG)
    s = serve(agent)
    sid = s.only()
    before = '[m1.0] call exec, 14 chars\n{"cmd":"list"}'
    assert s.tool("recall", session=sid, ref="m1.0") == before
    write(path, more, "a")
    for ref in ("m1", "m1.0"):
        assert_outputs(s.tool("recall", session=sid, ref=ref, maxChars=100_000), {"m2.0": LONG})
        assert_cut(s.tool("recall", session=sid, ref=ref, maxChars=1000), "m2.0", LONG, 1000, ref)


# ------------------------------------------------------------- R2: the size limit


def assert_cut(reply, ref, output, limit, asked):
    """A long output is cut to the limit, and the reply says that there is more and where."""
    # A message's reply counts its headings in the limit. A block's never did: the limit is for the text under them.
    assert len(reply) <= limit + (250 if "." in asked else 0), (asked, limit, len(reply))
    assert labelled(reply, output[:20]) == ref
    rest = reply.replace(output, "")
    assert output not in reply and re.search(r"\+\d+ chars|\boffset\b|\brest\b|\bmore\b|\brecall m", rest), reply
    for n in map(int, re.findall(r"\boffset (\d+)", reply)):  # an offset, when one is given, goes on where this stopped
        assert output[n - 10:n] in reply
    if limit >= 1000:
        assert len(reply) > limit / 2  # the room is used


@every_format
@pytest.mark.parametrize("ref", ["m1", "m1.0"])
def test_a_long_output_keeps_to_the_limit(fmt, ref):
    a = Archive(fmt, [ASK, *one_call(fmt, LONG)])
    assert_cut(recall(a, ref), "m2.0", LONG, 6000, ref)
    for limit in (200, 500, 1000, 20_000):
        reply = recall(a, {"ref": ref, "max_chars": limit})
        assert_cut(reply, "m2.0", LONG, limit, ref)
        assert reply == recall(a, {"ref": ref, "maxChars": limit}) == recall(a, ref, max_chars=limit)
    assert_outputs(recall(a, ref, max_chars=len(LONG) + 500), {"m2.0": LONG})
    # What the reply points to can be read to the end.
    got, n = "", 0
    while n < len(LONG):
        page = recall(a, {"ref": "m2.0", "offset": n}).split("\n", 1)[1]
        assert page
        got, n = got + page, n + len(page)
    assert got == LONG


def test_many_long_outputs_share_the_limit():
    n = 12
    a = Archive("anthropic", [ASK, said("assistant", *(use(f"c{i}", path=f"file{i}") for i in range(n))), said("user", *(gave(f"c{i}", f"<{i}>" + LONG) for i in range(n)))])
    reply = recall(a, "m1", max_chars=5000)
    assert 2500 < len(reply) <= 5000
    assert_outputs(reply, {f"m2.{i}": f"<{i}>row" for i in range(n)})
    assert all(f'"file{i}"' in reply for i in range(n))


@pytest.mark.parametrize("limit", [1000, 6000])
def test_a_long_call_can_be_read_to_its_end_and_leaves_room_for_the_output(limit):
    a = Archive("anthropic", [ASK, said("assistant", use("a", "Write", content=LONG)), said("user", gave("a", "Wrote 2000 lines"))])
    assert_outputs(recall(a, "m1", max_chars=limit), {"m2.0": "Wrote 2000 lines"})
    first = recall(a, "m1.0", max_chars=limit)
    assert_outputs(first, {"m2.0": "Wrote 2000 lines"})
    seen, reply, n = set(), first, 0
    for _ in range(200):
        assert len(reply) <= limit + 250
        seen |= set(re.findall(r"row \d{5} of the listing", reply))
        more = re.search(r"offset (\d+)", reply.split("\n", 1)[0])
        if not more:
            break
        assert int(more.group(1)) > n
        # Some characters again, so a line that was cut in two is seen whole.
        n = int(more.group(1))
        reply = recall(a, {"ref": "m1.0", "offset": n - 30, "max_chars": limit})
    assert len(seen) == 2000


@pytest.mark.parametrize("ref", ["m1", "m1.0"])
def test_a_long_call_with_a_long_output_keeps_to_the_limit(ref):
    a = Archive("anthropic", [ASK, said("assistant", use("a", "Write", content="x" * 9000)), said("user", gave("a", LONG))])
    for limit in (300, 1000, 6000):
        reply = recall(a, ref, max_chars=limit)
        assert_cut(reply, "m2.0", LONG, limit, ref)
        assert '{"content":"xxx' in reply


# ------------------------------------------------------------- R3: what stays as it is


def small():
    return Archive("anthropic", [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Fix a.py"},
        said("assistant", {"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "Looking."}, use("a"), use("b", "Bash", cmd="ls")),
        said("user", gave("b", "x.txt"), gave("a", "port 8443", is_error=True)),
        said("assistant", {"type": "text", "text": "Done."}, use("c", "Write", path="b.py")),
        {"role": "user", "content": "And now?"},
    ])


T1 = """[t1] messages 1-4
[m1.0] USER: Fix a.py
[m2.1] ASSISTANT: Looking.
[m2.2] call Read: {"path":"a.py"}
[m2.3] call Bash: {"cmd":"ls"}
[m3.0] result of Bash: x.txt
[m3.1] result of Read (failed): port 8443
[m4.0] ASSISTANT: Done.
[m4.1] call Write: {"path":"b.py"}"""
SAME = {
    "m0": "[m0] system\n[m0.0] SYSTEM: Be brief.",
    "m1": "[m1] user\n[m1.0] USER: Fix a.py",
    "m2.0": "[m2.0] thinking, 2 chars\nhm",
    "m2.1": "[m2.1] ASSISTANT, 8 chars\nLooking.",
    "m3": "[m3] user\n[m3.0] result of Bash: x.txt\n[m3.1] result of Read (failed): port 8443",
    "m3.1": "[m3.1] result of Read (failed), 9 chars\nport 8443",
    "m4": '[m4] assistant\n[m4.0] ASSISTANT: Done.\n[m4.1] call Write: {"path":"b.py"}',  # it never got an output
    "m4.1": '[m4.1] call Write, 15 chars\n{"path":"b.py"}',
    "t1": T1,
    "t2": "[t2] messages 5-5\n[m5.0] USER: And now?",
    "t9": "There is no turn t9. The archive has 2 turns.",
    "m9": "There is no message m9. The archive has 6 messages.",
    "m2.9": "Message m2 has no block 9. It has 4.",
    "m1234567890123456": "There is no such ref. The archive has 6 messages.",
}
OLD_CALLS = {
    "m2": '[m2] assistant\n[m2.0] thinking: hm\n[m2.1] ASSISTANT: Looking.\n[m2.2] call Read: {"path":"a.py"}\n[m2.3] call Bash: {"cmd":"ls"}',
    "m2.2": '[m2.2] call Read, 15 chars\n{"path":"a.py"}',
    "m2.3": '[m2.3] call Bash, 12 chars\n{"cmd":"ls"}',
}
FOUND = '1 block match "8443". Best 1:\n[m3.1] result of Read (failed) (9 chars):\nport 8443'
FOUND_CALL = '1 block match "ls". Best 1:\n[m2.3] call Bash (12 chars):\n{"cmd":"ls"}'
NO_REQUEST = "Give a ref from the digest (t12, m340 or m340.2) or a search query."


def test_everything_else_stays_as_it_is():
    a = small()
    for profile in ("foldback", "flashfold", "foldback"):  # one archive, so neither profile may change what the other gives
        kw = {"profile": profile}
        recall(a, "m2", **kw)
        assert {ref: recall(a, {"ref": ref}, **kw) for ref in SAME} == SAME
        assert recall(a, "8443", **kw) == FOUND and recall(a, {"query": "ls"}, **kw) == FOUND_CALL
        assert recall(a, {"ref": "x7"}, **kw) == '"x7" is not a ref. Refs look like t12, m340 or m340.2.'
        assert recall(a, None, **kw) == recall(a, {"ref": " "}, **kw) == NO_REQUEST
        assert recall(a, {"query": "zebra"}, **kw) == 'Nothing in the archive matches "zebra".'
        if profile == "foldback":
            assert {ref: recall(a, ref, **kw) for ref in OLD_CALLS} == OLD_CALLS


def test_long_replies_that_stay_as_they_are():
    a = Archive("anthropic", [ASK, said("assistant", use("a", "Write", content="x" * 1000)), said("user", gave("a", "y" * 1000))])
    text = '{"content":"' + "x" * 1000 + '"}'
    for ref, start, body, kw in (("m2.0", "[m2.0] result of Write, 1000 chars", "y" * 1000, {}), ("m1.0", "[m1.0] call Write, 1014 chars", text, {"profile": "foldback"})):
        assert recall(a, ref, max_chars=300, **kw) == f"{start}, showing 0-300. For the rest, ask again with offset 300\n{body[:300]}"
        assert recall(a, ref, offset=900, **kw) == f"{start}, showing 900-{len(body)}\n{body[900:]}"
    cut = "[m2] user\n[m2.0] result of Write (1000 chars): " + "y" * 155 + " …(+779 chars, recall m2.0)… " + "y" * 66
    assert recall(a, "m2", max_chars=300) == recall(a, "m2", max_chars=300, profile="foldback") == cut


@every_format
def test_a_call_with_an_empty_output(fmt):
    a = Archive(fmt, [ASK, *one_call(fmt, "")])
    for ref in ("m1", "m1.0"):
        assert '{"path":"a.py"}' in recall(a, ref)


ODD_IDS = [None, "", 7, ["a"], {"a": 1}]


@every_format
def test_odd_requests_and_messages_are_answered(fmt):
    junk = [None, 7, "text", [], {}, {"role": "assistant", "content": 5}, {"role": "assistant", "content": [None, 3, {}]}, {"type": "function_call"}, {"role": "tool"}]
    a = Archive(fmt, [m for i in ODD_IDS for m in one_call(fmt, "out", i)] + junk)
    for i in range(len(a.messages) + 1):
        for ref in (f"m{i}", f"m{i}.0", f"m{i}.1"):
            assert isinstance(recall(a, ref), str)
    b = Archive(fmt, [ASK, *one_call(fmt, RAW)])
    for odd in ("x", -5, 0, 1e400, float("nan"), 10**400, [], True, 2.5):
        for ref in ("m1", "m1.0"):
            assert isinstance(recall(b, {"ref": ref, "offset": odd, "maxChars": odd}), str)
    assert isinstance(recall(Archive(fmt, []), "m0.0"), str)


# ------------------------------------------------------------- R4: what the server says about itself


@pytest.mark.parametrize("agent", AGENTS)
def test_the_instructions_fit_what_codex_shows(serve, agent):
    text = serve(agent).ask("initialize", protocolVersion="2025-06-18")["instructions"]
    assert len(text) <= 250, len(text)
    for meaning, words in {
        "the app": re.escape(APP[agent]),
        "the tools": r"search|recall|\btools?\b|look",
        "something earlier is missing": r"earlier|missing|can't see|cannot see|not in (view|context)|\blost\b",
        "first": r"\bbefore\b|\binstead\b|rather than|\bfirst\b",
        "saying it doesn't know": r"\bknow|unsure|unknown|no record|giving up|can't (say|tell)",
        "asking the user": r"\bask",
        "redoing work": r"\bre-?do|\bagain\b|\brepeat|\bre-?run",
        "this session": r"\b(this|current)\b[^.]{0,40}\b(session|conversation|chat)",
        "a compaction": r"compact",
        "past sessions": r"\b(past|previous|earlier|older|other|all)\b[^.]{0,30}\b(sessions|conversations|chats)",
    }.items():
        assert re.search(words, text, re.I), f"{meaning}: {text}"
    assert not re.search("claude|" + "|".join(name for a, name in APP.items() if a != agent), text, re.I)


def test_the_claude_code_instructions_stay(serve):
    assert serve("claude").ask("initialize")["instructions"] == "Search and read past Claude Code sessions on this machine."

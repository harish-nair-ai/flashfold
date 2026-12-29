"""A search finds the original, not flashfold's own earlier lookups, which repeat the query and quote other blocks."""
import hashlib
import json
import re
import sqlite3

import pytest

from conftest import agent_history
from flashfold import Archive, Store, recall
from flashfold.mcp import Sessions
from test_agent_sessions import Server, codex_meta, gemini_head, gemini_row, item, place, write

QUERY = "shottr version installed brew"
#: Every one of these matches the query, some by one word only.
ORIGINALS = [
    ("user", "Which shottr version is installed, and did it come from brew?"),
    ("assistant", "Shottr 1.8.1, says brew."),
    ("user", "The version of the other document is old"),
    ("assistant", "I installed nothing else today"),
]
QUOTED = "\n".join(f"[m{i}.0] {'USER' if role == 'user' else 'ASSISTANT'} ({len(text)} chars):\n{text}" for i, (role, text) in enumerate(ORIGINALS))
TOOLS = ("search_sessions", "recall", "session_digest", "list_sessions")


def ask_of(tool):
    return {"search_sessions": {"query": QUERY, "limit": 8}, "recall": {"session": "one", "query": QUERY}, "session_digest": {"session": "shottr version installed brew"}}.get(tool, {"project": QUERY})


def reply_of(tool):
    if tool == "search_sessions":
        return f'2 results for "{QUERY}":\n- session one [m0.0] USER: Which [shottr] [version] is [installed]\n- session one [m1.0] ASSISTANT: [Shottr] 1.8.1, says [brew].\nRead more with recall(session, ref).'
    return f'4 blocks match "{QUERY}". Best 4:\n{QUOTED}'


# ------------------------------------------------------------- how each app writes a lookup down


def anthropic(name, input, id, reply):
    return [{"role": "assistant", "content": [{"type": "tool_use", "id": id, "name": name, "input": input}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": id, "content": [{"type": "text", "text": reply}]}]}]


def openai(name, input, id, reply):
    return [{"role": "assistant", "content": None, "tool_calls": [{"id": id, "type": "function", "function": {"name": name, "arguments": json.dumps(input)}}]},
            {"role": "tool", "tool_call_id": id, "content": reply}]


def ai_sdk(name, input, id, reply):
    return [{"role": "assistant", "content": [{"type": "tool-call", "toolCallId": id, "toolName": name, "input": input}]},
            {"role": "tool", "content": [{"type": "tool-result", "toolCallId": id, "toolName": name, "output": {"type": "text", "value": reply}}]}]


def codex_function(name, input, id, reply, **more):
    return [{"type": "function_call", "name": name, **more, "arguments": json.dumps(input), "call_id": id},
            {"type": "function_call_output", "call_id": id, "output": [{"type": "input_text", "text": "Wall time: 0.0058 seconds\nOutput:"}, {"type": "input_text", "text": reply}]}]


def codex_custom(name, input, id, reply):
    return [{"type": "custom_tool_call", "name": name, "status": "completed", "input": input, "call_id": id},
            {"type": "custom_tool_call_output", "call_id": id, "output": [{"type": "input_text", "text": "Script completed\nWall time 0.2 seconds\nOutput:\n"}, {"type": "input_text", "text": reply}]}]


def js(input):
    return "{" + ", ".join(f"{k}:{json.dumps(v)}" for k, v in input.items()) + "}"


def codex_exec(tool, input, id, reply):
    return codex_custom("exec", f"const r = await tools.mcp__flashfold__{tool}({js(input)}); text(r);", id, reply)


def codex_exec_together(tool, input, id, reply):
    code = f"const [a, b] = await Promise.all([\n  tools.mcp__flashfold__{tool}({js(input)}),\n  tools.mcp__flashfold__recall({js(ask_of('recall'))}),\n]);\ntext(a); text(b);"
    return codex_custom("exec", code, id, reply)


def named(build, prefix):
    return lambda tool, input, id, reply: build(prefix + tool, input, id, reply)


def own_tool(build):
    """Pi and OpenCode have one tool of a fixed name."""
    return lambda tool, input, id, reply: build("flashfold_recall", {"query": QUERY}, id, reply)


SHAPES = {
    "claude plugin": ("anthropic", named(anthropic, "mcp__plugin_flashfold_flashfold__")),
    "claude by hand": ("anthropic", named(anthropic, "mcp__flashfold__")),
    "gemini": ("anthropic", lambda tool, input, id, reply: anthropic("mcp_flashfold_" + tool, input, id, f"<untrusted_context>\n{reply}\n</untrusted_context>")),
    "pi and opencode": ("anthropic", own_tool(anthropic)),
    "codex exec": ("responses", codex_exec),
    "codex exec together": ("responses", codex_exec_together),
    # As recorded from Codex: the server is only in a field of its own.
    "codex namespace": ("responses", lambda tool, input, id, reply: codex_function(tool, input, id, reply, namespace="mcp__flashfold")),
    "responses": ("responses", named(codex_function, "mcp__flashfold__")),
    "openai": ("openai", named(openai, "mcp__flashfold__")),
    "openai own tool": ("openai", own_tool(openai)),
    "ai-sdk": ("ai-sdk", named(ai_sdk, "mcp__flashfold__")),
}
every_shape = pytest.mark.parametrize("shape", SHAPES)


def history(shape, rounds=30):
    """The originals among many lookups, the last of them still without a reply. Also the refs of the originals."""
    build = SHAPES[shape][1]
    lookups = [m for i in range(rounds) for m in build(TOOLS[i % 4], ask_of(TOOLS[i % 4]), f"c{i}", reply_of(TOOLS[i % 4]))]
    said = [{"role": role, "content": text} for role, text in ORIGINALS]
    messages = [*lookups[:4], *said[:2], *lookups[4:8], *said[2:], {"role": "user", "content": "Go on"}, *lookups[8:]]
    messages.append(build("search_sessions", ask_of("search_sessions"), "last", "")[0])
    return messages, {"m4.0", "m5.0", "m10.0", "m11.0"}


def shown(reply):
    """The refs of the blocks a search shows, in order. A lookup that is shown can quote more of them after its own."""
    return re.findall(r"^\[(m\d+\.\d+)\] .*\(\d+ chars\):$", reply, re.M)


def assert_originals_first(refs, originals, limit=99):
    """As many originals as fit come before anything else."""
    n = min(limit, len(originals))
    assert len(set(refs[:n])) == n and set(refs[:n]) <= originals, refs[:12]


# ------------------------------------------------------------- originals before lookups


@every_shape
def test_recall_with_a_query_finds_the_originals_first(shape):
    messages, originals = history(shape)
    a = Archive(SHAPES[shape][0], messages)
    assert_originals_first(shown(recall(a, QUERY)), originals)
    for word, best in (("shottr", {"m4.0", "m5.0"}), ("version", {"m4.0", "m10.0"}), ("installed", {"m4.0", "m11.0"})):
        assert_originals_first(shown(recall(a, word)), best)
    for limit in (200, 500, 1000):  # a small reply shows fewer blocks
        refs = shown(recall(a, {"query": QUERY, "maxChars": limit}))
        assert refs
        assert_originals_first(refs, originals, len(refs))


@every_shape
def test_store_search_finds_the_originals_first(shape):
    messages, originals = history(shape)
    fmt = SHAPES[shape][0]
    with Store() as at_once, Store() as live:
        at_once.save("s", messages, format=fmt)
        for n in range(1, len(messages) + 1):  # a call and its reply are often saved apart
            live.save("s", messages[:n], format=fmt)
        for store in (at_once, live):
            for limit in (1, 2, 4, 20, 200):
                refs = [h.ref for h in store.search(QUERY, limit=limit)]
                assert len(refs) == min(limit, len(messages) - 1)  # the lookups come last, and are not left out
                assert_originals_first(refs, originals, limit)
            assert_originals_first(shown(store.recall("s", {"query": QUERY})), originals)


def test_lookups_in_one_session_do_not_hide_an_original_in_another():
    messages, _ = history("claude plugin")
    lookups = [m for m in messages if isinstance(m["content"], list)]
    with Store() as store:
        store.save("asking", lookups)
        store.save("answer", [{"role": role, "content": text} for role, text in ORIGINALS])
        for kw in ({}, {"session": ["asking", "answer"]}):
            for limit in (1, 4):
                assert {h.session for h in store.search(QUERY, limit=limit, **kw)} == {"answer"}


def write_0_6_0(path, fmt, messages):
    """A store file as flashfold 0.6.0 leaves it."""
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE sessions (id TEXT PRIMARY KEY, format TEXT NOT NULL, count INTEGER NOT NULL DEFAULT 0,
            last_hash TEXT NOT NULL DEFAULT '', created REAL NOT NULL, updated REAL NOT NULL);
        CREATE TABLE messages (session TEXT NOT NULL, idx INTEGER NOT NULL, hash TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY (session, idx)) WITHOUT ROWID;
        CREATE VIRTUAL TABLE blocks USING fts5(text, label UNINDEXED, session UNINDEXED, ref UNINDEXED, tokenize = 'unicode61');
        INSERT INTO meta VALUES ('schema', '1');
    """)
    a = Archive(fmt, messages)
    for i, m in enumerate(messages):
        body = json.dumps(m, ensure_ascii=False, separators=(",", ":"))
        last = hashlib.sha1(body.encode()).hexdigest()
        db.execute("INSERT INTO messages VALUES ('s', ?, ?, ?)", (i, last, body))
        head, text = recall(a, f"m{i}.0", max_chars=10**6, profile="foldback").split("\n", 1)
        label = re.fullmatch(r"\[m\d+\.0\] (.*), \d+ chars", head).group(1)
        db.execute("INSERT INTO blocks (text, label, session, ref) VALUES (?, ?, 's', ?)", (text, label, f"m{i}.0"))
    db.execute("INSERT INTO sessions VALUES ('s', ?, ?, ?, 1.0, 1.0)", (fmt, len(messages), last))
    db.commit()
    db.close()


@pytest.mark.parametrize("shape", ["claude plugin", "codex exec", "codex namespace"])
def test_a_store_written_by_flashfold_0_6_0(tmp_path, shape):
    """Its index already holds the lookups, and a session that no longer changes is not indexed again."""
    fmt, (messages, originals) = SHAPES[shape][0], history(shape)
    path = tmp_path / "old.db"
    write_0_6_0(path, fmt, messages)
    for _ in range(2):  # opened, and opened again
        with Store(str(path)) as store:
            for limit in (1, 4, 20):
                assert_originals_first([h.ref for h in store.search(QUERY, limit=limit)], originals, limit)
            assert store.archive("s").messages == messages
    with Store(str(path)) as store:
        store.save("s", [*messages, {"role": "user", "content": "Is zebraword new?"}], format=fmt)
        assert [h.ref for h in store.search("zebraword")] == [f"m{len(messages)}.0"]
        assert_originals_first([h.ref for h in store.search(QUERY, limit=4)], originals)


@pytest.mark.parametrize("shape,build", [("claude plugin", anthropic), ("codex exec", codex_function), ("codex namespace", codex_function), ("openai", openai), ("ai-sdk", ai_sdk)])
def test_an_id_used_again_does_not_turn_an_original_into_a_lookup(shape, build):
    fmt, lookup = SHAPES[shape]
    ask, reply = ask_of("recall"), reply_of("recall")
    shell = [build("shell", {"cmd": f"brew list shottr {n}"}, "call_0", f"shottr 1.8.{n} is installed") for n in range(2)]
    messages = [*shell[0], *lookup("recall", ask, "call_0", reply), *shell[1], *lookup("recall", ask, "call_0", reply)]
    originals = {"m0.0", "m1.0", "m4.0", "m5.0"}
    assert_originals_first(shown(recall(Archive(fmt, messages), QUERY)), originals)
    with Store() as store:
        store.save("s", messages, format=fmt)
        assert_originals_first([h.ref for h in store.search(QUERY, limit=4)], originals)


# ------------------------------------------------------------- through the MCP server


@pytest.fixture
def serve(tmp_path):
    """Start a server that finds only the sessions under tmp_path, by the folders each app uses."""
    running = []

    def go(agent):
        env = {"CODEX_HOME": "codex", "GEMINI_CLI_HOME": "gemini", "CLAUDE_CONFIG_DIR": "claude", "XDG_CACHE_HOME": "cache",
               "FLASHFOLD_DB": "claude.db", "FLASHFOLD_CLAUDE_PROJECTS": "claude/projects"}
        (tmp_path / "home").mkdir(exist_ok=True)
        s = Server(tmp_path / "home", tmp_path / "err.txt", ("--agent", agent) if agent != "claude" else (), {k: str(tmp_path / v) for k, v in env.items()}, "")
        running.append(s)
        return s

    yield go
    for s in running:
        s.close()


def rows(agent, messages):
    """The messages as the app writes them to its session file."""
    if agent == "codex":
        return [item(**{"kind": m["type"], **{k: v for k, v in m.items() if k != "type"}}) if "type" in m else
                item("message", role=m["role"], content=[{"type": "input_text" if m["role"] == "user" else "output_text", "text": m["content"]}]) for m in messages]
    if agent == "claude":
        return [{"type": m["role"], "sessionId": "s", "uuid": f"u{id(m)}", "message": {"id": f"i{id(m)}", **m}} for m in messages]
    out = []
    for n, m in enumerate(messages):
        who, content = ("user" if m["role"] == "user" else "gemini"), m["content"]
        if isinstance(content, str):
            out.append(gemini_row(f"{id(m)}", who, content))
        elif who == "gemini":
            c = content[0]
            out.append(gemini_row(f"{id(m)}", who, "", toolCalls=[{"id": c["id"], "name": c["name"], "args": c["input"], "status": "success"}]))
        else:
            c, name = content[0], messages[n - 1]["content"][0]["name"]
            out.append(gemini_row(f"{id(m)}", who, [{"functionResponse": {"id": c["tool_use_id"], "name": name, "response": {"output": c["content"][0]["text"]}}}]))
    return out


@pytest.mark.parametrize("agent,shape", [("claude", "claude plugin"), ("claude", "claude by hand"), ("codex", "codex exec"), ("codex", "codex namespace"), ("gemini", "gemini")])
def test_a_running_session_that_was_searched_before(serve, tmp_path, agent, shape):
    def path(n):
        if agent == "claude":
            return tmp_path / "claude" / "projects" / "-home-dev-app" / f"s{n}.jsonl"
        return place(agent, tmp_path / ("codex/sessions" if agent == "codex" else "gemini/.gemini/tmp"), n)

    head = {"codex": lambda n: [codex_meta(n)], "gemini": lambda n: [gemini_head(n)], "claude": lambda n: []}[agent]
    messages, originals = history(shape, 12)
    write(path(1), head(1) + rows(agent, messages))
    lookups = [m for m in messages if not isinstance(m.get("content"), str)]
    write(path(2), head(2) + rows(agent, [{"role": "user", "content": "Look it up"}, *lookups]))
    s = serve(agent)
    main = next(iter(s.found("Go on")))
    later = [{"role": "user", "content": "And what brew version do I have?"}, *SHAPES[shape][1]("search_sessions", ask_of("search_sessions"), "later", reply_of("search_sessions"))]
    for _ in range(2):
        for limit in (1, 3, 30):
            hits = re.findall(r"^- session (\S+) \[(m\d+\.\d+)\]", s.tool("search_sessions", query=QUERY, limit=limit), re.M)
            n = min(limit, len(originals))
            assert {sid for sid, _ in hits[:n]} == {main}
            assert_originals_first([ref for _, ref in hits], originals, limit)
        assert_originals_first(shown(s.tool("recall", session=main, query=QUERY)), originals)
        assert "1.8.1" in s.tool("recall", session=main, query="shottr brew", maxChars=600)
        write(path(1), rows(agent, later), "a")  # the search above is written down too
        originals = {*originals, f"m{len(messages)}.0"}


# ------------------------------------------------------------- lookups are still there


@every_shape
def test_a_lookup_can_be_read_by_ref(shape):
    fmt, build = SHAPES[shape]
    a = Archive(fmt, [{"role": "user", "content": "Look it up"}, *build("recall", ask_of("recall"), "c1", reply_of("recall"))])
    with Store() as store:
        store.save("s", a)
        for read in (lambda ref: recall(a, ref), lambda ref: store.recall("s", ref)):
            assert QUERY in read("m1") and QUERY in read("m1.0")
            assert reply_of("recall") in read("m2") and reply_of("recall") in read("m2.0")
            assert QUERY in read("t1") and reply_of("recall") in read("t1")


@every_shape
def test_a_search_that_only_lookups_match_gives_them(shape):
    fmt, build = SHAPES[shape]
    assert_only_lookups_found(fmt, build("recall", ask_of("recall"), "c1", reply_of("recall")))


def assert_only_lookups_found(fmt, lookup):
    messages = [{"role": "user", "content": "Look it up"}, *lookup]
    assert re.match(rf'[12] blocks? match "{QUERY}"\. Best [12]:\n\[m[12]\.0\] ', recall(Archive(fmt, messages), QUERY))
    with Store() as store:
        store.save("s", messages, format=fmt)
        assert {h.ref for h in store.search(QUERY)} == {"m1.0", "m2.0"}
        assert [h.ref for h in store.search("look")] == ["m0.0"]


# ------------------------------------------------------------- lookups under any other name


def responses(name, input, id, reply):
    return [{"type": "function_call", "name": name, "arguments": json.dumps(input), "call_id": id}, {"type": "function_call_output", "call_id": id, "output": reply}]


BUILD = {"anthropic": anthropic, "openai": openai, "responses": responses, "ai-sdk": ai_sdk}
every_format = pytest.mark.parametrize("fmt", BUILD)
SAID = [{"role": role, "content": text} for role, text in ORIGINALS]
#: The conversation that is looked up. m5 is a call and m6 its output; m10 holds every word of the query.
WORLD = [*SAID, {"role": "user", "content": "Go on"}, *anthropic("Bash", {"command": "brew list --versions"}, "b", "shottr 1.8.1, a version installed by brew"),
         *({"role": "user", "content": f"Step {i}"} for i in range(3)), {"role": "user", "content": "So brew installed that shottr version"}]
SESSION = "-home-dev-app/one"
QUOTES = ' the "shottr" version, installed by brew? '
#: name: (the tool's name, what gives the reply, the input)
ASKS = {
    "query": ("recall", "library", {"query": QUERY}),
    "query and size": ("recall", "library", {"query": QUERY, "maxChars": 700, "offset": 0}),
    "query, other spelling of size": ("recall", "library", {"query": QUERY, "max_chars": 700}),
    "query with quotes": ("recall", "library", {"query": QUOTES}),
    "query and empty fields": ("recall", "library", {"ref": None, "query": QUERY, "offset": None, "maxChars": None}),
    "query and empty ref": ("recall", "library", {"ref": "", "query": QUERY}),
    "query without a match": ("recall", "empty", {"query": QUERY}),
    "message": ("recall", "library", {"ref": "m0"}),
    "message with brackets": ("recall", "library", {"ref": "[M0]"}),
    "block": ("recall", "library", {"ref": "m0.0"}),
    "block from an offset": ("recall", "library", {"ref": "m0.0", "offset": 6}),
    "call and its output": ("recall", "library", {"ref": "m5.0"}),
    "turn": ("recall", "library", {"ref": "t1"}),
    "ref before query": ("recall", "library", {"ref": "m0", "query": "zebra"}),
    "renamed": ("look_back", "library", {"query": QUERY}),
    "server recall": ("mcp__ff__recall", "recall", {"session": SESSION, "query": QUERY}),
    "server recall by ref": ("mcp__ff__recall", "recall", {"session": SESSION, "ref": "m0.0", "maxChars": 900}),
    "server search": ("mcp__ff__search_sessions", "search_sessions", {"query": QUERY, "limit": 5}),
    "server search with quotes": ("mcp__ff__search_sessions", "search_sessions", {"query": QUOTES, "project": "app"}),
    "server search without a match": ("mcp__ff__search_sessions", "search_sessions", {"query": QUERY, "project": "nowhere"}),
}
every_ask = pytest.mark.parametrize("ask", ASKS)
#: What an app puts around a reply.
AROUND = {"plain": "{}", "codex": "Wall time: 0.0058 seconds\nOutput:\n{}", "codex exec": "Script completed\nWall time 0.2 seconds\nOutput:\n\n{}", "gemini": "<untrusted_context>\n{}\n</untrusted_context>"}


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """The reply flashfold itself gives to an input."""
    root = tmp_path_factory.mktemp("claude")
    write(root / f"{SESSION}.jsonl", rows("claude", WORLD))
    sessions = Sessions(root=root, db=":memory:")
    assert sessions.sync() == 1

    def reply(source, input):
        if source in ("library", "empty"):
            return recall(Archive("anthropic", WORLD if source == "library" else [{"role": "user", "content": "Hello"}]), input)
        return getattr(sessions, source)(input)

    yield reply
    sessions.store.close()


def test_the_replies_are_what_these_tests_need(real):
    for name, (_, source, input) in ASKS.items():
        text = real(source, input)
        assert "shottr" in text.lower() and not text.startswith(("There is no", "No session")), (name, text)


def orders(fmt, messages, query=QUERY):
    """The refs a search shows, from recall and from Store.search, counted from the first of `messages`.

    They stand after others, so that no ref a real reply quotes is one of theirs.
    """
    before = len(WORLD) + 5
    messages = [{"role": "user", "content": "Hello"}] * before + messages
    with Store() as store:
        store.save("s", messages, format=fmt)
        for refs in (shown(recall(Archive(fmt, messages), query)), [h.ref for h in store.search(query, limit=200)]):
            at = [int(ref[1:].split(".")[0]) - before for ref in refs]
            yield [f"m{i}.0" for i in at if i >= 0]


@every_ask
def test_a_lookup_under_another_name_comes_after_the_originals(real, ask):
    tool, source, input = ASKS[ask]
    for fmt, build in BUILD.items():
        for around in AROUND.values():
            reply = around.format(real(source, input))
            lookups = [m for i in range(3) for m in build(tool, input, f"c{i}", reply)]
            found, stored = orders(fmt, [*SAID, *lookups])
            for refs in (found, stored):
                assert set(refs[:4]) == {"m0.0", "m1.0", "m2.0", "m3.0"}, (fmt, around, refs)
            assert {"m5.0", "m7.0", "m9.0"} <= set(stored[4:])  # they come last, and are not left out


@every_ask
def test_a_reply_saved_after_its_call_comes_after_the_originals(real, ask):
    tool, source, input = ASKS[ask]
    for fmt, build in BUILD.items():
        messages = [*SAID, *build(tool, input, "c", real(source, input))]
        with Store() as store:
            for n in range(1, len(messages) + 1):
                store.save("s", messages[:n], format=fmt)
            refs = [h.ref for h in store.search(QUERY, limit=200) if h.ref != "m4.0"]
        assert set(refs[:4]) == {"m0.0", "m1.0", "m2.0", "m3.0"} and refs[4:] == ["m5.0"], (fmt, refs)


@every_format
def test_lookups_under_another_name_are_found_when_nothing_else_matches(real, fmt):
    assert_only_lookups_found(fmt, BUILD[fmt]("recall", {"query": QUERY}, "c1", real("library", {"query": QUERY})))


@every_ask
def test_an_older_store_with_lookups_under_another_name(real, tmp_path, ask):
    tool, source, input = ASKS[ask]
    lookups = [m for i in range(3) for m in openai(tool, input, f"c{i}", real(source, input))]
    write_0_6_0(tmp_path / "old.db", "openai", [*SAID, *lookups])
    with Store(str(tmp_path / "old.db")) as store:
        assert_originals_first([h.ref for h in store.search(QUERY, limit=4)], {"m0.0", "m1.0", "m2.0", "m3.0"})


#: name: (the call's input, the reply, or what gives it and the input it answered)
NEAR_MISSES = {
    "another reply": ({"query": QUERY}, f"My notes on {QUERY}: 1.8.1"),
    "a reply that sounds alike": ({"query": QUERY}, f'3 notes match "{QUERY}". Best 3:\n[n1] shottr'),
    "the query in a longer reply": ({"query": QUERY}, f'I found that 3 blocks match "{QUERY}" in the brew log'),
    "a longer query": ({"query": QUERY + " app"}, ("library", {"query": QUERY})),
    "a shorter query": ({"query": QUERY}, ("library", {"query": QUERY + " app"})),
    "another query of a server": ({"query": QUERY + " app"}, ("search_sessions", {"query": QUERY})),
    "another block": ({"ref": "m1.0"}, ("library", {"ref": "m10.0"})),
    "another message": ({"ref": "m1"}, ("library", {"ref": "m10"})),
    "a turn for a message": ({"ref": "m1"}, ("library", {"ref": "t1"})),
    "a search for a ref": ({"ref": "m10"}, ("library", {"query": QUERY})),
    "another field": ({"query": QUERY, "path": "src"}, ("library", {"query": QUERY})),
    "another field with a ref": ({"ref": "m10", "repo": "shottr version installed brew"}, ("library", {"ref": "m10"})),
    "a command": ({"command": f"flashfold recall run.gz --query '{QUERY}'"}, ("library", {"query": QUERY})),
    "no reply yet": ({"query": QUERY}, None),
}
#: Matches one word of the query, so an original that repeats the query ranks above it and a lookup below.
WEAK = {"role": "user", "content": "The version of the other document is old"}


@every_format
@pytest.mark.parametrize("miss", NEAR_MISSES)
def test_a_near_miss_is_an_original(real, fmt, miss):
    input, reply = NEAR_MISSES[miss]
    if isinstance(reply, tuple):
        reply = real(*reply)
        assert "shottr version" in reply
    for tool in ("recall", "mcp__ff__search_sessions"):
        pair = BUILD[fmt](tool, input, "c", reply or "")[: 1 if reply is None else 2]
        strong = {f"m{i}.0" for i, text in enumerate((json.dumps(input), reply or "")) if "shottr version" in text}
        for refs in orders(fmt, [*pair, WEAK]):
            assert strong and strong <= set(refs[: refs.index(f"m{len(pair)}.0")]), (tool, refs)


# ------------------------------------------------------------- one exec that does more than look up

SHELL = f'tools.exec_command({{cmd:"echo {QUERY}"}})'
LOOKUP = f"tools.mcp__flashfold__recall({js(ask_of('recall'))})"


@pytest.mark.parametrize("code", [
    f"const a = await {SHELL}; const b = await {LOOKUP}; text(a.output); text(b);",
    f"const b = await {LOOKUP};\ntext(b);\nconst a = await {SHELL};\ntext(a.output);",
    f"const [a, b] = await Promise.all([{LOOKUP}, {SHELL}]); text(a); text(b.output);",
    f'const b = await {LOOKUP}; text(b); text(await tools.mcp__github__search_code({{query:"shottr"}}));',
    f"const b = await {LOOKUP}; text(b); text(await tools.mcp__flashfold_notes__recall({{query:1}}));",
    f"const b = await {LOOKUP}; text(`${{(await {SHELL}).output}} ${{b}}`);",
    f'const b = await {LOOKUP}; text(b); const a = await tools["exec_command"]({{cmd:"echo {QUERY}"}}); text(a.output);',
], ids=["shell first", "lookup first", "together", "another server", "a server named alike", "inside a template", "by its name in brackets"])
def test_an_exec_that_also_calls_another_tool_is_an_original(real, code):
    messages = [*codex_custom("exec", code, "a", "shottr 1.8.1\n" + real("library", {"query": QUERY})), WEAK]
    for refs in orders("responses", messages):
        assert set(refs[:2]) == {"m0.0", "m1.0"} and "m2.0" in refs, refs


# ------------------------------------------------------------- originals that look like lookups

CODE = 'const r = await tools.mcp__flashfold__search_sessions({query:"shottr version"}); text(r);'
ALIKE = {
    "anthropic": [
        {"role": "user", "content": "flashfold's mcp__flashfold__recall gave the wrong shottr version"},
        *anthropic("recall", {"query": "shottr version"}, "a", "My own notes: shottr version 1.8"),
        *anthropic("search", {"query": "shottr version"}, "b", "The web says shottr version 1.9"),
        *anthropic("search_sessions", {"query": "shottr version"}, "c", "Cinema sessions: shottr version premiere"),
        *anthropic("mcp__notes__recall", {"query": "shottr version"}, "d", "Notes server: shottr version 1.7"),
        *anthropic("mcp__cinema__search_sessions", {"query": "shottr version"}, "e", "Two sessions of shottr version"),
        *anthropic("Bash", {"command": "flashfold recall run.gz --query 'shottr version'"}, "f", reply_of("recall")),
        *anthropic("Bash", {"command": "grep -rn mcp__flashfold__recall src # shottr version"}, "g", "src/a.py: mcp__flashfold__recall  # shottr version"),
        *anthropic("Read", {"file_path": "flashfold/shottr version/recall.py"}, "h", f"def recall(): ...  # {CODE}"),
        *anthropic("Write", {"file_path": "docs/mcp__flashfold__recall.md", "content": CODE}, "i", "Wrote the shottr version page"),
        {"role": "user", "content": "It printed this:\n" + reply_of("search_sessions")},
        {"role": "assistant", "content": f"I would call {CODE}"},
    ],
    "responses": [
        {"role": "user", "content": "flashfold's mcp__flashfold__recall gave the wrong shottr version"},
        *codex_custom("exec", 'const r = await tools.exec_command({cmd:"rg -n mcp__flashfold__search_sessions src # shottr version"}); text(r.output);', "a", "src/b.py: shottr version"),
        *codex_custom("exec", f"const r = await tools.exec_command({{cmd:{json.dumps('echo ' + json.dumps(CODE))}}}); text(r.output);", "b", CODE),
        *codex_custom("exec", 'const r = await tools.mcp__github__search_code({query:"flashfold shottr version"}); text(r);', "c", "github: shottr version"),
        *codex_custom("apply_patch", f"*** Begin Patch\n*** Add File: docs/x.md\n+{CODE}\n*** End Patch", "d", "Done with the shottr version patch"),
        *codex_function("recall", {"query": "shottr version"}, "e", "My own notes: shottr version 1.8"),
        *codex_function("search_sessions", {"query": "shottr version"}, "f", "Two sessions of shottr version", namespace="mcp__cinema"),
        *codex_function("exec_command", {"cmd": "flashfold recall run.gz --query 'shottr version'"}, "g", reply_of("recall")),
        {"role": "assistant", "content": f"I would call {CODE}"},
    ],
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def found_by_store(messages, fmt, query, limit=100):
    with Store() as store:
        store.save("s", messages, format=fmt)
        return [(h.ref, h.label, h.snippet) for h in store.search(query, limit=limit)]


#: What flashfold 0.6.0 gives: the blocks recall shows in order, its whole reply, and every hit of Store.search.
ALIKE_BEFORE = {
    "anthropic": (["m20.0", "m19.0", "m18.0", "m17.0"], "2c4ced67d023cf7a", "0c4e319e2045eade"),
    "responses": (["m15.0", "m14.0", "m0.0", "m1.0"], "b576ee6b1bfa17cc", "548a3dbd8b2b390d"),
}


@pytest.mark.parametrize("fmt", ALIKE)
def test_originals_that_look_like_lookups_are_found_as_before(fmt):
    messages = ALIKE[fmt]
    reply = recall(Archive(fmt, messages), "shottr version", max_chars=20_000)
    hits = found_by_store(messages, fmt, "shottr version")
    assert len(hits) == len(messages)  # every block matches, and every one is found
    assert (shown(reply)[:4], digest(reply), digest(json.dumps(hits))) == ALIKE_BEFORE[fmt]


# ------------------------------------------------------------- what stays byte for byte

QUERIES = ("parseConfig", "load_settings in server.py", "Which tests passed?", "zebra crossing", "turn 7 MAX_RETRIES")
PLAIN_BEFORE = {
    "flashfold": "c6e3d4d891763020",
    "foldback": "6e92100d1b444185",
    "store": "11fac0fc1a5fc85c",
}
FOLDBACK_BEFORE = {
    "claude plugin": "e03b2a3539ee05e1",
    "claude by hand": "0a0f6ba0fabc86c3",
    "gemini": "69dc437dd326079e",
    "pi and opencode": "e54f72832603084f",
    "codex exec": "e4b6c63fc09dedb8",
    "codex exec together": "5b3d0712e69708f7",
    "codex namespace": "3541ddc1b1737914",
    "responses": "2b41131a0ce3cf1d",
    "openai": "32ab2c80b1fa8f21",
    "openai own tool": "7402d849b39313ff",
    "ai-sdk": "0a0f6ba0fabc86c3",
}


@pytest.mark.parametrize("profile", ["flashfold", "foldback"])
def test_a_history_without_lookups_is_searched_as_before(profile):
    a = Archive("anthropic", agent_history())
    assert digest("\n".join(recall(a, q, profile=profile) for q in QUERIES)) == PLAIN_BEFORE[profile]
    if profile == "flashfold":
        assert digest(json.dumps([found_by_store(a.messages, "anthropic", q, 10) for q in QUERIES])) == PLAIN_BEFORE["store"]


@every_shape
def test_foldback_searches_lookups_as_before(shape):
    a = Archive(SHAPES[shape][0], history(shape, 8)[0])
    recall(a, QUERY)
    assert digest(recall(a, QUERY, profile="foldback")) == FOLDBACK_BEFORE[shape]

"""`flashfold mcp --agent codex|gemini`: the past sessions of Codex CLI and Gemini CLI, read through a real server process.

tests/data/sessions holds one session recorded from each app, compactions included. The other sessions are written
here in the same row shapes.
"""
import copy
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import pytest

from conftest import ROOT

DATA = ROOT / "tests" / "data" / "sessions"
AGENTS = ("codex", "gemini")
APP = {"codex": "Codex", "gemini": "Gemini CLI"}
HOME_VAR = {"codex": "CODEX_HOME", "gemini": "GEMINI_CLI_HOME"}
both = pytest.mark.parametrize("agent", AGENTS)

# ------------------------------------------------------------- the server


class Server:
    """One `flashfold mcp` process. `prelude` is Python run before it starts."""

    def __init__(self, home, log, args, env, prelude):
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("CODEX_", "GEMINI_", "FLASHFOLD_", "XDG_", "CLAUDE_"))}
        clean.update(PYTHONPATH=str(ROOT / "src"), HOME=str(home), USERPROFILE=str(home), **env)
        run = ["-c", f"import sys\n{prelude}\nfrom flashfold.cli import main\nmain(sys.argv[1:])"] if prelude else ["-m", "flashfold"]
        self.log, self.ids = log, 0
        with open(log, "wb") as err:
            self.p = subprocess.Popen([sys.executable, *run, "mcp", *map(str, args)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=clean)
        self.timer = threading.Timer(60, self.p.kill)
        self.timer.start()

    def err(self):
        return self.log.read_text(encoding="utf-8", errors="replace")

    def ask(self, method, **params):
        self.ids += 1
        try:
            self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.ids, "method": method, "params": params}).encode() + b"\n")
            self.p.stdin.flush()
        except OSError:
            pass
        line = self.p.stdout.readline()
        assert line, f"the server stopped: {self.err()[-600:]}"
        reply = json.loads(line.decode("utf-8"))
        assert reply["id"] == self.ids and "result" in reply, reply
        return reply["result"]

    def tool(self, name, **arguments):
        result = self.ask("tools/call", name=name, arguments=arguments)
        assert not result["isError"], result
        return result["content"][0]["text"]

    def sessions(self, **arguments):
        """What list_sessions shows: each session's line by id, in order."""
        lines = [x for x in self.tool("list_sessions", limit=100, **arguments).split("\n") if x.startswith("- ")]
        out = {x[2:].split()[0]: x for x in lines}
        assert len(out) == len(lines), lines
        return out

    def only(self):
        ids = list(self.sessions())
        assert len(ids) == 1, ids
        return ids[0]

    def found(self, query, **arguments):
        """The ids of the sessions that search_sessions finds."""
        return set(re.findall(r"^- session (\S+) \[m", self.tool("search_sessions", query=query, limit=30, **arguments), re.M))

    def history(self, sid):
        """Every message of a session, as recall gives it, without the outputs it adds to a call from later messages."""
        n = int(re.search(r"(\d+) messages?\b", self.sessions()[sid]).group(1))
        assert "no message" in self.tool("recall", session=sid, ref=f"m{n}")
        whole = (self.tool("recall", session=sid, ref=f"m{i}", maxChars=10**6) for i in range(n))
        return "\n".join(re.split(rf"\n(?=\[m(?!{i}\.)\d+\.\d+\] result)", text)[0] for i, text in enumerate(whole))

    def asked(self, sid):
        """What a digest says the user asked: the USER lines and their continuations."""
        digest = self.tool("session_digest", session=sid)
        return "\n".join(re.findall(r"^(?:\[t\d+\] USER:|  \|).*", digest, re.M))

    def close(self):
        self.p.stdin.close()
        code = self.p.wait(30)
        self.timer.cancel()
        self.p.stdout.close()
        return code


@pytest.fixture
def start(tmp_path):
    """Start a server on tmp_path/sessions and tmp_path/index.db, or with exactly the `args` given."""
    running = []
    (tmp_path / "home").mkdir()

    def go(agent, *args, env=None, prelude="", db="index.db"):
        args = args or ("--projects", tmp_path / "sessions", "--db", tmp_path / db)
        s = Server(tmp_path / "home", tmp_path / f"stderr-{len(running)}.txt", ("--agent", agent, *args), env or {}, prelude)
        running.append(s)
        return s

    yield go
    for s in running:
        s.timer.cancel()
        s.p.kill()
        s.p.wait()
        s.p.stdout.close()
        try:
            s.p.stdin.close()
        except OSError:
            pass


# ------------------------------------------------------------- session files


def uid(n):
    return f"{n:08d}-0000-4000-8000-000000000000"


def write(path, rows, mode="w"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode, encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return path


def row(kind, **payload):
    return {"timestamp": "2026-01-02T03:04:05.000Z", "type": kind, "payload": payload}


def item(kind, **fields):
    return row("response_item", type=kind, **fields)


def codex_text(role, text):
    return item("message", role=role, content=[{"type": "output_text" if role == "assistant" else "input_text", "text": text}])


def codex_meta(n, cwd="/home/dev/app", **more):
    return row("session_meta", id=uid(n), cwd=cwd, cli_version="0.180.0", **{"source": "cli", **more})


SAVED = {"$set": {"lastUpdated": "2026-01-02T03:04:05.000Z"}}  # Gemini CLI writes this after each message


def gemini_head(n, **more):
    return {"sessionId": uid(n), "projectHash": "ab12", "startTime": "2026-01-02T03:04:05.000Z", "kind": "main", **more}


def gemini_row(id, who, content, **more):
    content = [{"text": content}] if who == "user" and isinstance(content, str) else content
    return {"id": id, "timestamp": "2026-01-02T03:04:05.000Z", "type": who, "content": content, **more}


def gemini_call(id, name, args, status="success", **response):
    call = {"id": id, "name": name, "args": args, "status": status, "description": "about the tool"}
    return {**call, "result": [gemini_response(id, name, **response)]} if response else call


def gemini_response(id, name, **response):
    return {"functionResponse": {"id": id, "name": name, "response": response}}


def talk(agent, *texts):
    """Rows for a user and the agent taking turns."""
    if agent == "codex":
        return [codex_text("assistant" if i % 2 else "user", t) for i, t in enumerate(texts)]
    return [r for i, t in enumerate(texts) for r in (gemini_row(f"{t}-{i}", "gemini" if i % 2 else "user", t), SAVED)]


def place(agent, root, n, ending=".jsonl", project="app"):
    """Where the app keeps session n under the folder that --projects names."""
    if agent == "codex":
        return root / "2026" / "01" / "02" / f"rollout-2026-01-02T03-04-05-{uid(n)}{ending}"
    return root / project / "chats" / f"session-2026-01-02T03-04-{uid(n)[:8]}{ending}"


def session(agent, root, n, *texts, project="/home/dev/app"):
    """A plain session n that ran in `project`."""
    path = place(agent, root, n, project=project.split("/")[-1])
    head = codex_meta(n, project) if agent == "codex" else gemini_head(n)
    write(path, [head, *talk(agent, *texts)])
    if agent == "gemini":
        (path.parent.parent / ".project_root").write_text(project, encoding="utf-8")
    return path


def recorded(agent):
    return next((DATA / agent).rglob("*.jsonl"))


def once_in_order(text, *parts):
    assert {p: text.count(p) for p in parts} == dict.fromkeys(parts, 1)
    at = [text.index(p) for p in parts]
    assert at == sorted(at), list(zip(parts, at))


def zst(data):
    """A zstd file without a content size, as a streaming writer leaves it (RFC 8878, stored blocks)."""
    parts = [data[i:i + 60_000] for i in range(0, len(data), 60_000)]
    blocks = b"".join((len(p) << 3 | (i == len(parts) - 1)).to_bytes(3, "little") + p for i, p in enumerate(parts))
    return b"\x28\xb5\x2f\xfd\x00\x58" + blocks


# ------------------------------------------------------------- the recorded sessions


def test_a_recorded_codex_session_reads_in_full(start):
    s = start("codex", "--projects", DATA / "codex", "--db", ":memory:")
    sid = s.only()
    assert "01a2bec1-4ed9-7b40-8107-e11a829aa5fe" in sid and "/home/dev/shop" in s.sessions()[sid]
    text = s.history(sid)
    once_in_order(
        text, "Read the notes. RUNTOOL", "Chunk ID: 957dd0", "Reply 2:", "What is the port?", "Reply 3:",
        "Read the notes again. RUNTOOL", "Chunk ID: b45427", "Reply 12:", "And the owner?", "Reply 14:",
    )
    assert text.count("cat notes.txt; ls nope") == text.count("ls: nope: No such file") == 2
    assert text.index("cat notes.txt; ls nope") < text.index("Chunk ID: 957dd0")
    assert text.count("Checking the notes") == 6 and "gAAAA" not in text  # not the compactions' own reasoning
    for summary in ("Another language model", "Reply 9:", "Reply 11:", "Reply 13:"):
        assert summary not in text
    asked = s.asked(sid)
    assert all(q in asked for q in ("Read the notes. RUNTOOL", "What is the port?", "Read the notes again. RUNTOOL", "And the owner?"))
    assert not re.search("environment_context|Asia/Kolkata|skills_instructions|permissions instructions", asked)


def test_a_recorded_gemini_session_reads_in_full(start):
    s = start("gemini", "--projects", DATA / "gemini", "--db", ":memory:")
    sid = s.only()
    assert "5aea15a9" in sid and "/home/dev/shop" in s.sessions()[sid]
    text = s.history(sid)
    once_in_order(text, "Read the notes. RUNTOOL", "What is the port?", "/compress", "Reply 8:", "cache.py line.  RUNTOOL", "Reply 4:", "Who is the owner?", "USER: Thanks")
    # Two turns read the notes. Replies 5 and 6 were each given twice.
    for twice in ("file_path", "dir_path", "owner: storage team", "ENOENT", "Reply 5:", "Reply 6:"):
        assert text.count(twice) == 2, twice
    assert text.index("file_path") < text.index("owner: storage team") < text.index("Reply 5:")
    assert text.count("Checking the notes") == 2
    for summary in ("Reply 3:", "Got it. Thanks for the additional context!"):
        assert summary not in text
    asked = s.asked(sid)
    assert all(q in asked for q in ("Read the notes. RUNTOOL", "What is the port?", "Who is the owner?"))
    assert not re.search("session_context|This is the Gemini CLI|operating system", asked)


@both
def test_session_files_are_never_changed(start, tmp_path, agent):
    root = tmp_path / "sessions"
    shutil.copytree(DATA / agent, root)

    def tree():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) if p.is_file() else None for p in root.rglob("*")}

    before = tree()
    s = start(agent)
    s.history(s.only())
    s.asked(s.only())
    assert s.found("port") and s.close() == 0
    assert tree() == before


# ------------------------------------------------------------- what counts as a message


def codex_tools():
    return [
        codex_text("user", "Fix the naïve café parser"),
        item("function_call", name="exec_command", arguments='{"cmd": "firstcall"}', call_id="a"),
        item("function_call", name="view_file", arguments='{"path": "secondcall"}', call_id="b"),
        item("function_call_output", call_id="b", output=[{"type": "input_text", "text": "secondresult"}]),
        item("function_call_output", call_id="a", output="Process exited with code 1\nOutput:\nfirstresult: No such file"),
        item("custom_tool_call", name="apply_patch", input="*** Begin Patch\n+patchbody", call_id="c", status="completed"),
        item("custom_tool_call_output", call_id="c", output="patchresult"),
        item("local_shell_call", call_id="d", status="completed", action={"type": "exec", "command": ["bash", "-lc", "localcall"]}),
        item("function_call_output", call_id="d", output="localresult"),
        item("web_search_call", id="ws_1", status="completed", action={"type": "search", "query": "webquery"}),
        codex_text("assistant", "The parser is finished"),
    ]


CODEX_NOISE = [
    row("turn_context", cwd="/x", summary="noisetext"),
    row("world_state", full=True, state={"text": "noisetext"}),
    row("token_usage_record", text="noisetext"),
    row("event_msg", type="user_message", message="noisetext"),
    row("event_msg", type="agent_message", message="noisetext"),
    row("event_msg", type="item_completed", item={"type": "AgentMessage", "content": [{"type": "Text", "text": "noisetext"}]}),
]


def test_codex_tool_calls_and_outputs(start, tmp_path):
    rows = [codex_meta(1)] + [r for t in codex_tools() for r in (t, *CODEX_NOISE)]
    write(place("codex", tmp_path / "sessions", 1), rows)
    s = start("codex")
    sid = s.only()
    text = s.history(sid)
    for call, output in (("firstcall", "firstresult"), ("secondcall", "secondresult"), ("patchbody", "patchresult"), ("localcall", "localresult")):
        once_in_order(text, "naïve café", call, output, "parser is finished")
        assert s.found(call) == s.found(output) == {sid}
        assert output in s.tool("recall", session=sid, query=output)
    once_in_order(text, "localresult", "webquery", "parser is finished")
    for name in ("exec_command", "view_file", "apply_patch"):
        assert text.count(f"result of {name}") == 1
    assert s.found("webquery") == s.found("café") == {sid}
    assert "noisetext" not in text and not s.found("noisetext")


def test_an_older_codex_file_without_payloads(start, tmp_path):
    items = [r["payload"] for r in codex_tools()]
    old_output = {"type": "function_call_output", "call_id": "z", "output": json.dumps({"output": "oldresult", "metadata": {"exit_code": 1}})}
    head = {"id": uid(1), "timestamp": "2025-06-01T00:00:00.000Z", "instructions": None, "git": {}}
    call = {"type": "function_call", "name": "shell", "arguments": '{"command":["oldcall"]}', "call_id": "z"}
    write(place("codex", tmp_path / "sessions", 1), [head, {"record_type": "state"}, *items, call, old_output])
    s = start("codex")
    sid = s.only()
    assert uid(1) in sid
    once_in_order(s.history(sid), "naïve café", "firstcall", "firstresult", "patchresult", "parser is finished", "oldcall", "oldresult")


def gemini_tools():
    denied = gemini_call("c", "write_file", {"file_path": "thirdcall"}, "error", error="thirdresult: denied")
    return [
        gemini_row("u1", "user", "Fix the naïve café parser"),
        gemini_row("g1", "gemini", "", toolCalls=[gemini_call("a", "read_file", {"file_path": "firstcall"}, "scheduled")]),
        gemini_row("g1", "gemini", "I will look", toolCalls=[gemini_call("a", "read_file", {"file_path": "firstcall"}, output="firstresult"), denied]),
        gemini_row("r1", "user", [gemini_response("a", "read_file", output="firstresult"), denied["result"][0]]),
        # This call's own row never got its result.
        gemini_row("g2", "gemini", "", toolCalls=[gemini_call("b", "grep", {"pattern": "secondcall"}, "executing")]),
        gemini_row("r2", "user", [gemini_response("b", "grep", output="secondresult")]),
        gemini_row("g3", "gemini", "The parser is finished"),
    ]


def test_gemini_tool_calls_and_outputs(start, tmp_path):
    write(place("gemini", tmp_path / "sessions", 1), [gemini_head(1)] + [r for t in gemini_tools() for r in (t, SAVED)])
    s = start("gemini")
    sid = s.only()
    text = s.history(sid)
    once_in_order(text, "naïve café", "I will look", "firstcall", "firstresult", "secondcall", "secondresult", "parser is finished")
    once_in_order(text, "I will look", "thirdcall", "thirdresult: denied", "secondcall")
    for name in ("read_file", "write_file", "grep"):
        assert text.count(f"result of {name}") == 1
    for word in ("firstcall", "firstresult", "secondresult", "thirdresult", "café"):
        assert s.found(word) == {sid}
        assert word in s.tool("recall", session=sid, query=word)


def test_an_older_gemini_json_session(start, tmp_path):
    messages = [
        gemini_row("u1", "user", "x") | {"content": "Look at jsonstart"},
        gemini_row("g1", "gemini", "I looked", toolCalls=[gemini_call("a", "read_file", {"file_path": "jsoncall"}, output="jsonresult")]),
        gemini_row("u2", "user", "Now jsonend"),
    ]
    path = place("gemini", tmp_path / "sessions", 1, ".json")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"sessionId": uid(1), "projectHash": "ab12", "messages": messages}, indent=2), encoding="utf-8")
    s = start("gemini")
    sid = s.only()
    parts = ("jsonstart", "I looked", "jsoncall", "jsonresult", "jsonend")
    once_in_order(s.history(sid), *parts)
    # Resuming it writes the same name with .jsonl. The .json file stays and is no longer the one to read.
    write(path.with_suffix(".jsonl"), [gemini_head(1), *messages, *talk("gemini", "Go on after resume")])
    once_in_order(s.history(s.only()), *parts, "after resume")
    path.write_text(path.read_text(encoding="utf-8").replace("jsonstart", "stalestart"), encoding="utf-8")
    assert not s.found("stalestart")
    fresh = start("gemini", db="fresh.db")
    once_in_order(fresh.history(fresh.only()), *parts, "after resume")


@both
def test_a_message_said_twice_is_two_messages(start, tmp_path, agent):
    session(agent, tmp_path / "sessions", 1, "Go on please", "Same answer", "Go on please", "Same answer")
    s = start(agent)
    text = s.history(s.only())
    assert text.count("Go on please") == text.count("Same answer") == 2


@pytest.mark.parametrize("agent,injected", [
    ("codex", codex_text("developer", "injectedtext to obey")),
    ("codex", codex_text("user", "<environment_context>\n  <cwd>/injectedtext</cwd>\n</environment_context>")),
    ("gemini", gemini_row("c1", "user", "<session_context>\ninjectedtext\n</session_context>")),
])
def test_injected_text_is_not_something_the_user_asked(start, tmp_path, agent, injected):
    question = "Why does <environment_context> or <session_context> show up here?"
    head = codex_meta(1) if agent == "codex" else gemini_head(1)
    write(place(agent, tmp_path / "sessions", 1), [head, injected, *talk(agent, question, "It is added by the app")])
    s = start(agent)
    asked = s.asked(s.only())
    assert "injectedtext" not in asked and "show up here?" in asked


AGENTS_MD = "# AGENTS.md instructions for /home/dev/app\n\n<INSTRUCTIONS>\ninjectedtext\n</INSTRUCTIONS>"


def marked(*parts):
    """A Codex user message whose metadata says where each part came from."""
    content = [{"type": "input_text", "text": text} for text, _ in parts]
    return item("message", role="user", content=content, internal_chat_message_metadata_passthrough={"content_item_kinds": [kind for _, kind in parts]})


@pytest.mark.parametrize("rows", [
    [marked((AGENTS_MD, "agents_md.instructions")), marked(("Update AGENTS.md please", "user.text"))],
    [marked((AGENTS_MD, "agents_md.instructions"), ("Update AGENTS.md please", "user.text"))],
    [codex_text("user", AGENTS_MD), codex_text("user", "Update AGENTS.md please")],
], ids=["marked", "marked in one message", "older file"])
def test_codex_agents_md_is_not_something_the_user_asked(start, tmp_path, rows):
    write(place("codex", tmp_path / "sessions", 1), [codex_meta(1), *rows, codex_text("assistant", "Updated")])
    s = start("codex")
    asked = s.asked(s.only())
    assert "Update AGENTS.md please" in asked
    assert "injectedtext" not in asked and "AGENTS.md instructions for" not in asked


def test_codex_text_marked_as_the_users_is_the_users(start, tmp_path):
    pasted = marked(("# AGENTS.md instructions for /home/dev/app\n\nIs this heading right?", "user.text"))
    write(place("codex", tmp_path / "sessions", 1), [codex_meta(1), pasted, codex_text("assistant", "It is")])
    s = start("codex")
    assert "AGENTS.md instructions for /home/dev/app" in s.asked(s.only())


def test_codex_reasoning_summaries_are_readable(start, tmp_path):
    def reasoning(*texts):
        return item("reasoning", summary=[{"type": "summary_text", "text": t} for t in texts], content=None, encrypted_content="gAAAAsecret")

    ask, reply = talk("codex", "Look at it", "Looked at it")
    root = tmp_path / "sessions"
    write(place("codex", root, 1), [codex_meta(1), ask, reasoning("firstthought", "secondthought"), reasoning(), reply])
    write(place("codex", root, 2), [codex_meta(2), ask, reasoning(), reply])
    write(place("codex", root, 3), [codex_meta(3), ask, reply])
    s = start("codex")
    by_n = {n: s.history(sid) for sid in s.sessions() for n in (1, 2, 3) if uid(n) in sid}
    once_in_order(by_n[1], "Look at it", "firstthought", "secondthought", "Looked at it")
    assert by_n[2] == by_n[3]
    assert "gAAAA" not in "".join(by_n.values()) and not s.found("gAAAAsecret")


def test_gemini_thoughts_are_readable(start, tmp_path):
    thoughts = [{"subject": "firstsubject", "description": "firstthought"}, {"subject": "", "description": "secondthought"}]
    asking = gemini_row("g1", "gemini", "", thoughts=thoughts)
    done = gemini_row("g1", "gemini", "Looked at it", thoughts=thoughts)
    write(place("gemini", tmp_path / "sessions", 1), [gemini_head(1), gemini_row("u1", "user", "Look at it"), SAVED, asking, SAVED, done, SAVED])
    s = start("gemini")
    once_in_order(s.history(s.only()), "Look at it", "firstsubject", "firstthought", "secondthought", "Looked at it")


def test_gemini_files_are_named_and_their_bytes_left_out(start, tmp_path):
    data = "iVBORw0KGgo" + "QUJD" * 500
    write(place("gemini", tmp_path / "sessions", 1), [
        gemini_head(1), gemini_row("u1", "user", [{"text": "What is on this picture?"}, {"inlineData": {"mimeType": "image/png", "data": data}}]), SAVED,
        *talk("gemini", "A cat"),
        gemini_row("u2", "user", [{"fileData": {"mimeType": "application/pdf", "fileUri": "gs://bucket/plan.pdf"}}]), SAVED,
        gemini_row("u3", "user", [{"fileData": {"fileUri": "gs://bucket/untyped"}}]), SAVED,
        gemini_row("u4", "user", [{"inlineData": {"mimeType": "audio/wav", "data": data}}]), SAVED,
    ])
    s = start("gemini")
    text = s.history(s.only())
    once_in_order(text, "What is on this picture?", "image/png", "A cat", "application/pdf", "gs://bucket/untyped", "audio/wav")
    assert "gs://bucket/plan.pdf" in text and "iVBORw0KGgo" not in text and not s.found(data)
    assert s.close() == 0
    assert not any(b"iVBORw0KGgo" in p.read_bytes() for p in tmp_path.glob("index.db*"))


@pytest.mark.parametrize("carrier", ["set", "head"])
def test_gemini_rows_that_carry_whole_messages(start, tmp_path, carrier):
    first = [gemini_row("u1", "user", "askstart then asktail"), gemini_row("g1", "gemini", "saystart then saytail")]
    seen_again = [gemini_row("u1", "user", "askstart cut"), gemini_row("g1", "gemini", "saystart cut")]
    new = [gemini_row("u2", "user", "carriedquestion"), gemini_row("g2", "gemini", "carriedanswer")]
    if carrier == "set":
        rows = [gemini_head(1), *first, SAVED, {"$set": {"messages": [*seen_again, *new]}}]
    else:  # a head row can come again when the session is resumed
        rows = [gemini_head(1, messages=first), gemini_head(1, messages=[*seen_again, *new])]
    write(place("gemini", tmp_path / "sessions", 1), [*rows, *talk("gemini", "Newest question")])
    s = start("gemini")
    once_in_order(s.history(s.only()), "askstart", "asktail", "saystart", "saytail", "carriedquestion", "carriedanswer", "Newest question")
    assert s.found("carriedanswer") and s.found("asktail")


@pytest.mark.parametrize("place_of", ["toolCalls", "user row"])
@pytest.mark.parametrize("response,shown", [("wordresult", "wordresult"), (None, ""), ({"note": "wordresult"}, "wordresult"), ({}, "")])
def test_gemini_tool_results_of_any_shape(start, tmp_path, place_of, response, shown):
    result = [{"functionResponse": {"id": "a", "name": "grep", "response": response}}]
    call = gemini_call("a", "grep", {"pattern": "callword"})
    rows = [gemini_row("g1", "gemini", "", toolCalls=[{**call, "result": result} if place_of == "toolCalls" else call]), SAVED]
    if place_of == "user row":
        rows += [gemini_row("r1", "user", result), SAVED]
    write(place("gemini", tmp_path / "sessions", 1), [gemini_head(1), *talk("gemini", "Start"), *rows, *talk("gemini", "Finish")])
    s = start("gemini")
    once_in_order(s.history(s.only()), "Start", "callword", *[shown] * bool(shown), "Finish")
    assert s.found("callword") and (not shown or s.found(shown))


def test_a_gemini_result_that_is_a_plain_string(start, tmp_path):
    call = {**gemini_call("a", "grep", {"pattern": "callword"}), "result": "wordresult"}
    write(place("gemini", tmp_path / "sessions", 1), [gemini_head(1), gemini_row("g1", "gemini", "", toolCalls=[call]), SAVED])
    s = start("gemini")
    once_in_order(s.history(s.only()), "callword", "wordresult")


@pytest.mark.parametrize("ending", [".jsonl", ".json"])
def test_gemini_notices_and_empty_result_parts_add_nothing(start, tmp_path, ending):
    def rows(notices, *extra):
        done = gemini_call("a", "grep", {"pattern": "callword"}, output="wordresult")
        done["result"] += extra
        said = [
            gemini_row("u1", "user", "First question"), gemini_row("g1", "gemini", "", toolCalls=[done]),
            gemini_row("r1", "user", [*extra, *done["result"]]), gemini_row("g2", "gemini", "First answer"), gemini_row("u2", "user", "Second question"),
        ]
        return [r for i, m in enumerate(said) for r in (m, *[gemini_row(f"{kind}{i}", kind, "noticeword") for kind in notices])]

    root = tmp_path / "sessions"
    for n, messages in ((1, rows(())), (2, rows(("info", "warning", "error"), {"videoMetadata": {"fps": 1}}))):
        path = place("gemini", root, n, ending)
        if ending == ".json":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({**gemini_head(n), "messages": messages}), encoding="utf-8")
        else:
            write(path, [gemini_head(n), *[r for m in messages for r in (m, SAVED)]])
    s = start("gemini")
    plain, noisy = sorted(s.sessions())
    text = s.history(noisy)
    once_in_order(text, "First question", "callword", "wordresult", "First answer", "Second question")
    assert text == s.history(plain) and not s.found("noticeword")  # the same messages, and as many


def test_a_gemini_call_that_is_only_in_the_content(start, tmp_path):
    def part(id, word):
        return {"functionCall": {"id": id, "name": "grep", "args": {"pattern": word}}}

    write(place("gemini", tmp_path / "sessions", 1), [
        gemini_head(1), gemini_row("g1", "gemini", [{"text": "I will look"}, part("a", "onlycontent")]), SAVED,
        gemini_row("r1", "user", [gemini_response("a", "grep", output="firstresult")]), SAVED,
        gemini_row("g2", "gemini", [part("b", "bothplaces")], toolCalls=[gemini_call("b", "grep", {"pattern": "bothplaces"}, output="secondresult")]), SAVED,
    ])
    s = start("gemini")
    text = s.history(s.only())
    once_in_order(text, "I will look", "onlycontent", "firstresult", "bothplaces", "secondresult")
    assert text.count("call grep") == text.count("result of grep") == 2


# ------------------------------------------------------------- compactions, rewinds and edits


@pytest.mark.parametrize("kept", [None, []], ids=["no replacement", "replacement"])
def test_a_codex_compaction_and_rollback_hide_nothing(start, tmp_path, kept):
    again = codex_text("user", "Keep this question")
    compacted = row("compacted", message="summarytext of it all")
    if kept is not None:
        compacted["payload"]["replacement_history"] = [again["payload"], codex_text("user", "summarytext of it all")["payload"]]
    write(place("codex", tmp_path / "sessions", 1), [
        codex_meta(1), *talk("codex", "Oldest question", "Oldest answer"), again, codex_text("assistant", "Kept answer"),
        compacted, *talk("codex", "Undone question", "Undone answer"), row("event_msg", type="thread_rolled_back", num_turns=1),
        *talk("codex", "Newest question", "Newest answer"),
    ])
    s = start("codex")
    text = s.history(s.only())
    once_in_order(text, "Oldest question", "Oldest answer", "Keep this question", "Kept answer", "Undone question", "Undone answer", "Newest question", "Newest answer")
    assert "summarytext" not in text


@pytest.mark.parametrize("message,stays", [("What was done so far:\nlastreply of it", False), ("Another text", True), ("", True)])
def test_an_older_codex_compaction_without_metadata(start, tmp_path, message, stays):
    write(place("codex", tmp_path / "sessions", 1), [
        codex_meta(1), *talk("codex", "Oldest question", "Oldest answer", "Second question", "lastreply of it"),
        row("compacted", message=message), *talk("codex", "Newest question", "Newest answer"),
    ])
    s = start("codex")
    text = s.history(s.only())
    once_in_order(text, "Oldest question", "Oldest answer", "Second question", *["lastreply of it"] * stays, "Newest question", "Newest answer")
    assert stays or "lastreply" not in text and "What was done so far" not in text


def gemini_compacted():
    """As recorded: the summary, an answer to it and the kept messages under new ids, then the old ids removed."""
    long = "keptresult " + "z" * 500 + " longtail"
    call = {"functionCall": {"id": "k", "name": "read_file", "args": {"file_path": "keptcall"}}}
    return [
        gemini_head(1), *talk("gemini", "Oldest question", "Oldest answer"),
        gemini_row("u2", "user", "Keep this question"), SAVED,
        gemini_row("g2", "gemini", "", toolCalls=[gemini_call("k", "read_file", {"file_path": "keptcall"}, output=long)]), SAVED,
        gemini_row("r2", "user", [gemini_response("k", "read_file", output=long)]), SAVED,
        gemini_row("g3", "gemini", "Kept answer"), SAVED,
        {"$set": {"sessionId": uid(1)}},
        gemini_row("n1", "user", "summarytext of it all"),
        gemini_row("n2", "gemini", [{"text": "Got it. Thanks for the additional context!"}]),
        gemini_row("n3", "user", "Keep this question"),
        gemini_row("n4", "gemini", [call]),
        gemini_row("n5", "user", [gemini_response("k", "read_file", output="keptresult cut")]),
        gemini_row("n6", "gemini", [{"text": "Kept answer"}]),
        {"$patch": {"removeIds": ["Oldest question-0", "Oldest answer-1", "u2", "g2", "r2", "g3"]}}, SAVED,
        *talk("gemini", "Newest question", "Newest answer"),
    ]


def test_a_gemini_compaction_hides_nothing(start, tmp_path):
    write(place("gemini", tmp_path / "sessions", 1), gemini_compacted())
    s = start("gemini")
    text = s.history(s.only())
    once_in_order(text, "Oldest question", "Oldest answer", "Keep this question", "keptcall", "keptresult", "longtail", "Kept answer", "Newest question", "Newest answer")
    assert "summarytext" not in text and "Got it. Thanks" not in text


def test_a_gemini_rewind_keeps_what_was_taken_back(start, tmp_path):
    write(place("gemini", tmp_path / "sessions", 1), [
        gemini_head(1), *talk("gemini", "First question", "First answer"),
        gemini_row("back", "user", "Undone question"), SAVED, gemini_row("g9", "gemini", "Undone answer"), SAVED,
        {"$rewindTo": "back"}, *talk("gemini", "Better question", "Better answer"),
    ])
    s = start("gemini")
    once_in_order(s.history(s.only()), "First question", "First answer", "Undone question", "Undone answer", "Better question", "Better answer")
    assert s.found("Undone")


def test_a_gemini_patch_does_not_shorten_what_was_there(start, tmp_path):
    long = gemini_call("a", "read_file", {"file_path": "x.py"}, output="toolstart then tooltail")
    short = {"id": "a", "result": [gemini_response("a", "read_file", output="toolstart cut")]}
    write(place("gemini", tmp_path / "sessions", 1), [
        gemini_head(1), gemini_row("u1", "user", "askstart then asktail"), SAVED, gemini_row("g1", "gemini", "", toolCalls=[long]), SAVED,
        gemini_row("g2", "gemini", "saystart then saytail"), SAVED,
        {"$patch": {"updates": [
            {"id": "u1", "content": [{"text": "askstart cut"}]}, {"id": "g1", "toolCalls": [short]},
            {"id": "g2", "content": [{"text": "saystart cut"}]}, {"id": "unknown", "content": [{"text": "x"}]},
        ]}}, SAVED,
    ])
    s = start("gemini")
    once_in_order(s.history(s.only()), "askstart", "asktail", "toolstart", "tooltail", "saystart", "saytail")
    assert s.found("tooltail") and s.found("saytail") and s.found("asktail")


# ------------------------------------------------------------- which sessions there are


def test_codex_sub_agent_sessions_are_left_out(start, tmp_path):
    root = tmp_path / "sessions"
    metas = [
        dict(parent_thread_id=uid(9)), dict(source={"subagent": "review"}), dict(source={"subagent": {"thread_spawn": {"depth": 1}}}),
        dict(parent_thread_id=None), dict(source={"custom": "x"}), dict(forked_from_id=uid(9)),
    ]
    for n, more in enumerate(metas):
        write(place("codex", root, n), [codex_meta(n, **more), *talk("codex", "Look at sharedword")])
    s = start("codex")
    assert sorted(next(n for n in range(6) if uid(n) in sid) for sid in s.sessions()) == [3, 4, 5]
    assert s.found("sharedword") == set(s.sessions())


def test_gemini_sub_agent_sessions_are_left_out(start, tmp_path):
    root = tmp_path / "sessions"
    session("gemini", root, 1, "Look at sharedword")
    rows = [gemini_head(2, kind="subagent"), *talk("gemini", "Look at sharedword")]
    write(place("gemini", root, 1).parent / uid(1) / "session-2026-01-02T03-05-abcd.jsonl", rows)
    write(place("gemini", root, 2), rows)
    place("gemini", root, 3, ".json").write_text(json.dumps({**rows[0], "messages": rows[1:2]}), encoding="utf-8")
    s = start("gemini")
    assert s.found("sharedword") == {s.only()} and uid(1)[:8] in s.only()


@both
def test_list_and_project_filter(start, tmp_path, agent):
    root = tmp_path / "sessions"
    session(agent, root, 1, "sharedword one", "ok", "more", project="/home/dev/shop")
    session(agent, root, 2, "sharedword two", project="/home/dev/blog")
    for n, project, day in ((1, "shop", 5), (2, "blog", 9)):
        when = time.mktime((2026, 3, day, 12, 0, 0, 0, 0, -1))
        os.utime(place(agent, root, n, project=project), (when, when))
    s = start(agent)
    blog, shop = listed = s.sessions()  # the newest first
    assert uid(1)[:8] in shop and uid(2)[:8] in blog
    assert "/home/dev/shop" in listed[shop] and "3 messages" in listed[shop] and "2026-03-05" in listed[shop]
    assert "/home/dev/blog" in listed[blog] and "2026-03-09" in listed[blog]
    assert list(s.sessions(project="dev/SHOP")) == [shop] and s.found("sharedword", project="dev/SHOP") == {shop}
    assert s.found("sharedword") == {shop, blog}
    assert not s.sessions(project="nowhere") and not s.found("sharedword", project="nowhere")
    assert "sharedword one" in s.tool("recall", session=shop, ref="t1") and "sharedword two" in s.asked(blog)


def test_gemini_project_folder_names(start, tmp_path):
    root = tmp_path / "sessions"
    for n, folder in ((1, "noroot"), (2, "alpha"), (3, "beta")):
        # The same file name in every project: these are still different sessions.
        write(place("gemini", root, 7, project=folder), [gemini_head(n), *talk("gemini", f"question{n}")])
    (root / "alpha" / ".project_root").write_text("/home/dev/one\n", encoding="utf-8")
    (root / "beta" / ".project_root").mkdir()
    s = start("gemini")
    assert len(s.sessions()) == 3
    for n, name in ((1, "noroot"), (2, "/home/dev/one"), (3, "beta")):
        (sid, line), = s.sessions(project=name).items()
        assert name in line and s.found(f"question{n}") == {sid} and f"question{n}" in s.history(sid)


NO_ZSTD = "sys.modules['zstandard'] = sys.modules['compression.zstd'] = None"


def test_a_compressed_codex_session_without_zstd_support(start, tmp_path):
    root = tmp_path / "sessions"
    session("codex", root, 1, "Look at plainword")
    plain = session("codex", root, 2, "Look at packedword")
    packed = place("codex", root, 2, ".jsonl.zst")
    packed.write_bytes(zst(plain.read_bytes()))
    plain.unlink()
    s = start("codex", prelude=NO_ZSTD)
    assert uid(1) in s.only() and s.found("plainword") and not s.found("packedword")
    assert packed.name in s.err() or "zst" in s.err().lower()
    assert s.close() == 0


def test_a_codex_session_kept_both_plain_and_compressed(start, tmp_path):
    session("codex", tmp_path / "sessions", 1, "Look at plainword")
    place("codex", tmp_path / "sessions", 1, ".jsonl.zst").write_bytes(b"\x28\xb5\x2f\xfdnot really")
    s = start("codex")
    assert s.found("plainword") == {s.only()} and s.err() == ""


def has_zstd():
    return sys.version_info >= (3, 14) and importlib.util.find_spec("compression.zstd") or importlib.util.find_spec("zstandard")


@pytest.mark.skipif(not has_zstd(), reason="needs Python 3.14 or zstandard")
def test_a_compressed_codex_session(start, tmp_path):
    root = tmp_path / "sessions"
    session("codex", root, 1, "Look at plainword")
    plain = session("codex", root, 2, "Look at packedword", "x" * 200_000, "Then the packedend")
    data = zst(plain.read_bytes())
    plain.unlink()
    place("codex", root, 2, ".jsonl.zst").write_bytes(data)
    place("codex", root, 3, ".jsonl.zst").write_bytes(b"\x28\xb5\x2f\xfdnot really")
    before = start("codex", prelude=NO_ZSTD)
    assert not before.found("packedword") and before.close() == 0
    s = start("codex")  # once zstd is there, the same index takes in what was left out
    (sid,) = s.found("packedword")
    assert uid(2) in sid
    once_in_order(s.history(sid), "packedword", "packedend")
    assert s.found("plainword")


def test_projects_reads_only_that_codex_folder(start, tmp_path):
    session("codex", tmp_path / "sessions", 1, "Look at insideword")
    session("codex", tmp_path / "archived_sessions", 2, "Look at outsideword")
    s = start("codex")
    assert s.found("insideword") == {s.only()} and not s.found("outsideword")


def test_a_codex_session_archived_later_is_still_one(start, tmp_path):
    home = tmp_path / "home" / ".codex"
    path = session("codex", home / "sessions", 1, "Look at movedword")
    s = start("codex", "--db", tmp_path / "index.db")
    assert s.found("movedword") == {s.only()}
    (home / "archived_sessions").mkdir()
    path.rename(home / "archived_sessions" / path.name)
    assert s.found("movedword") == {s.only()}
    assert "movedword" in s.history(s.only())


# ------------------------------------------------------------- where things are


@both
@pytest.mark.parametrize("where", [None, "", "elsewhere"])
def test_default_folders_and_index(start, tmp_path, agent, where):
    home, var = tmp_path / "home", HOME_VAR[agent]
    env = {} if where is None else {var: str(tmp_path / where) if where else ""}
    env.update(FLASHFOLD_DB=str(tmp_path / "claude.db"), FLASHFOLD_CLAUDE_PROJECTS=str(tmp_path / "claude"))

    def folders(base):
        return (base / "sessions", base / "archived_sessions") if agent == "codex" else (base / "tmp",)

    default = home / f".{agent}"
    used = default if not where else tmp_path / where / (".gemini" if agent == "gemini" else "")
    if used != default:
        session(agent, folders(default)[0], 1, "wronghome")
    session(agent, folders(used)[0], 2, "righthome")
    if agent == "codex":
        flat = folders(used)[1] / place("codex", tmp_path, 3).name
        write(flat, [codex_meta(3), *talk("codex", "archivedword")])
    s = start(agent, "--db", tmp_path / "given.db", env=env)
    assert s.found("righthome") and not s.found("wronghome")
    assert agent == "gemini" or s.found("archivedword")
    assert (tmp_path / "given.db").is_file() and not (home / ".cache").exists()

    for extra, cache in (({}, home / ".cache"), ({"XDG_CACHE_HOME": str(tmp_path / "xdg")}, tmp_path / "xdg")):
        s = start(agent, "--projects", folders(used)[0], env={**env, **extra})
        assert s.found("righthome")
        db = cache / "flashfold" / f"{agent}.db"
        assert db.is_file()
        if os.name == "posix":
            assert db.stat().st_mode & 0o077 == 0 and db.parent.stat().st_mode & 0o077 == 0
    assert not (tmp_path / "claude.db").exists()


@both
def test_the_right_app_is_named(start, tmp_path, agent):
    s = start(agent)  # there is no sessions folder
    hello, tools = s.ask("initialize", protocolVersion="2025-06-18"), s.ask("tools/list")["tools"]
    assert {t["name"] for t in tools} == {"search_sessions", "list_sessions", "session_digest", "recall"}
    about = {t["name"]: t["description"] for t in tools}
    nothing = s.tool("list_sessions")
    for text in (hello["instructions"], about["search_sessions"], about["list_sessions"], nothing):
        assert APP[agent] in text
    assert "Claude" not in json.dumps([hello, tools, nothing, s.tool("search_sessions", query="x"), s.tool("recall", session="nope", ref="t1")])
    assert "compact" in hello["instructions"].lower()
    assert s.close() == 0


def test_an_unknown_agent_is_a_usage_error(start):
    s = start("nope")
    assert s.close() == 2 and all(a in s.err() for a in ("claude", *AGENTS))


def test_claude_is_the_default_and_unchanged(tmp_path):
    root = tmp_path / "claude"
    rows = [{"type": r, "sessionId": "s", "message": {"role": r, "content": f"{r} claudeword"}} for r in ("user", "assistant")]
    write(root / "-home-dev-shop" / "one.jsonl", rows)
    env = {"FLASHFOLD_CLAUDE_PROJECTS": str(root), "CODEX_HOME": str(tmp_path / "x"), "GEMINI_CLI_HOME": str(tmp_path / "x")}
    answers = []
    for i, args in enumerate([(), ("--agent", "claude")]):
        home = tmp_path / f"home{i}"
        s = Server(home, tmp_path / f"err{i}.txt", args, env, "")
        hello = s.ask("initialize")
        answers.append([hello, s.ask("tools/list"), s.tool("list_sessions"), s.tool("search_sessions", query="claudeword"), s.history("-home-dev-shop/one")])
        answers[-1].append(s.tool("list_sessions", project="nowhere"))
        assert s.close() == 0 and (home / ".cache" / "flashfold" / "claude-code.db").is_file()
        assert hello["instructions"] == "Search and read past Claude Code sessions on this machine."
        assert re.fullmatch(r"- -home-dev-shop/one  \(2 messages, last changed [\d-]+ [\d:]+\)", answers[-1][2])
        assert answers[-1][-1].startswith("No Claude Code sessions found")
    assert answers[0] == answers[1]


# ------------------------------------------------------------- live sessions

SHOW_READS = """
import os
def note(event, a):
    if event == "open" and not isinstance(a[0], int) and a[0] is not None:
        name = os.path.basename(os.fsdecode(a[0]))
        if name.startswith(("rollout-", "session-")):
            os.write(2, ("read " + name + "\\n").encode())
sys.addaudithook(note)
"""


@both
def test_only_changed_files_are_read_again(start, tmp_path, agent):
    root = tmp_path / "sessions"
    still, live = session(agent, root, 1, "stillword"), session(agent, root, 2, "liveword")
    s = start(agent, prelude=SHOW_READS)

    def reads():
        return {p: s.err().count(f"read {p.name}\n") for p in (still, live)}

    assert s.found("stillword") and s.found("liveword")
    first = reads()
    assert min(first.values()) > 0
    s.history(list(s.sessions())[0])
    assert reads() == first
    write(live, talk(agent, "grownword"), "a")
    assert s.found("grownword") == s.found("liveword") and len(s.sessions()) == 2
    assert reads()[still] == first[still] and reads()[live] > first[live]
    s.close()
    s = start(agent, prelude=SHOW_READS)  # nor by the next server on the same index
    assert s.found("grownword") and s.found("stillword") and not any(reads().values())


def late_result():
    """A tool that finishes, and a text that changes, after the next messages are written: changes in the middle."""
    done = gemini_row("g1", "gemini", "", toolCalls=[gemini_call("a", "read_file", {"file_path": "x"}, output="lateresult")])
    waiting = gemini_row("g1", "gemini", "", toolCalls=[gemini_call("a", "read_file", {"file_path": "x"}, "executing")])
    early, latest = (gemini_row("g0", "gemini", text) for text in ("earlyform", "latestform"))
    return [gemini_head(1), gemini_row("u1", "user", "Start"), early, waiting, *talk("gemini", "Meanwhile", "Sure"), done, SAVED, latest, SAVED]


@pytest.mark.parametrize("agent,rows", [
    ("codex", None), ("gemini", None), ("gemini", gemini_compacted), ("gemini", late_result),
], ids=["codex", "gemini", "gemini compaction", "gemini late result"])
def test_a_session_read_as_it_grows_ends_up_the_same(start, tmp_path, agent, rows):
    lines = [json.dumps(r) for r in rows()] if rows else recorded(agent).read_text(encoding="utf-8").splitlines()
    path = place(agent, tmp_path / "sessions", 1)
    path.parent.mkdir(parents=True)
    s = start(agent)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(line + "\n")
            f.flush()
            s.tool("list_sessions")
    fresh = start(agent, db="fresh.db")
    want = fresh.history(fresh.only())
    assert s.history(s.only()) == want
    if rows is late_result:
        once_in_order(want, "Start", "latestform", "lateresult", "Meanwhile")
        assert "earlyform" not in want and s.found("lateresult") and s.found("latestform")


@both
def test_a_half_written_last_line(start, tmp_path, agent):
    path = session(agent, tmp_path / "sessions", 1, "firstword")
    line = json.dumps(talk(agent, "halfword then restword")[0])
    s = start(agent)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line[:-20])
        f.flush()
        assert s.found("firstword")
        f.write(line[-20:] + "\n")
    once_in_order(s.history(s.only()), "firstword", "halfword then restword")


# ------------------------------------------------------------- damaged files


def spoil(o, wrong):
    """Copies of a row, each with one value replaced."""
    for k in list(o) if isinstance(o, dict) else range(len(o)) if isinstance(o, list) else ():
        yield {**o, k: wrong} if isinstance(o, dict) else [*o[:k], wrong, *o[k + 1:]]
        for inner in spoil(o[k], wrong):
            c = copy.copy(o)
            c[k] = inner
            yield c


WRONG = [None, True, -1.5, 10**30, "\ud83d half", "", [], {}, [None], {"a": [1]}]


@both
def test_odd_types_in_any_field(start, tmp_path, agent):
    if agent == "codex":
        head, rows = codex_meta(1), [codex_meta(1), *codex_tools(), *CODEX_NOISE, row("compacted", message="x", replacement_history=[{}])]
    else:
        patch = {"$patch": {"updates": [{"id": "g1", "content": [{"text": "x"}], "toolCalls": [{"id": "a", "result": []}]}], "removeIds": ["u1"]}}
        head, rows = gemini_head(1), [*gemini_tools(), SAVED, patch, {"$rewindTo": "g1"}]
    odd = [json.loads(json.dumps(bad)) for wrong in WRONG for r in rows for bad in spoil(r, wrong)]
    gap = [] if agent == "codex" else [SAVED]
    root = tmp_path / "sessions"
    write(place(agent, root, 1), [head, *talk(agent, "healthystart"), *odd, *gap, *talk(agent, "healthyend")])
    for n, wrong in enumerate(WRONG, 10):  # and in the first row, which says what the session is
        bad = codex_meta(n, cwd=wrong) if agent == "codex" else gemini_head(n, sessionId=wrong, kind=wrong)
        write(place(agent, root, n), [bad, *talk(agent, "oddhead")])
    session(agent, root, 99, "otherword", project="/home/dev/zoo")
    s = start(agent)
    (sid,), (other,) = s.found("healthyend"), s.found("otherword")
    assert s.found("healthystart") == {sid} and "healthyend" in s.tool("recall", session=sid, query="healthyend")
    assert s.asked(sid) and {sid, other} <= set(s.sessions()) and s.sessions(project="zoo")
    assert "otherword" in s.history(other)
    assert s.close() == 0


@both
def test_broken_lines_and_files(start, tmp_path, agent):
    root = tmp_path / "sessions"
    path = session(agent, root, 1, "beforeword")
    junk = [b"", b"   ", b"{", b"not json", b"null", b"[]", b"5", b'"text"', b"\xff\xfe\x00\x80", b'{"type":' * 20_000, b"[" * 200_000]
    good = [json.dumps(r).encode() for r in talk(agent, "afterword")]
    path.write_bytes(path.read_bytes() + b"\n".join([*junk, *good, *junk]))  # and no line end
    for n, data in enumerate([b"", b"\n\n", bytes(range(256)), b"{}", b"[]\n"], 2):
        place(agent, root, n).write_bytes(data)
    place(agent, root, 20).mkdir()
    (root / "stray.txt").write_text("x", encoding="utf-8")
    if agent == "gemini":
        whole = [b"", b"{", b"[]", b"null", b'{"messages": 5}', b'{"messages": [null, 5, [], {"type": "user"}]}', b"\xff\xfe", b"[" * 200_000]
        for n, data in enumerate(whole, 30):
            place(agent, root, n, ".json").write_bytes(data)
        (root / "empty").mkdir()
        (root / "file").mkdir()
        (root / "file" / "chats").write_text("x", encoding="utf-8")
    session(agent, root, 99, "otherword", project="/home/dev/zoo")
    s = start(agent)
    (sid,), (other,) = s.found("beforeword"), s.found("otherword")
    once_in_order(s.history(sid), "beforeword", "afterword")
    assert "otherword" in s.history(other)
    assert s.close() == 0

"""The store, the MCP server and the command line, run as real processes on the files and requests they meet in use."""
import json
import os
import re
import stat
import subprocess
import sys

import pytest

from conftest import agent_history
from flashfold import Store, load_archive
from test_robustness import ENV, LONE, body

POSIX = pytest.mark.skipif(os.name != "posix", reason="needs POSIX")


def flashfold(*args, stdin=b"", **kw):
    r = subprocess.run([sys.executable, "-m", "flashfold", *map(str, args)], input=stdin, env=ENV, capture_output=True, timeout=30, **kw)
    r.out, r.err = r.stdout.decode("utf-8"), r.stderr.decode("utf-8")
    return r


def transcript(path, messages):
    """Messages as a Claude Code session file, written the way Claude Code does: one JSON object a line."""
    rows = [{"type": m["role"], "sessionId": "s", "uuid": f"u{i}", "message": m} for i, m in enumerate(messages) if m["role"] != "system"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def talk(*texts):
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": t if i % 2 == 0 else [{"type": "text", "text": t}]} for i, t in enumerate(texts)]


def tool(name, **arguments):
    return {"method": "tools/call", "params": {"name": name, "arguments": arguments}}


def mcp(tmp_path, *requests):
    """Send every request to one server process and return the replies by id. A bytes request is sent as it is."""
    lines = [r if isinstance(r, bytes) else json.dumps({"jsonrpc": "2.0", "id": i, **r}).encode() for i, r in enumerate(requests)]
    r = flashfold("mcp", "--projects", tmp_path / "projects", "--db", tmp_path / "index.db", stdin=b"\n".join(lines) + b"\n")
    assert r.returncode == 0, r.err[-600:]
    replies = [json.loads(x) for x in r.out.split("\n") if x]
    assert all(x["jsonrpc"] == "2.0" and ("result" in x) != ("error" in x) for x in replies)
    return {x["id"]: x for x in replies}


def answer(reply):
    assert "result" in reply and not reply["result"]["isError"], reply
    return reply["result"]["content"][0]["text"]


# ------------------------------------------------------ 3. broken Unicode


def test_an_edited_session_is_never_lost(tmp_path):
    h = agent_history(6)
    edits = [
        [{"role": "system", "content": f"changed {LONE}"}] + h[1:],
        h[:-1] + [{"role": "assistant", "content": f"cut {LONE}"}],
        h[:5] + [{"role": "user", "content": f"shorter {LONE}"}],
    ]
    for k, edited in enumerate(edits):
        path = str(tmp_path / f"{k}.db")
        with Store(path) as s:
            s.save("a", h)
            s.save("a", edited)
        with Store(path) as s:
            assert s.archive("a").messages == edited


def test_a_save_that_fails_leaves_the_stored_session(tmp_path):
    h = agent_history(6)
    deep = "x"
    for _ in range(5000):
        deep = [deep]
    edited = [{"role": "system", "content": "changed"}] + h[1:] + [{"role": "user", "content": [{"type": "data", "data": deep}]}]
    with Store(str(tmp_path / "s.db")) as s:
        s.save("a", h)
        try:
            s.save("a", edited)
        except (ValueError, RecursionError):
            assert s.archive("a") is not None and s.archive("a").messages == h
            assert s.search("parseConfig load_settings UserRepository MAX_RETRIES handleRequest build_index")
        else:
            assert len(s.archive("a").messages) == len(edited)


def unreadable(kind, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "half an emoji":
        transcript(path, talk(f"bad_marker {LONE} here", f"yes {LONE}"))
    elif kind == "deeply nested":
        rows = [{"type": "assistant", "sessionId": "s", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "X", "input": "DEEP"}]}}]
        path.write_text(json.dumps(rows[0]).replace('"DEEP"', '{"a":' * 400 + "1" + "}" * 400) + "\n")
    elif kind == "not text":
        path.write_bytes(b'\xff\xfe\x00"message"\x80\n' + bytes(range(256)))
    elif kind == "odd records":
        path.write_text('{"type":"user","message":{"role":"user","content":[null,5,{"type":"tool_result","content":{"a":[null]}}]}}\n[]\n"message"\n')
    elif kind == "no permission":
        transcript(path, talk("secret", "yes"))
        path.chmod(0)
    else:
        path.mkdir()


@pytest.mark.parametrize("kind", ["half an emoji", "deeply nested", "not text", "odd records", "a directory", pytest.param("no permission", marks=POSIX)])
def test_one_bad_transcript_does_not_stop_the_others(tmp_path, kind):
    root = tmp_path / "projects"
    transcript(root / "app" / "a.jsonl", talk("Look at alpha_marker.", "Done."))
    unreadable(kind, root / "app" / "m.jsonl")
    transcript(root / "zoo" / "z.jsonl", talk("Look at omega_marker.", "Done."))
    got = mcp(
        tmp_path,
        tool("search_sessions", query="alpha_marker"),
        tool("search_sessions", query="omega_marker"),
        tool("list_sessions"),
        tool("recall", session="zoo/z", ref="m0"),
        tool("session_digest", session="app/a"),
        tool("search_sessions", query="bad_marker"),
        tool("recall", session="app/m", query="bad_marker" + f" {LONE}" * (kind == "half an emoji")),
        tool("session_digest", session="app/m"),
    )
    assert "app/a" in answer(got[0]) and "zoo/z" in answer(got[1])
    assert "app/a" in answer(got[2]) and "zoo/z" in answer(got[2])
    assert "omega_marker" in answer(got[3]) and answer(got[4])
    assert all(k in got for k in (5, 6, 7))
    if kind == "half an emoji":
        assert "app/m" in answer(got[5]) and "bad_marker" in answer(got[6]) and answer(got[7])


def test_the_command_line_writes_half_an_emoji(tmp_path):
    h = agent_history(30)
    h[-1]["content"] += f" final_marker {LONE}"
    h[1]["content"] = f"first_marker {LONE}: fix the parser."
    src = tmp_path / "h.json"
    src.write_text(json.dumps(h))
    for ending in (".gz", ".json"):
        r = flashfold("compact", src, "--budget", 1500, "--out", tmp_path / "out.json", "--archive", tmp_path / f"a{ending}")
        assert r.returncode == 0, r.err[-300:]
        assert "final_marker" in (tmp_path / "out.json").read_text(encoding="utf-8")
        assert load_archive((tmp_path / f"a{ending}").read_bytes()).messages == h
        r = flashfold("recall", tmp_path / f"a{ending}", "--query", "first_marker")
        assert r.returncode == 0 and "fix the parser" in r.out, r.err[-300:]
    r = flashfold("compact", src, "--budget", 1500)
    assert r.returncode == 0 and "final_marker" in json.loads(r.out)[-1]["content"]
    r = flashfold("compact", src, "--budget", 1500, "--digest")
    assert r.returncode == 0 and r.out.startswith("<flashfold")
    r = flashfold("store", "save", tmp_path / "s.db", "run", src)
    assert r.returncode == 0, r.err[-300:]
    for args in (("search", tmp_path / "s.db", "first_marker"), ("recall", tmp_path / "s.db", "run", "--query", "first_marker")):
        r = flashfold("store", *args)
        assert r.returncode == 0 and "first_marker" in r.out.replace("[", "").replace("]", ""), r.err[-300:]


# ------------------------------------- 6. digests cover the newest turns


def long_run(answered):
    h = agent_history(60) + [
        {"role": "user", "content": "Now move the zebra_table migration to infra/zebra.sql."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "zz", "name": "Bash", "input": {"command": "psql -f infra/zebra.sql"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "zz", "is_error": True, "content": 'ERROR: relation "yak_index" already exists'}]},
    ]
    return h + [{"role": "assistant", "content": [{"type": "text", "text": "The walrus_lock was the cause; fixed."}]}] if answered else h


@pytest.mark.parametrize("answered", [True, False])
def test_a_digest_covers_the_newest_turns(tmp_path, answered):
    h = long_run(answered)
    path = transcript(tmp_path / "projects" / "app" / "a.jsonl", h)
    got = mcp(tmp_path, tool("session_digest", session="app/a"), tool("session_digest", session="app/a", budget=1500))
    digests = {answer(got[0]): 4000, answer(got[1]): 1500}
    for source in (path, tmp_path / "h.json"):
        (tmp_path / "h.json").write_text(json.dumps(h))
        r = flashfold("compact", source, "--budget", 1500, "--digest")
        assert r.returncode == 0, r.err
        digests[r.out] = 1500
    for digest, budget in digests.items():
        assert digest.startswith("<flashfold") and len(digest) / 4 <= budget + 1
        for name in ("zebra_table", "infra/zebra.sql", "yak_index") + ("walrus_lock",) * answered:
            assert name in digest, name


# -------------------------------------------- 7. several processes at once

SAVER = """
import sys, time
from conftest import agent_history
from flashfold import Store
path, histories = sys.argv[1], [agent_history(8, seed=k) for k in range(4)]
print("ready", flush=True)
sys.stdin.readline()
with Store(path) as s:
    for n in (12, 20, 33):
        for k, h in enumerate(histories):
            s.save(f"s{k}", h[:n])
"""


def together(commands, stdin):
    """Start every process, let them go at the same moment, and return their errors."""
    ps = [subprocess.Popen(c, env=ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for c in commands]
    try:
        for p in ps:
            if "-c" in p.args:
                p.stdout.readline()
        for p in ps:
            p.stdin.write(stdin)
            p.stdin.flush()
        done = [p.communicate(timeout=30) for p in ps]
    finally:
        for p in ps:
            p.kill()
    return done, [e.decode()[-300:] for p, (_, e) in zip(ps, done) if p.returncode != 0]


def rows(path, query):
    with Store(str(path)) as s:
        return sorted((h.session, h.ref) for h in s.search(query, limit=100_000))


WORDS = "Turn Looking Fixed def coding"  # at least one is in every block that is not a tool input


def test_processes_that_open_and_save_together(tmp_path):
    with Store(str(tmp_path / "alone.db")) as s:
        for k in range(4):
            s.save(f"s{k}", agent_history(8, seed=k))
    want = rows(tmp_path / "alone.db", WORDS)
    assert len(want) == len(set(want)) > 100
    for attempt in range(3):
        path = tmp_path / f"{attempt}.db"
        _, errors = together([[sys.executable, "-c", SAVER, str(path)]] * 5, b"go\n")
        assert not errors, errors[0]
        assert rows(path, WORDS) == want


def test_servers_that_index_together(tmp_path):
    for k in range(6):
        transcript(tmp_path / "projects" / "app" / f"{k}.jsonl", agent_history(20, seed=k))
    request = json.dumps({"jsonrpc": "2.0", "id": 1, **tool("search_sessions", query="Turn")}).encode() + b"\n"
    for attempt in range(2):
        db = tmp_path / f"{attempt}.db"
        command = [sys.executable, "-m", "flashfold", "mcp", "--projects", str(tmp_path / "projects"), "--db", str(db)]
        done, errors = together([command] * 5, request)
        assert not errors, errors[0]
        for out, _ in done:
            assert "app/" in answer(json.loads(out))
        found = rows(db, WORDS)
        assert len(found) == len(set(found)) and {s for s, _ in found} == {f"app/{k}" for k in range(6)}


# ------------------------------------------------------------- 12. MCP

OK = tool("search_sessions", query="alpha_marker")


def test_malformed_requests_get_an_error_and_the_server_goes_on(tmp_path):
    transcript(tmp_path / "projects" / "app" / "a.jsonl", talk("Look at alpha_marker.", "Done."))
    bad = [
        ({"method": "tools/call", "params": ["search_sessions"]}, {-32600, -32602}),
        ({"method": "tools/call", "params": "search_sessions"}, {-32600, -32602}),
        ({"method": "tools/call", "params": {"name": ["search_sessions"], "arguments": {}}}, {-32602}),
        ({"method": "tools/call", "params": {"name": {"a": 1}}}, {-32602}),
        ({"method": "tools/call", "params": {}}, {-32602}),
        ({"method": "tools/call", "params": {"name": "search_sessions", "arguments": "alpha_marker"}}, {-32602}),
        ({"method": "tools/call", "params": {"name": "search_sessions", "arguments": ["alpha_marker"]}}, {-32602}),
        ({"method": "initialize", "params": ["2025-06-18"]}, {-32600, -32602}),
        ({"method": "no/such/method"}, {-32601}),
        ({"method": ["ping"]}, {-32600, -32601}),
        ({}, {-32600, -32601}),
    ]
    requests = [r for b, _ in bad for r in (b, OK)]
    got = mcp(tmp_path, *requests)
    for k, (request, codes) in enumerate(bad):
        assert got[2 * k].get("error", {}).get("code") in codes, (request, got[2 * k])
        assert isinstance(got[2 * k]["error"]["message"], str)
        assert "app/a" in answer(got[2 * k + 1])


@pytest.mark.parametrize("line", [b'{"jsonrpc": "2.0", "id": 5, "method"', b"hello", b'{"id": "\xff\xfe"}', b"[" * 100_000], ids=["cut", "text", "bytes", "deep"])
def test_a_line_that_is_not_json_gets_a_parse_error(tmp_path, line):
    transcript(tmp_path / "projects" / "app" / "a.jsonl", talk("Look at alpha_marker.", "Done."))
    got = mcp(tmp_path, OK, line, OK)
    assert got[None]["error"]["code"] in (-32700, -32600)
    assert "app/a" in answer(got[2])


def test_json_that_is_not_a_request_does_not_stop_the_server(tmp_path):
    got = mcp(tmp_path, b"42", b"[]", b"null", b'"ping"', {"method": "ping"})
    assert got[4]["result"] == {}


def test_the_project_filter_finds_what_better_matches_hide(tmp_path):
    root = tmp_path / "projects"
    for k in range(3):
        transcript(root / f"loud{k}" / "a.jsonl", talk(*["quokka quokka quokka"] * 80))
    transcript(root / "-home-me-Quiet" / "b.jsonl", talk("A long note about many other things. " * 20 + "One quokka was seen.", "Fine."))
    got = mcp(tmp_path, tool("search_sessions", query="quokka", project="quiet", limit=2), tool("search_sessions", query="quokka", project="nowhere"))
    text = answer(got[0])
    assert "-home-me-Quiet/b" in text and "loud" not in text
    assert "loud" not in answer(got[1]) and "Quiet" not in answer(got[1])


@POSIX
def test_the_index_is_private(tmp_path):
    transcript(tmp_path / "projects" / "app" / "a.jsonl", talk("Look at alpha_marker.", "Done."))
    db = tmp_path / "cache" / "deep" / "index.db"
    command = [sys.executable, "-m", "flashfold", "mcp", "--projects", str(tmp_path / "projects"), "--db", str(db)]
    old = os.umask(0o022)
    try:
        p = subprocess.Popen(command, env=ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    finally:
        os.umask(old)
    with p:
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, **OK}).encode() + b"\n")
        p.stdin.flush()
        assert "app/a" in answer(json.loads(p.stdout.readline()))
        files = list(db.parent.iterdir())  # with the server running, SQLite's own side files too
        modes = {f.name: oct(stat.S_IMODE(f.stat().st_mode)) for f in files}
        p.stdin.close()
    assert "index.db" in modes and set(modes.values()) == {"0o600"}, modes


def test_the_protocol_version_is_one_the_server_supports(tmp_path):
    asked = ["2025-06-18", "1999-01-01", "2999-01-01", "", 7, None, ["2025-06-18"]]
    got = mcp(tmp_path, *[{"method": "initialize", "params": {"protocolVersion": v, "capabilities": {}}} for v in asked], {"method": "initialize"})
    versions = [got[k]["result"]["protocolVersion"] for k in range(len(asked) + 1)]
    assert versions[0] == "2025-06-18"
    assert all(v in ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"] for v in versions), versions


# ------------------------------------------------------------- 13. CLI


def as_lines(messages, wrapped):
    if wrapped:
        messages = [{"type": m["role"], "sessionId": "s", "message": m} for m in messages if m["role"] != "system"]
    return [json.dumps(m, ensure_ascii=False) for m in messages]


@pytest.mark.parametrize("wrapped", [False, True], ids=["messages", "claude-code"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_line_separators_inside_strings_lose_nothing(tmp_path, wrapped, newline):
    h = agent_history(20)
    for i, c in ((1, "\u2028"), (5, "\x85"), (9, "\u2029"), (13, "\u2028\u2029\x85")):
        h[i]["content"] = f"before{c}after {i}"
    src = tmp_path / "h.jsonl"
    src.write_bytes(newline.join(as_lines(h, wrapped)).encode("utf-8"))
    for source, stdin in ((src, b""), ("-", src.read_bytes())):
        r = flashfold("compact", source, "--budget", 1000, "--archive", tmp_path / "a.gz", "--digest", stdin=stdin)
        assert r.returncode == 0 and r.err == "", r.err
        kept = load_archive((tmp_path / "a.gz").read_bytes()).messages
        assert body(kept) == body(h) and len(kept) == len(h) - wrapped


@pytest.mark.parametrize("wrapped", [False, True], ids=["messages", "claude-code"])
def test_malformed_lines_are_counted_on_stderr(tmp_path, wrapped):
    h = agent_history(20)
    lines = as_lines(h, wrapped)
    lines[7:7] = ['{"role": "user", "message": "cut', "not json"]
    lines.append(lines[-1][:40])  # the file was still being written
    src = tmp_path / "h.jsonl"
    src.write_text("\n".join(lines) + "\n\n", encoding="utf-8")

    def counted(err):
        err = err.replace(str(src), "")
        return re.search(r"\b3\b", err) and "line" in err and "Traceback" not in err

    r = flashfold("compact", src, "--budget", 1000, "--archive", tmp_path / "a.gz", "--digest")
    assert r.returncode == 0 and r.out.startswith("<flashfold")
    assert counted(r.err), r.err
    assert len(load_archive((tmp_path / "a.gz").read_bytes()).messages) == len(h) - wrapped
    r = flashfold("store", "save", tmp_path / "s.db", "run", src)
    assert r.returncode == 0 and counted(r.err), r.err


def small_files():
    import resource

    resource.setrlimit(resource.RLIMIT_FSIZE, (2000, 2000))  # as if the disk ran full after 2,000 bytes


@POSIX
def test_a_failed_run_leaves_the_output_file(tmp_path):
    src, out, bad = tmp_path / "h.json", tmp_path / "out.json", tmp_path / "bad.json"
    src.write_text(json.dumps(agent_history(30)))
    bad.write_text("nothing to read")
    for args, kw in (((src,), {"preexec_fn": small_files}), ((bad,), {}), ((tmp_path / "none.json",), {}), ((src, "--archive", tmp_path / "no" / "dir.gz"), {})):
        out.write_text("precious")
        r = flashfold("compact", *args, "--budget", 4000, "--out", out, **kw)
        assert r.returncode != 0
        assert out.read_text() == "precious", args
    r = flashfold("compact", src, "--budget", 4000, "--out", out)
    assert r.returncode == 0 and isinstance(json.loads(out.read_text()), list)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.json", "h.json", "out.json"]


@pytest.mark.parametrize("indent", [None, 2])
def test_an_object_that_holds_messages_is_read(tmp_path, indent):
    h = agent_history(20)
    src = tmp_path / "request.json"
    src.write_text(json.dumps({"model": "some-model", "messages": h}, indent=indent))
    r = flashfold("compact", src, "--budget", 1000, "--archive", tmp_path / "a.gz")
    assert r.returncode == 0, r.err
    assert json.loads(r.out)[0] == h[0]
    assert load_archive((tmp_path / "a.gz").read_bytes()).messages == h
    assert f"saved {len(h)} " in flashfold("store", "save", tmp_path / "s.db", "run", src).out


@pytest.mark.parametrize("command", [("compact",), ("recall",), ("store", "save", "s.db", "run")], ids=["compact", "recall", "store"])
def test_a_missing_file_is_one_line_of_error(tmp_path, command):
    r = flashfold(*command, "no_such_file.json", cwd=tmp_path)
    assert r.returncode != 0 and r.out == ""
    assert "no_such_file.json" in r.err and len(r.err.strip().split("\n")) == 1, r.err

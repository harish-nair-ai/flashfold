import io
import json

from flashfold.mcp import Sessions, serve


def _transcript(path, words):
    rows = []
    for i, w in enumerate(words):
        rows.append({"type": "user", "sessionId": "s", "uuid": f"u{i}", "parentUuid": f"a{i-1}" if i else None,
                     "message": {"role": "user", "content": f"Please look at {w} in src/{w}.py"}})
        rows.append({"type": "assistant", "sessionId": "s", "uuid": f"a{i}", "parentUuid": f"u{i}",
                     "message": {"role": "assistant", "content": [{"type": "text", "text": f"{w} is fixed."}]}})
    path.write_text("\n".join(json.dumps(r) for r in rows))


def _call(lines, sessions):
    out = io.StringIO()
    serve(io.StringIO("\n".join(json.dumps(m) for m in lines) + "\n"), out, sessions)
    return [json.loads(l) for l in out.getvalue().splitlines()]


def test_mcp_server_searches_and_reads_past_sessions(tmp_path):
    proj = tmp_path / "projects" / "-home-me-app"
    proj.mkdir(parents=True)
    _transcript(proj / "one.jsonl", ["parseConfig", "loadUsers"])
    _transcript(proj / "two.jsonl", ["renderChart"])
    s = Sessions(root=tmp_path / "projects", db=tmp_path / "idx.db")
    res = _call([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search_sessions", "arguments": {"query": "parseConfig"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_sessions", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "recall", "arguments": {"session": "-home-me-app/two", "query": "renderChart"}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "session_digest", "arguments": {"session": "-home-me-app/one"}}},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "nope"}},
    ], s)
    by_id = {r["id"]: r for r in res}
    assert len(res) == 7  # the notification gets no reply
    assert by_id[1]["result"]["serverInfo"]["name"] == "flashfold"
    assert {t["name"] for t in by_id[2]["result"]["tools"]} == {"search_sessions", "list_sessions", "session_digest", "recall"}
    assert "-home-me-app/one" in by_id[3]["result"]["content"][0]["text"]
    assert "-home-me-app/two" in by_id[4]["result"]["content"][0]["text"]
    assert "renderChart" in by_id[5]["result"]["content"][0]["text"]
    assert "<flashfold" in by_id[6]["result"]["content"][0]["text"]
    assert by_id[7]["error"]["code"] == -32602


def test_mcp_index_updates_only_changed_files(tmp_path):
    proj = tmp_path / "p" / "x"
    proj.mkdir(parents=True)
    _transcript(proj / "a.jsonl", ["alphaThing"])
    s = Sessions(root=tmp_path / "p", db=tmp_path / "i.db")
    assert s.sync() == 1
    assert s.sync() == 0
    _transcript(proj / "a.jsonl", ["alphaThing", "betaThing"])
    assert s.sync() == 1
    assert "betaThing" in s.search_sessions({"query": "betaThing"})

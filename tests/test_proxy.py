import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from flashfold.mcp import Sessions
from flashfold.proxy import Folder, ProxyServer, _input_tokens, session_key
from flashfold.store import Store


def _history(turns: int, big_last: bool = False):
    h = []
    for i in range(turns):
        h.append({"role": "user", "content": [{"type": "text", "text": f"step {i}: fix parse_config_{i} in src/mod{i}.py " + "x" * 600}]})
        h.append({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "plan " * 50, "signature": "SIG" + "A" * 200},
            {"type": "tool_use", "id": f"tu{i}", "name": "Read", "input": {"file_path": f"src/mod{i}.py"}},
        ]})
        size = 6000 if big_last and i == turns - 1 else 40
        h.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"tu{i}", "content": "def f():\n    return 1\n" * size}]})
    return h


class _Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen = []
    input_tokens = 0

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        type(self).seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
        events = [
            {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": type(self).input_tokens or len(body) // 3, "output_tokens": 1}}},
            {"type": "ping"},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "done"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            {"type": "message_stop"},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("anthropic-ratelimit-unified-status", "allowed")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for e in events:
            c = f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(c), c))
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")

    def do_GET(self):
        b = b'{"data": []}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


@pytest.fixture
def proxy(tmp_path):
    _Upstream.seen = []
    _Upstream.input_tokens = 0
    up = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    store = Store(str(tmp_path / "idx.db"))
    folder = Folder(30_000, store=store, log=open(tmp_path / "log.txt", "w"))
    px = ProxyServer(folder, f"http://127.0.0.1:{up.server_address[1]}/base", port=0)
    threading.Thread(target=px.serve_forever, daemon=True).start()
    yield px, store, tmp_path
    px.shutdown()
    up.shutdown()
    px.server_close()
    up.server_close()


def _post(px, path, body, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", px.server_address[1], timeout=30)
    h = {"Content-Type": "application/json", "authorization": "Bearer tok", "anthropic-beta": "oauth-x,other", "anthropic-version": "2023-06-01"}
    h.update(headers or {})
    c.request("POST", path, json.dumps(body).encode(), h)
    r = c.getresponse()
    return r, r.read()


def test_short_conversation_passes_through_unchanged(proxy):
    px, _, _ = proxy
    body = {"model": "m", "max_tokens": 100, "stream": True, "system": "be brief", "messages": _history(2)}
    r, data = _post(px, "/v1/messages?beta=true", body)
    assert r.status == 200 and data.count(b"event: ") == 7 and r.getheader("x-flashfold") is None
    path, headers, sent = _Upstream.seen[-1]
    assert path == "/base/v1/messages?beta=true"
    assert json.loads(sent) == body
    assert headers["authorization"] == "Bearer tok" and headers["anthropic-beta"] == "oauth-x,other"


def test_long_conversation_is_folded_and_stays_valid(proxy):
    px, store, _ = proxy
    history = _history(80, big_last=True)
    body = {"model": "m", "max_tokens": 100, "stream": True, "system": "s", "tools": [{"name": "Read", "input_schema": {}}], "messages": history}
    r, data = _post(px, "/v1/messages", body)
    assert r.status == 200 and r.getheader("x-flashfold") == "folded"
    assert b"message_stop" in data and r.getheader("anthropic-ratelimit-unified-status") == "allowed"
    sent = json.loads(_Upstream.seen[-1][2])
    assert {k: v for k, v in sent.items() if k != "messages"} == {k: v for k, v in body.items() if k != "messages"}
    out = sent["messages"]
    assert len(out) < len(history) and out[0]["role"] == "user"
    # The newest turn is word for word, the long tool result included.
    assert out[-1] == history[-1] and out[-2] == history[-2]
    # Every tool result has its call before it.
    calls = set()
    for m in out:
        for b in m["content"] if isinstance(m["content"], list) else []:
            if b.get("type") == "tool_use":
                calls.add(b["id"])
            if b.get("type") == "tool_result":
                assert b["tool_use_id"] in calls
    # The digest names the session, and the full history is saved for recall.
    sid = session_key(history)
    first = out[0]["content"] if isinstance(out[0]["content"], str) else out[0]["content"][0]["text"]
    assert f'session "{sid}"' in first and "mcp__flashfold__recall" in first
    assert store.archive(sid) is not None and len(store.archive(sid).messages) == len(history)


def test_recall_through_the_mcp_server(proxy):
    px, store, tmp_path = proxy
    history = _history(80)
    _post(px, "/v1/messages", {"model": "m", "max_tokens": 10, "messages": history})
    s = Sessions(root=tmp_path / "none", db=tmp_path / "idx.db")
    text = s.recall({"session": session_key(history), "query": "parse_config_3"})
    assert "parse_config_3" in text


def test_other_requests_pass_through(proxy):
    px, _, _ = proxy
    c = http.client.HTTPConnection("127.0.0.1", px.server_address[1], timeout=30)
    c.request("GET", "/v1/models")
    r = c.getresponse()
    assert r.status == 200 and json.loads(r.read()) == {"data": []}


def test_usage_teaches_the_proxy_the_real_size(proxy):
    px, _, _ = proxy
    history = _history(30)
    _Upstream.input_tokens = 10**6  # the upstream counts far more than flashfold estimates
    _post(px, "/v1/messages", {"model": "m", "max_tokens": 10, "messages": history})
    assert px.folder.ratios[session_key(history)] == 4.0
    _post(px, "/v1/messages", {"model": "m", "max_tokens": 10, "messages": history})
    assert len(json.loads(_Upstream.seen[-1][2])["messages"]) < len(history)


def test_count_tokens_is_folded_but_not_saved(proxy):
    px, store, _ = proxy
    history = _history(80)
    _post(px, "/v1/messages/count_tokens", {"model": "m", "messages": history})
    assert len(json.loads(_Upstream.seen[-1][2])["messages"]) < len(history)
    assert store.archive(session_key(history)) is None


def test_unreachable_upstream_is_a_clear_error(tmp_path):
    folder = Folder(30_000, store=None, log=open(tmp_path / "log.txt", "w"))
    px = ProxyServer(folder, "http://127.0.0.1:9", port=0)
    threading.Thread(target=px.serve_forever, daemon=True).start()
    try:
        r, data = _post(px, "/v1/messages", {"messages": [{"role": "user", "content": "hi"}]})
        assert r.status == 502 and b"could not reach" in data
    finally:
        px.shutdown()
        px.server_close()


def test_input_tokens_from_a_response_start():
    head = b'event: message_start\ndata: {"message": {"usage": {"input_tokens": 12, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 30}}}'
    assert _input_tokens(head) == 1042
    assert _input_tokens(b'{"usage": {"prompt_tokens": 77}}') == 77
    assert _input_tokens(b"nothing") == 0

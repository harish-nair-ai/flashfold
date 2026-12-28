"""A local proxy that folds every request on its way to the model API.

Point an agent at it instead of the API and it never needs to compact:

    flashfold proxy --window 200000                       # listens on 127.0.0.1:8788
    ANTHROPIC_BASE_URL=http://127.0.0.1:8788 claude

Each request that carries a message list (Anthropic Messages, OpenAI Chat
Completions or OpenAI Responses) is passed through ``fold``: until the
conversation reaches 70% of ``--window`` it goes upstream unchanged, and after
that the older messages become a flashfold digest. Everything else, including
headers, the API key or login, every other body field and the response stream,
passes through untouched. The newest turn (the last assistant message and what
follows it) is always sent word for word, so a file the agent just read is never
clipped.

When a request is folded, the full conversation is saved to the SQLite index
that ``flashfold mcp`` reads, under a session id the digest names, so an agent
that also has the flashfold MCP server can ``recall`` anything that was folded.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import re
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from .fold import FoldCache, fold
from .store import Store

DEFAULT_PORT = 8788
DEFAULT_UPSTREAM = "https://api.anthropic.com"
DEFAULT_RECALL_TOOL = "mcp__flashfold__recall"
# Request paths whose bodies hold a conversation, and the key of the message list in each.
_PATHS = (
    ("/messages/count_tokens", "messages", "anthropic"),
    ("/messages", "messages", "anthropic"),
    ("/chat/completions", "messages", "openai"),
    ("/responses", "input", "responses"),
)
# Not passed on: these describe one hop, or are set again for the upstream.
_HOP = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer", "upgrade",
        "host", "content-length", "accept-encoding", "proxy-authorization", "proxy-authenticate"}
# Room kept free for the reply and for what the token estimate misses.
_MIN_WINDOW = 16_000
_BRIEF_OPEN = "<flashfold-brief>"
# Input token counts in the start of a response: Anthropic's message_start, or a whole JSON reply.
_USAGE = re.compile(rb'"(input_tokens|cache_read_input_tokens|cache_creation_input_tokens|prompt_tokens)"\s*:\s*(\d+)')


def _route(path: str) -> Optional[Tuple[str, str]]:
    p = urlsplit(path).path.rstrip("/")
    for suffix, key, fmt in _PATHS:
        if p.endswith(suffix):
            return key, fmt
    return None


def session_key(messages: List[Any]) -> str:
    """A stable id for one conversation: a hash of its first message, which never changes as it grows."""
    first = json.dumps(messages[0], sort_keys=True, ensure_ascii=False) if messages else ""
    return "proxy-" + hashlib.sha256(first.encode("utf-8")).hexdigest()[:12]


def _last_assistant(messages: List[Any]) -> int:
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, dict) and m.get("role") == "assistant":
            return i
        if isinstance(m, dict) and m.get("type") in ("function_call", "reasoning") and "role" not in m:
            return i
    return -1


def _brief_blocks(content: Any) -> List[Any]:
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict) and isinstance(b.get("text"), str) and b["text"].startswith(_BRIEF_OPEN)]
    return []


def _restore_newest(out: List[Any], sources: List[int], original: List[Any]) -> List[Any]:
    """Put the newest turn back word for word: folding may have clipped a long tool result in it."""
    start = _last_assistant(original)
    if start < 0:
        return out
    fixed = []
    for m, s in zip(out, sources):
        if s >= start and s < len(original) and m != original[s]:
            o = original[s]
            brief = _brief_blocks(m.get("content")) if isinstance(m, dict) else []
            if brief and isinstance(o, dict):
                oc = o.get("content")
                oc = [{"type": "text", "text": oc}] if isinstance(oc, str) else list(oc or [])
                m = {**o, "content": brief + oc}
            else:
                m = o
        fixed.append(m)
    return fixed


def _note_session(out: List[Any], session: str, tool: str) -> List[Any]:
    """Tell the model which session to pass to the recall tool."""
    if not out or not tool:
        return out
    note = f'\n(For this conversation, call `{tool}` with session "{session}".)'
    first = out[0]
    if not isinstance(first, dict):
        return out
    c = first.get("content")
    if isinstance(c, str) and c.startswith("<flashfold"):
        return [{**first, "content": c + note}] + out[1:]
    if isinstance(c, list) and c and isinstance(c[0], dict) and str(c[0].get("text", "")).startswith("<flashfold"):
        return [{**first, "content": [{**c[0], "text": c[0]["text"] + note}] + c[1:]}] + out[1:]
    return out


class Folder:
    """Folds request bodies. One per proxy; safe to share between threads."""

    def __init__(self, window: int, recall_tool: str = DEFAULT_RECALL_TOOL, store: Optional[Store] = None,
                 log: Any = sys.stderr) -> None:
        self.window = int(window)
        self.recall_tool = recall_tool
        self.store = store
        self.log = log
        self.cache = FoldCache()
        self._lock = threading.Lock()
        # Per conversation: real input tokens over flashfold's estimate, as the upstream reported them.
        # Thinking that earlier turns kept, images and the tokenizer all move it away from 1.
        self.ratios: Dict[str, float] = {}

    def observe(self, session: str, estimate: int, actual: int) -> None:
        """Learn from the upstream's usage how far flashfold's estimate is from real tokens for this conversation."""
        if estimate <= 0 or actual <= 0:
            return
        # Rounded up to a quarter, so the window flashfold folds for changes rarely and the prompt cache holds.
        q = min(4.0, max(0.5, math.ceil(actual / estimate * 4) / 4))
        with self._lock:
            if self.ratios.get(session) != q:
                self.ratios[session] = q

    def fold_body(self, body: Dict[str, Any], key: str, fmt: str, save: bool = True) -> Tuple[Dict[str, Any], Optional[str], Optional[Tuple[str, int]]]:
        """The body to send upstream, a line describing what was done (None when it went as it was),
        and the conversation's id with flashfold's estimate of the request, for ``observe``."""
        messages = body.get(key)
        if not isinstance(messages, list) or len(messages) < 2:
            return body, None, None
        rest = {k: v for k, v in body.items() if k != key}
        # The system prompt and tool definitions take room in the window too.
        overhead = len(json.dumps(rest, ensure_ascii=False)) // 3
        session = session_key(messages)
        ratio = self.ratios.get(session, 1.0)
        # A window the system prompt and tools nearly fill still gets the smallest useful fold.
        window = max(_MIN_WINDOW, self.window / ratio - overhead)
        if len(messages) < 4:
            return body, None, None
        with self._lock:
            r = fold(messages, window=window, format=fmt, cache=self.cache, recall_tool_name=self.recall_tool or False)
        if not r.compacted:
            return body, None, (session, r.tokens + overhead)
        out = _restore_newest(list(r.messages), list(r.sources), messages)
        if self.store is not None and self.recall_tool:
            out = _note_session(out, session, self.recall_tool)
            if save:
                try:
                    self.store.save(session, r.archive)
                except Exception as e:  # the request still goes out; only recall of this fold is lost
                    print(f"flashfold proxy: could not save {session}: {e!r}", file=self.log)
        return {**body, key: out}, f"{session}: {len(messages)} messages -> {len(out)}, folding for {window:,.0f} estimated tokens", (session, r.tokens + overhead)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: "ProxyServer"

    def log_message(self, fmt: str, *args: Any) -> None:  # one line per folded request is enough
        pass

    def do_GET(self) -> None:
        self._forward()

    def do_POST(self) -> None:
        self._forward()

    def do_PUT(self) -> None:
        self._forward()

    def do_DELETE(self) -> None:
        self._forward()

    def do_PATCH(self) -> None:
        self._forward()

    def _forward(self) -> None:
        srv = self.server
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        note = None
        meta = None
        route = _route(self.path) if self.command == "POST" else None
        if route and body:
            try:
                data = json.loads(body)
            except ValueError:
                data = None
            if isinstance(data, dict):
                key, fmt = route
                started = time.perf_counter()
                try:
                    new, note, meta = srv.folder.fold_body(data, key, fmt, save=not self.path.split("?")[0].endswith("count_tokens"))
                except Exception as e:  # never block a request because folding failed
                    new, note, meta = data, None, None
                    print(f"flashfold proxy: sent {self.path} unfolded after an error: {e!r}", file=srv.folder.log)
                if note:
                    body = json.dumps(new, ensure_ascii=False).encode("utf-8")
                    note += f" in {(time.perf_counter() - started) * 1000:.0f} ms"
                    print(f"flashfold proxy: {note}", file=srv.folder.log, flush=True)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP}
        headers["Host"] = srv.up_host_header
        headers["Accept-Encoding"] = "identity"
        if body or self.command in ("POST", "PUT", "PATCH"):
            headers["Content-Length"] = str(len(body))
        try:
            conn = srv.connect()
            conn.request(self.command, srv.up_path + self.path, body=body or None, headers=headers)
            resp = conn.getresponse()
        except OSError as e:
            msg = json.dumps({"type": "error", "error": {"type": "api_error", "message": f"flashfold proxy could not reach the upstream: {e}"}}).encode()
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return
        try:
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in _HOP and k.lower() not in ("server", "date"):
                    self.send_header(k, v)
            if note:
                self.send_header("x-flashfold", "folded")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            head = b""
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                if len(head) < 32768:
                    head += chunk[: 32768 - len(head)]
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            if meta and resp.status == 200:
                srv.folder.observe(meta[0], meta[1], _input_tokens(head))
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client went away; nothing to tell it
        finally:
            conn.close()


def _input_tokens(head: bytes) -> int:
    """Real input tokens from the start of a response: the first count of each kind, added up."""
    seen: Dict[bytes, int] = {}
    for m in _USAGE.finditer(head):
        seen.setdefault(m.group(1), int(m.group(2)))
    if b"prompt_tokens" in seen:
        return seen[b"prompt_tokens"]
    return sum(seen.get(k, 0) for k in (b"input_tokens", b"cache_read_input_tokens", b"cache_creation_input_tokens"))


class ProxyServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, folder: Folder, upstream: str = DEFAULT_UPSTREAM, host: str = "127.0.0.1", port: int = DEFAULT_PORT) -> None:
        u = urlsplit(upstream)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError(f"flashfold proxy: the upstream must be an http or https URL, not {upstream!r}")
        self.folder = folder
        self.up_scheme = u.scheme
        self.up_hostname = u.hostname
        self.up_port = u.port or (443 if u.scheme == "https" else 80)
        self.up_path = u.path.rstrip("/")
        default = 443 if u.scheme == "https" else 80
        self.up_host_header = u.hostname if self.up_port == default else f"{u.hostname}:{self.up_port}"
        self._ssl = ssl.create_default_context() if u.scheme == "https" else None
        super().__init__((host, port), _Handler)

    def connect(self) -> http.client.HTTPConnection:
        if self._ssl is not None:
            return http.client.HTTPSConnection(self.up_hostname, self.up_port, timeout=900, context=self._ssl)
        return http.client.HTTPConnection(self.up_hostname, self.up_port, timeout=900)


def default_store_path() -> Path:
    from .mcp import _default_db

    return _default_db()


def serve(window: int, upstream: str = DEFAULT_UPSTREAM, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
          recall_tool: str = DEFAULT_RECALL_TOOL, db: Optional[str] = None) -> None:
    store = None
    if recall_tool:
        path = Path(db) if db else default_store_path()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        store = Store(str(path))
    srv = ProxyServer(Folder(window, recall_tool, store), upstream, host, port)
    print(f"flashfold proxy: listening on http://{host}:{srv.server_address[1]}, folding for a {window:,} token window, "
          f"sending on to {upstream}", file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()

"""An MCP server that lets Claude Code (or any MCP client) search and read its own past sessions.

    claude mcp add flashfold -- flashfold mcp

It indexes the Claude Code transcripts under ``~/.claude/projects`` into a
:class:`~flashfold.Store` (``~/.cache/flashfold/claude-code.db``), adding only
what changed since the last call, and offers four tools:

- ``search_sessions``: full-text search across every past session
- ``list_sessions``: the most recent sessions, optionally for one project
- ``session_digest``: a flashfold digest of a past session
- ``recall``: read back a turn, message or block of a past session by ref, or search one session

``flashfold mcp --agent codex`` and ``--agent gemini`` do the same for the
sessions of Codex and Gemini CLI, each in an index of its own.

It speaks MCP's JSON-RPC over stdin and stdout, uses only the standard library,
and only reads the transcripts: it never changes them.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TextIO, Tuple

from . import __version__
from .agent_sessions import AGENTS, Agent
from .claude_code import read_claude_code
from .compact import compact
from .store import Store

PROTOCOL_VERSION = "2025-06-18"
#: Versions whose tool calls look the way this server answers them.
PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", PROTOCOL_VERSION)

_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "search_sessions",
        "description": (
            "Search the text of past Claude Code sessions on this machine: what was asked, tool calls, "
            "tool output, file contents that were read, errors and answers. Use it to find how something "
            "was done before, where a file or function came up, or an error seen earlier. Returns the best "
            "matching blocks with a session id and a ref to read more with `recall`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords, e.g. a function name, file name or error text."},
                "project": {"type": "string", "description": "Only search sessions whose project folder contains this text."},
                "limit": {"type": "integer", "description": "How many results (default 8, at most 30)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_sessions",
        "description": "The most recent past Claude Code sessions on this machine, newest first, with their size.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Only sessions whose project folder contains this text."},
                "limit": {"type": "integer", "description": "How many sessions (default 15, at most 100)."},
            },
        },
    },
    {
        "name": "session_digest",
        "description": (
            "A compact digest of one past session: what was asked, the files, commands, errors, names "
            "and the latest work, built by rule. Refs in it like [m340] can be read with `recall`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "A session id from search_sessions or list_sessions."},
                "budget": {"type": "integer", "description": "Size of the digest in tokens (default 4000)."},
            },
            "required": ["session"],
        },
    },
    {
        "name": "recall",
        "description": (
            "Read part of a past session word for word: a ref (t12 for a turn, m340 for a message, "
            "m340.2 for one block) or a search within that session."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "A session id from search_sessions or list_sessions."},
                "ref": {"type": "string"},
                "query": {"type": "string"},
                "offset": {"type": "integer"},
                "maxChars": {"type": "integer"},
            },
            "required": ["session"],
        },
    },
]


def _default_root() -> Path:
    config = os.environ.get("CLAUDE_CONFIG_DIR") or (Path.home() / ".claude")
    return Path(os.environ.get("FLASHFOLD_CLAUDE_PROJECTS", Path(config) / "projects")).expanduser()


def _cache() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "flashfold"


def _default_db() -> Path:
    return Path(os.environ.get("FLASHFOLD_DB", _cache() / "claude-code.db")).expanduser()


def _clamp(v: Any, default: int, hi: int) -> int:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return default
    return max(1, min(hi, n))


class Sessions:
    """The transcripts of Claude Code (or ``agent``: "codex" or "gemini") kept in sync with a Store."""

    def __init__(self, root: Optional[Path] = None, db: Optional[Path] = None, agent: str = "claude") -> None:
        self.agent: Optional[Agent] = None if agent == "claude" else AGENTS[agent]
        self.app = self.agent.app if self.agent else "Claude Code"
        if root is not None:
            self.roots = [Path(root)]
        else:
            self.roots = self.agent.roots() if self.agent else [_default_root()]
        self.root = self.roots[-1]
        path = Path(db) if db is not None else _cache() / f"{agent}.db" if self.agent else _default_db()
        if str(path) != ":memory:":
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            # The index holds the text of private sessions, so only its owner may read it.
            os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
            os.chmod(path, 0o600)
        self.store = Store(str(path))
        with self.store._lock:
            self.store._db.execute(
                "CREATE TABLE IF NOT EXISTS cc_files (session TEXT PRIMARY KEY, path TEXT NOT NULL, project TEXT NOT NULL, stamp TEXT NOT NULL, mtime REAL NOT NULL)"
            )

    def _files(self) -> List[Tuple[str, Path, str]]:
        if self.agent:
            found = {sid: p for root in self.roots if root.is_dir() for sid, p in self.agent.files(root)}
            return [(sid, p, "") for sid, p in found.items()]
        if not self.root.is_dir():
            return []
        out = []
        for p in self.root.glob("*/*.jsonl"):
            out.append((f"{p.parent.name}/{p.stem}", p, p.parent.name))
        return out

    def sync(self) -> int:
        """Index what changed since the last call. Returns how many files were read."""
        with self.store._lock:
            known = {s: st for s, st in self.store._db.execute("SELECT session, stamp FROM cc_files")}
        read = 0
        for sid, path, project in self._files():
            try:
                st = path.stat()
            except OSError:
                continue
            stamp = f"{st.st_mtime_ns}:{st.st_size}"
            if known.get(sid) == stamp:
                continue
            try:
                if self.agent:
                    project, messages = self.agent.read(path)
                    project = project.encode("utf-8", "replace").decode("utf-8")
                    if messages:  # these apps also rewrite messages in the middle, so every one is compared
                        self.store.save(sid, messages, format=self.agent.format, verify=True)
                else:
                    messages = read_claude_code(path)
                    if messages:
                        self.store.save(sid, messages, format="anthropic")
            except Exception as e:  # one bad transcript must not hide the others; it is tried again next time
                print(f"flashfold: could not index {path}: {e!r}", file=sys.stderr)
                continue
            read += 1
            with self.store._lock:
                self.store._db.execute(
                    "INSERT OR REPLACE INTO cc_files (session, path, project, stamp, mtime) VALUES (?,?,?,?,?)",
                    (sid, str(path), project, stamp, st.st_mtime),
                )
        return read

    def _rows(self, project: Optional[str]) -> List[Tuple[str, str, float]]:
        left_out = "WHERE session IN (SELECT id FROM sessions)" if self.agent else ""
        with self.store._lock:
            rows = list(self.store._db.execute(f"SELECT session, project, mtime FROM cc_files {left_out} ORDER BY mtime DESC"))
        if isinstance(project, str) and project:
            p = project.lower()
            rows = [r for r in rows if p in r[1].lower()]
        return rows

    # ---------- tools ----------

    def search_sessions(self, args: Dict[str, Any]) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            return "Give a search query."
        limit = _clamp(args.get("limit"), 8, 30)
        project = args.get("project")
        within = [r[0] for r in self._rows(project)] if isinstance(project, str) and project else None
        hits = self.store.search(query, session=within, limit=limit)
        if not hits:
            return f'No past session matches "{query}".'
        lines = [f'{len(hits)} result{"" if len(hits) == 1 else "s"} for "{query}":']
        for h in hits:
            lines.append(f"- session {h.session} [{h.ref}] {h.label}: {h.snippet}")
        lines.append("Read more with recall(session, ref).")
        return "\n".join(lines)

    def list_sessions(self, args: Dict[str, Any]) -> str:
        import time as _time

        limit = _clamp(args.get("limit"), 15, 100)
        rows = self._rows(args.get("project"))[:limit]
        if not rows:
            return f"No {self.app} sessions found under {self.root}."
        counts = {s.id: s.messages for s in self.store.sessions()}
        out = []
        for sid, folder, mtime in rows:
            when = _time.strftime("%Y-%m-%d %H:%M", _time.localtime(mtime))
            out.append(f"- {sid}  ({counts.get(sid, 0)} messages, last changed {when}{f', in {folder}' if self.agent else ''})")
        return "\n".join(out)

    def session_digest(self, args: Dict[str, Any]) -> str:
        sid = str(args.get("session") or "")
        archive = self.store.archive(sid)
        if archive is None:
            return f'No session "{sid}". Use list_sessions or search_sessions to find one.'
        budget = _clamp(args.get("budget"), 4000, 50_000)
        r = compact(archive.messages, budget=budget, force=True, _digest_only=True)
        return r.digest or "This session is short; read it with recall."

    def recall(self, args: Dict[str, Any]) -> str:
        sid = str(args.get("session") or "")
        if self.store.archive(sid) is None:
            return f'No session "{sid}". Use list_sessions or search_sessions to find one.'
        req = {k: args[k] for k in ("ref", "query", "offset", "maxChars") if args.get(k) is not None}
        if not req:
            req = {"ref": "t1"}
        return self.store.recall(sid, req)

    def about(self) -> str:
        """What the server says about itself when a client connects."""
        text = f"Search and read past {self.app} sessions on this machine."
        if self.agent:
            # Codex shows the model this text alone until it looks for the tools.
            text += (
                " This session is among them, usually first in list_sessions, so messages from before a compaction "
                "can still be read here word for word. When something said, read or run earlier is missing from the "
                "conversation, use search_sessions and recall before asking the user again or redoing the work."
            )
        return text

    def tools(self) -> List[Dict[str, Any]]:
        return [{**t, "description": t["description"].replace("Claude Code", self.app)} for t in _TOOLS]


def _reply(out: TextIO, msg_id: Any, result: Any = None, error: Optional[Dict[str, Any]] = None) -> None:
    body: Dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        body["error"] = error
    else:
        body["result"] = result
    out.write(json.dumps(body) + "\n")
    out.flush()


def serve(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout, sessions: Optional[Sessions] = None) -> None:
    """Run the MCP server until stdin closes."""
    s = sessions or Sessions()
    handlers: Dict[str, Callable[[Dict[str, Any]], str]] = {
        "search_sessions": s.search_sessions,
        "list_sessions": s.list_sessions,
        "session_digest": s.session_digest,
        "recall": s.recall,
    }
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            if any("\ud800" <= c <= "\udfff" for c in line):
                raise ValueError("not UTF-8")
            msg = json.loads(line)
        except (ValueError, RecursionError):
            _reply(stdout, None, error={"code": -32700, "message": "Parse error"})
            continue
        if not isinstance(msg, dict):
            _reply(stdout, None, error={"code": -32600, "message": "Invalid Request"})
            continue
        method, msg_id = msg.get("method"), msg.get("id")
        params = {} if msg.get("params") is None else msg["params"]
        if msg_id is None:  # a notification
            continue
        if not isinstance(params, dict):
            _reply(stdout, msg_id, error={"code": -32602, "message": "params must be an object"})
            continue
        if method == "initialize":
            _reply(stdout, msg_id, {
                "protocolVersion": params["protocolVersion"] if params.get("protocolVersion") in PROTOCOL_VERSIONS else PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "flashfold", "version": __version__},
                "instructions": s.about(),
            })
        elif method == "ping":
            _reply(stdout, msg_id, {})
        elif method == "tools/list":
            _reply(stdout, msg_id, {"tools": s.tools()})
        elif method == "tools/call":
            name = params.get("name")
            args = {} if params.get("arguments") is None else params["arguments"]
            fn = handlers.get(name) if isinstance(name, str) else None
            if not isinstance(args, dict):
                _reply(stdout, msg_id, error={"code": -32602, "message": "arguments must be an object"})
                continue
            if fn is None:
                _reply(stdout, msg_id, error={"code": -32602, "message": f"Unknown tool: {name}"})
                continue
            try:
                s.sync()
                text, is_error = fn(args), False
            except Exception as e:  # report to the model rather than crash the server
                text, is_error = f"flashfold error: {e}", True
            _reply(stdout, msg_id, {"content": [{"type": "text", "text": text}], "isError": is_error})
        else:
            _reply(stdout, msg_id, error={"code": -32601, "message": f"Method not found: {method}"})

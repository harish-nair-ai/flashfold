"""A SQLite home for archives, so recall survives restarts and works across sessions.

``compact`` and ``fold`` hand back an :class:`Archive`: every original message,
which ``recall`` reads from. Kept in memory, it is gone when the process ends.
A :class:`Store` keeps archives in one SQLite file (or in memory), adds only the
messages that are new since the last save, and indexes every block with SQLite's
full-text search so one query can look across all sessions.

    store = Store("agent.db")
    r = fold(history, window=200_000)
    store.save("run-42", r.archive)              # cheap to call every turn
    ...
    store.recall("run-42", {"ref": "m120"})      # same answer as recall(r.archive, ...)
    store.search("migration failed")             # every session, best match first

Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from ._js import stringify
from .archive import _tag, _untag
from .normalize import detect_format, normalize
from .recall import label, recall
from .types import FORMATS, Archive

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    format TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    last_hash TEXT NOT NULL DEFAULT '',
    created REAL NOT NULL,
    updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    session TEXT NOT NULL,
    idx INTEGER NOT NULL,
    hash TEXT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (session, idx)
) WITHOUT ROWID;
CREATE VIRTUAL TABLE IF NOT EXISTS blocks USING fts5(
    text, label UNINDEXED, session UNINDEXED, ref UNINDEXED, tokenize = 'unicode61'
);
"""

_TERM = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class Hit:
    """One block that matched a search."""

    session: str
    ref: str
    label: str
    snippet: str
    score: float


@dataclass(frozen=True)
class SessionInfo:
    id: str
    format: str
    messages: int
    created: float
    updated: float


def _body(message: Any) -> str:
    return stringify(_tag(message)) or "null"


def _hash(body: str) -> str:
    return hashlib.sha1(body.encode("utf-8", "surrogatepass")).hexdigest()


def _load(body: str) -> Any:
    return json.loads(body, object_hook=_untag)


class Store:
    """Archives kept in SQLite. Safe to share between threads of one process."""

    def __init__(self, path: str = ":memory:", *, timeout: float = 30.0) -> None:
        self.path = path
        self._db = sqlite3.connect(path, timeout=timeout, check_same_thread=False, isolation_level=None)
        self._lock = threading.RLock()
        self._cache: Dict[str, Tuple[int, str, Archive]] = {}
        with self._lock:
            if path != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.executescript(_SCHEMA)
            row = self._db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
            if row is None:
                self._db.execute("INSERT INTO meta VALUES ('schema', ?)", (str(SCHEMA_VERSION),))
            elif int(row[0]) > SCHEMA_VERSION:
                raise RuntimeError(f"flashfold: {path} was written by a newer version (schema {row[0]})")

    # ---------- writing ----------

    def save(
        self,
        session: str,
        archive: Union[Archive, Sequence[Any]],
        *,
        format: Optional[str] = None,
        verify: bool = False,
    ) -> int:
        """Store an archive (or a plain list of messages) under ``session``.

        Only the messages added since the last save are written. When the stored
        history is no longer the start of this one, the session is rewritten in
        full. By default that is noticed when the list got shorter or its first
        or last stored message changed, which costs nothing per turn; pass
        ``verify=True`` to compare every message, for histories edited in the
        middle. Returns how many messages were written.
        """
        if not isinstance(session, str) or not session:
            raise ValueError("flashfold: a session id must be a non-empty string")
        if isinstance(archive, Archive):
            messages, fmt = archive.messages, archive.format
        elif isinstance(archive, (list, tuple)):
            messages = list(archive)
            fmt = format or (detect_format(messages) if messages else "anthropic")
        else:
            raise TypeError("flashfold: save() takes an Archive or a list of messages")
        if fmt not in FORMATS:
            raise ValueError(f"flashfold: unknown format {fmt!r}")
        with self._lock:
            row = self._db.execute("SELECT format, count, last_hash FROM sessions WHERE id=?", (session,)).fetchone()
            start = 0
            if row is not None:
                old_fmt, count, last_hash = row
                same = old_fmt == fmt and count <= len(messages)
                if same and count > 0:
                    same = _hash(_body(messages[count - 1])) == last_hash and self._hash_at(session, 0) == _hash(_body(messages[0]))
                if same and verify and count > 1:
                    stored = [h for (h,) in self._db.execute("SELECT hash FROM messages WHERE session=? ORDER BY idx", (session,))]
                    same = stored == [_hash(_body(m)) for m in messages[:count]]
                if same:
                    start = count
                else:
                    self._db.execute("BEGIN IMMEDIATE")
                    try:
                        self._drop(session)
                        self._db.execute("COMMIT")
                    except BaseException:
                        self._db.execute("ROLLBACK")
                        raise
                    row = None
            if start == len(messages) and row is not None:
                return 0
            bodies = [_body(m) for m in messages[start:]]
            now = time.time()
            self._db.execute("BEGIN IMMEDIATE")
            try:
                if row is None:
                    self._db.execute(
                        "INSERT OR REPLACE INTO sessions (id, format, count, last_hash, created, updated) VALUES (?, ?, 0, '', ?, ?)",
                        (session, fmt, now, now),
                    )
                self._db.executemany(
                    "INSERT OR REPLACE INTO messages (session, idx, hash, body) VALUES (?, ?, ?, ?)",
                    [(session, start + i, _hash(b), b) for i, b in enumerate(bodies)],
                )
                self._db.executemany(
                    "INSERT INTO blocks (text, label, session, ref) VALUES (?, ?, ?, ?)",
                    list(self._blocks(session, messages, fmt, start)),
                )
                last = bodies[-1] if bodies else _body(messages[-1]) if messages else ""
                self._db.execute(
                    "UPDATE sessions SET count=?, last_hash=?, updated=? WHERE id=?",
                    (len(messages), _hash(last) if messages else "", now, session),
                )
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._cache.pop(session, None)
            return len(bodies)

    def _hash_at(self, session: str, idx: int) -> Optional[str]:
        r = self._db.execute("SELECT hash FROM messages WHERE session=? AND idx=?", (session, idx)).fetchone()
        return r[0] if r else None

    @staticmethod
    def _blocks(session: str, messages: Sequence[Any], fmt: str, start: int) -> Iterator[Tuple[str, str, str, str]]:
        # Normalise the whole history, as recall does, so tool results carry their call's name.
        for m in normalize(list(messages), fmt):
            if m.index < start:
                continue
            for bi, b in enumerate(m.blocks):
                if b.text:
                    yield (b.text, label(m, b), session, f"m{m.index}.{bi}")

    def _drop(self, session: str) -> None:
        self._db.execute("DELETE FROM messages WHERE session=?", (session,))
        self._db.execute("DELETE FROM blocks WHERE session=?", (session,))
        self._db.execute("DELETE FROM sessions WHERE id=?", (session,))
        self._cache.pop(session, None)

    def delete(self, session: str) -> bool:
        """Remove a session and everything stored for it. Returns whether it existed."""
        with self._lock:
            existed = self._db.execute("SELECT 1 FROM sessions WHERE id=?", (session,)).fetchone() is not None
            self._db.execute("BEGIN IMMEDIATE")
            try:
                self._drop(session)
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            return existed

    # ---------- reading ----------

    def archive(self, session: str) -> Optional[Archive]:
        """The stored archive, or None. Kept in memory until the session changes."""
        with self._lock:
            row = self._db.execute("SELECT format, count, last_hash FROM sessions WHERE id=?", (session,)).fetchone()
            if row is None:
                return None
            fmt, count, last_hash = row
            hit = self._cache.get(session)
            if hit is not None and hit[0] == count and hit[1] == last_hash:
                return hit[2]
            bodies = self._db.execute("SELECT body FROM messages WHERE session=? ORDER BY idx", (session,)).fetchall()
            a = Archive(format=fmt, messages=[_load(b[0]) for b in bodies])
            self._cache[session] = (count, last_hash, a)
            return a

    def recall(self, session: str, request: Any = None, **kwargs: Any) -> str:
        """``recall`` on a stored session: the same answer the in-memory archive gives."""
        a = self.archive(session)
        if a is None:
            return f"No session named {session!r} is stored."
        return recall(a, request, **kwargs)

    def search(self, query: str, *, session: Optional[str] = None, limit: int = 10) -> List[Hit]:
        """Blocks that match ``query``, best first, across every session (or one).

        Any word of the query may match; blocks matching more of them, and rarer
        ones, rank higher (SQLite's BM25).
        """
        terms = [t for t in _TERM.findall(query or "") if t]
        if not terms:
            return []
        match = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms[:32])
        sql = (
            "SELECT session, ref, label, snippet(blocks, 0, '[', ']', ' … ', 24), bm25(blocks) "
            "FROM blocks WHERE blocks MATCH ?"
        )
        args: List[Any] = [match]
        if session is not None:
            sql += " AND session = ?"
            args.append(session)
        sql += " ORDER BY bm25(blocks) LIMIT ?"
        args.append(max(1, int(limit)))
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        return [Hit(s, r, l, sn, -float(sc)) for s, r, l, sn, sc in rows]

    def sessions(self) -> List[SessionInfo]:
        """Every stored session, most recently updated first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT id, format, count, created, updated FROM sessions ORDER BY updated DESC, id"
            ).fetchall()
        return [SessionInfo(*r) for r in rows]

    def __contains__(self, session: object) -> bool:
        with self._lock:
            return self._db.execute("SELECT 1 FROM sessions WHERE id=?", (session,)).fetchone() is not None

    # ---------- lifetime ----------

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

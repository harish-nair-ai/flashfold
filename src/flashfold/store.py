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
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from ._js import deep_plain, stringify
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

#: Ends the label of a block that is one of flashfold's own lookups. A search puts these after everything else.
_LOOKUP = " (flashfold lookup)"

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


def _text(s: str) -> str:
    """Text SQLite can hold: half of an emoji, which JSON can carry, becomes a question mark."""
    return s.encode("utf-8", "replace").decode("utf-8")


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
            self._open(timeout)

    def _open(self, timeout: float) -> None:
        # Switching a new file to WAL does not wait for a lock the way other statements do, so several
        # processes opening it at once have to try again.
        until = time.monotonic() + timeout
        while True:
            try:
                if self.path != ":memory:":
                    self._db.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError as e:
                if "locked" not in str(e) or time.monotonic() > until:
                    raise
                time.sleep(0.02)
        self._db.execute("PRAGMA synchronous=NORMAL")
        with self._writing():
            for statement in _SCHEMA.split(";\n"):
                if statement.strip():
                    self._db.execute(statement)
            self._db.execute("INSERT OR IGNORE INTO meta VALUES ('schema', ?)", (str(SCHEMA_VERSION),))
            if self._db.execute("INSERT OR IGNORE INTO meta VALUES ('lookups', '1')").rowcount:
                self._mark_lookups()
        version = self._db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()[0]
        if int(version) > SCHEMA_VERSION:
            raise RuntimeError(f"flashfold: {self.path} was written by a newer version (schema {version})")

    def _mark_lookups(self) -> None:
        """Label the lookups in a file written before 0.6.1. Runs once for each file."""
        marked = {}
        for sid, fmt in self._db.execute("SELECT id, format FROM sessions").fetchall():
            bodies = self._db.execute("SELECT body FROM messages WHERE session=? ORDER BY idx", (sid,)).fetchall()
            for _body_text, name, _sid, ref in self._blocks(sid, [_load(b[0]) for b in bodies], fmt, 0):
                if name.endswith(_LOOKUP):
                    marked[sid, ref] = name
        if marked:
            rows = self._db.execute("SELECT rowid, session, ref FROM blocks").fetchall()
            self._db.executemany(
                "UPDATE blocks SET label=? WHERE rowid=?", [(marked[s, r], i) for i, s, r in rows if (s, r) in marked]
            )

    @contextmanager
    def _writing(self) -> Iterator[None]:
        """One transaction that holds the write lock from its start: all of it is stored or none of it."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._db.execute("COMMIT")
        except BaseException:
            if self._db.in_transaction:
                self._db.execute("ROLLBACK")
            raise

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
            # The usual call, every turn with nothing to add, needs no write lock.
            if self._kept(session, messages, fmt, verify) == len(messages) and session in self:
                return 0
            with self._writing():
                # Looked at again under the lock: another process may have saved this session meanwhile.
                start = self._kept(session, messages, fmt, verify)
                now = time.time()
                if start is None:
                    self._drop(session)
                    start = 0
                self._db.execute(
                    "INSERT OR IGNORE INTO sessions (id, format, count, last_hash, created, updated) VALUES (?, ?, 0, '', ?, ?)",
                    (session, fmt, now, now),
                )
                bodies = [_body(m) for m in messages[start:]]
                self._db.executemany(
                    "INSERT OR REPLACE INTO messages (session, idx, hash, body) VALUES (?, ?, ?, ?)",
                    [(session, start + i, _hash(b), b) for i, b in enumerate(bodies)],
                )
                self._db.executemany(
                    "INSERT INTO blocks (text, label, session, ref) VALUES (?, ?, ?, ?)",
                    list(self._blocks(session, messages, fmt, start)),
                )
                self._db.execute(
                    "UPDATE sessions SET count=?, last_hash=?, updated=? WHERE id=?",
                    (len(messages), _hash(_body(messages[-1])) if messages else "", now, session),
                )
            self._cache.pop(session, None)
            return len(bodies)

    def _kept(self, session: str, messages: Sequence[Any], fmt: str, verify: bool) -> Optional[int]:
        """How many of ``messages`` are stored already. None when what is stored is not the start of them."""
        row = self._db.execute("SELECT format, count, last_hash FROM sessions WHERE id=?", (session,)).fetchone()
        if row is None:
            return 0
        old_fmt, count, last_hash = row
        if old_fmt != fmt or count > len(messages):
            return None
        if count > 0 and (_hash(_body(messages[count - 1])) != last_hash or self._hash_at(session, 0) != _hash(_body(messages[0]))):
            return None
        if verify and count > 1:
            stored = [h for (h,) in self._db.execute("SELECT hash FROM messages WHERE session=? ORDER BY idx", (session,))]
            if stored != [_hash(_body(m)) for m in messages[:count]]:
                return None
        return int(count)

    def _hash_at(self, session: str, idx: int) -> Optional[str]:
        r = self._db.execute("SELECT hash FROM messages WHERE session=? AND idx=?", (session, idx)).fetchone()
        return r[0] if r else None

    @staticmethod
    def _blocks(session: str, messages: Sequence[Any], fmt: str, start: int) -> Iterator[Tuple[str, str, str, str]]:
        # Normalise the whole history, as recall does, so tool results carry their call's name.
        for m in normalize([deep_plain(m) for m in messages], fmt, True):
            if m.index < start:
                continue
            for bi, b in enumerate(m.blocks):
                if b.text:
                    yield (_text(b.text), _text(label(m, b)) + (_LOOKUP if b.lookup else ""), session, f"m{m.index}.{bi}")

    def _drop(self, session: str) -> None:
        self._db.execute("DELETE FROM messages WHERE session=?", (session,))
        self._db.execute("DELETE FROM blocks WHERE session=?", (session,))
        self._db.execute("DELETE FROM sessions WHERE id=?", (session,))
        self._cache.pop(session, None)

    def delete(self, session: str) -> bool:
        """Remove a session and everything stored for it. Returns whether it existed."""
        with self._lock:
            existed = self._db.execute("SELECT 1 FROM sessions WHERE id=?", (session,)).fetchone() is not None
            with self._writing():
                self._drop(session)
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

    def search(self, query: str, *, session: "str | Sequence[str] | None" = None, limit: int = 10) -> List[Hit]:
        """Blocks that match ``query``, best first, across every session (or the one or the several named).

        Any word of the query may match; blocks matching more of them, and rarer
        ones, rank higher (SQLite's BM25). flashfold's own earlier lookups come last.
        """
        terms = [t for t in _TERM.findall(_text(query or "")) if t]
        if not terms:
            return []
        match = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms[:32])
        sql = (
            "SELECT session, ref, label, snippet(blocks, 0, '[', ']', ' … ', 24), bm25(blocks) "
            "FROM blocks WHERE blocks MATCH ?"
        )
        args: List[Any] = [match]
        if session is not None:
            sql += " AND session IN (SELECT value FROM json_each(?))"
            args.append(json.dumps([session] if isinstance(session, str) else list(session)))
        sql += " ORDER BY label LIKE ?, bm25(blocks) LIMIT ?"
        args.append("%" + _LOOKUP)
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

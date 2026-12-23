"""Small caches for pure functions of text.

Within one compaction the same text often comes up more than once, and across
the compactions of one agent run nearly all of it does: each turn adds a few
messages to a history that is otherwise unchanged. Results that depend only on
a string are kept here, so a later call does the work for the new text only.
Each cache is bounded; when one fills, it is emptied and refilled.
"""

from __future__ import annotations

from typing import Callable, Dict, Hashable, List, TypeVar

T = TypeVar("T")

#: Entries per cache before it is emptied.
LIMIT = 200_000
#: Characters of text one cache may hold on to before it is emptied.
LIMIT_CHARS = 64_000_000

_ALL: List[Dict] = []


def table() -> Dict:
    d: Dict = {}
    _ALL.append(d)
    return d


def clear_all() -> None:
    """Forget everything cached (for tests and memory-tight hosts)."""
    for d in _ALL:
        d.clear()


def memo(fn: Callable[..., T]) -> Callable[..., T]:
    """Cache a pure function of hashable arguments. The result must not be changed by callers."""
    cache = table()
    held = 0

    def wrapped(*args: Hashable) -> T:
        nonlocal held
        try:
            return cache[args]
        except KeyError:
            pass
        v = fn(*args)
        if not cache:
            held = 0
        held += sum(len(a) for a in args if isinstance(a, str))
        if len(cache) >= LIMIT or held > LIMIT_CHARS:
            cache.clear()
            held = 0
        cache[args] = v
        return v

    wrapped.__wrapped__ = fn  # type: ignore[attr-defined]
    wrapped.__doc__ = fn.__doc__
    wrapped.__name__ = getattr(fn, "__name__", "memo")
    return wrapped

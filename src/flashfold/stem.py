"""Matching the forms of one word: retry, retries, retried."""

from __future__ import annotations

from ._js import jre

_NAMEY = jre(r"[\d_]")
_NOT_DOUBLED = jre(r"[aeiouls]")


def stem(w: str) -> str:
    """The stem of a plain word, so that forms of one word match. Names (digits, underscores) are left as they are."""
    if len(w) < 5 or _NAMEY.search(w):
        return w
    s = w
    if s.endswith("ies"):
        s = s[:-3] + "y"
    elif s.endswith("ing") and len(s) >= 6:
        s = s[:-3]
    elif s.endswith("ed") and len(s) >= 5:
        s = s[:-2]
    elif s.endswith("es") and len(s) >= 5:
        s = s[:-2]
    elif s.endswith("s") and not s.endswith("ss"):
        s = s[:-1]
    elif s.endswith("ly") and len(s) >= 6:
        s = s[:-2]
    if len(s) >= 4 and s.endswith("e"):
        s = s[:-1]
    if len(s) >= 4 and s[-1] == s[-2] and not _NOT_DOUBLED.search(s[-1]):
        s = s[:-1]
    return s

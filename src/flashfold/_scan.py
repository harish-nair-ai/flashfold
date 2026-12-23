"""Finding paired markers in text in one pass.

``<tag>[\\s\\S]*?</tag>`` as a regular expression looks to the end of the text
again for every opener that is never closed, so a long text full of them takes
seconds. These give the same answers with the closers looked up once.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from typing import Dict, Iterator, List, NamedTuple, Optional, Tuple

from ._js import WS, jre

_TAG_OPEN = jre(r"<([a-z][a-z0-9]*[-_][a-z0-9_-]*)", "gi")
_TAG_CLOSE = jre(r"<\/([a-z][a-z0-9]*[-_][a-z0-9_-]*)>", "gi")
_TAG_NAME = jre(r"^[a-z][a-z0-9]*[-_][a-z0-9_-]*$", "i")
_WORD = jre(r"^[A-Za-z0-9_]$")


def _is_word(c: str) -> bool:
    return bool(c) and _WORD.match(c) is not None


def _after(text: str, end: int, i: int) -> int:
    """Where the next ``>`` is at or past ``i``, given the last one found."""
    return end if end == -1 or end >= i else text.find(">", i)


def strip_tagged(text: str) -> str:
    """Text without ``<some-tag ...>...</some-tag>`` blocks and, after that, without ``<some-tag ... />``."""
    closers: Dict[str, List[Tuple[int, int]]] = {}
    longest = 0
    for m in _TAG_CLOSE.finditer(text):
        name = m.group(1).lower()
        closers.setdefault(name, []).append((m.start(), m.end()))
        longest = max(longest, len(name))
    if closers:
        out: List[str] = []
        kept = at = gt = 0
        while True:
            o = _TAG_OPEN.search(text, at)
            if o is None:
                break
            at = o.end()
            s, e = o.start() + 1, min(o.end(), o.start() + 1 + longest)
            low = text[s:e].lower()
            stop = None
            # A shorter reading of the name ends at a word boundary: <a-b-c> also opens "a-b".
            for k in range(len(low), 1, -1):
                spots = closers.get(low[:k])
                if spots is None or _is_word(text[s + k - 1]) == _is_word(text[s + k : s + k + 1]):
                    continue
                gt = _after(text, gt, s + k)
                if gt == -1:
                    break
                j = bisect_left(spots, (gt + 1, 0))
                if j < len(spots):
                    stop = spots[j][1]
                    break
            if stop is not None:
                out.append(text[kept : o.start()])
                kept = at = stop
        text = "".join(out) + text[kept:]
    if "/>" not in text:
        return text
    out = []
    kept = at = gt = 0
    while True:
        o = _TAG_OPEN.search(text, at)
        if o is None:
            break
        at = o.end()
        gt = _after(text, gt, at)
        if gt == -1:
            break
        name = o.group(1)
        ends_well = _is_word(name[-1]) != _is_word(text[at : at + 1]) or any(
            _is_word(name[k - 1]) != _is_word(name[k]) and _TAG_NAME.match(name[:k]) for k in range(len(name) - 1, 1, -1)
        )
        if text[gt - 1] == "/" and ends_well:
            out.append(text[kept : o.start()])
            kept = at = gt + 1
    return "".join(out) + text[kept:]


def strip_between(text: str, opener: str, closer: str) -> str:
    """Text without ``opener ... closer`` blocks and the white space after each."""
    out: List[str] = []
    kept = 0
    while True:
        a = text.find(opener, kept)
        b = text.find(closer, a + len(opener)) if a != -1 else -1
        if b == -1:
            break
        out.append(text[kept:a])
        kept = b + len(closer)
        while kept < len(text) and text[kept] in WS:
            kept += 1
    return "".join(out) + text[kept:]


class Heredoc(NamedTuple):
    start: int
    end: int
    quote: str
    tag: str
    rest: str
    body: str


_HERE_OPEN = jre(r"""<<-?[ \t]*(['"]?)([A-Za-z_][A-Za-z0-9_]*)""", "g")
_LINE_WORD = re.compile(r"\n[ \t]*([A-Za-z_][A-Za-z0-9_]*)")


def heredocs(text: str) -> Iterator[Heredoc]:
    """The heredocs of a shell command, in order."""
    closers: Dict[str, List[Tuple[int, int]]] = {}
    for m in _LINE_WORD.finditer(text):
        closers.setdefault(m.group(1), []).append((m.start(), m.end()))
    if not closers:
        return
    longest = max(map(len, closers))
    at = 0
    while True:
        o: Optional[re.Match[str]] = _HERE_OPEN.search(text, at)
        if o is None:
            return
        at = o.start() + 2
        quote, word = o.group(1), o.group(2)
        if quote and text[o.end() : o.end() + 1] != quote:
            continue
        nl = text.find("\n", o.end())
        if nl == -1:
            return
        for k in [len(word)] if quote else range(min(len(word), longest), 0, -1):
            spots = closers.get(word[:k])
            j = bisect_left(spots, (nl + 1, 0)) if spots else 0
            if spots and j < len(spots):
                a, b = spots[j]
                yield Heredoc(o.start(), b, quote, word[:k], text[o.start(2) + k + len(quote) : nl], text[nl + 1 : a])
                at = b
                break


_LOOSE_OPEN = jre(r"""<<-?\s*['"]?([A-Za-z_][A-Za-z0-9_]*)""", "g")
_INDENTED_WORD = re.compile(r"\n[" + WS.replace("\n", "") + r"]*([A-Za-z_][A-Za-z0-9_]*)")


def heredoc_bodies(text: str) -> List[str]:
    """What the heredocs of a command hold, read loosely: blank lines before the closing word are not part of it."""
    closers: Dict[str, List[Tuple[int, int]]] = {}
    for m in _INDENTED_WORD.finditer(text):
        closers.setdefault(m.group(1), []).append((m.start(), m.end()))
    longest = max(map(len, closers), default=0)
    out: List[str] = []
    at = 0
    while closers:
        o = _LOOSE_OPEN.search(text, at)
        nl = text.find("\n", o.end()) if o is not None else -1
        if o is None or nl == -1:
            break
        at = o.start() + 2
        word = o.group(1)
        for k in range(min(len(word), longest), 0, -1):
            spots = closers.get(word[:k])
            j = bisect_left(spots, (nl + 1, 0)) if spots else 0
            if spots and j < len(spots):
                a, at = spots[j]
                blank = a
                while blank > nl + 1 and text[blank - 1] in WS:
                    blank -= 1
                out.append(text[nl + 1 : text.find("\n", blank)])
                break
    return out

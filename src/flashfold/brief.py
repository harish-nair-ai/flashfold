"""A brief for one new message: the lines of the archived conversation that
match what the message is about, picked by rule and quoted word for word.

Built after the message arrives, in milliseconds, so it can be made again for
every message. Put it in front of the new message; nothing earlier in the
prompt changes, so a cached prefix stays valid."""

from __future__ import annotations

from ._jsmath import js_log

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from ._js import jre, trim
from .ledger import input_strings
from .lines import words_of
from .normalize import detect_format, normalize
from .recall import archive_key, label, view
from .render import is_digest
from .tokens import estimate_tokens
from .types import Archive

BRIEF: Dict[str, float] = {
    "blockHead": 400,
    "blockTail": 200,
    "lineMax": 320,
    "again": 0.85,
    "floor": 0.02,
    "stem": 1,
    "common": 0.12,
}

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


def _terms_of(text: str, cap: int) -> List[str]:
    ws = words_of(text, cap)
    if BRIEF["stem"] != 1:
        return ws
    out: List[str] = []
    seen = set()
    for w in ws:
        t = stem(w)
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


_BRIEF_BLOCK = jre(r"<foldback-brief>[\s\S]*?<\/foldback-brief>\s*", "g")
_FLASH_BRIEF_BLOCK = jre(r"<flashfold-brief>[\s\S]*?<\/flashfold-brief>\s*", "g")
_WS = jre(r"\s+", "g")
_DIGIT_OR_US = jre(r"\d|_")


def strip_brief(text: str) -> str:
    """Take out a brief put in front of an earlier message: it is not part of what was said."""
    if "<foldback-brief>" in text:
        text = _BRIEF_BLOCK.sub("", text)
    if "<flashfold-brief>" in text:
        text = _FLASH_BRIEF_BLOCK.sub("", text)
    return text


class _Line:
    __slots__ = ("mi", "bi", "at", "text")

    def __init__(self, mi: int, bi: int, at: int, text: str) -> None:
        self.mi = mi
        self.bi = bi
        self.at = at
        self.text = text


class _Index:
    __slots__ = ("key", "lines", "post")

    def __init__(self, key: Any, lines: List[_Line], post: Dict[str, List[int]]) -> None:
        self.key = key
        self.lines = lines
        self.post = post


def _build_index(archive: Archive) -> _Index:
    v = view(archive)
    lines: List[_Line] = []
    post: Dict[str, List[int]] = {}

    def add(mi: int, bi: int, at: int, text: str) -> None:
        i = len(lines)
        lines.append(_Line(mi, bi, at, text))
        for w in _terms_of(text, 60):
            lst = post.get(w)
            if lst is None:
                post[w] = [i]
            else:
                lst.append(i)

    head_n = int(BRIEF["blockHead"])
    tail_n = int(BRIEF["blockTail"])
    line_max = int(BRIEF["lineMax"])
    for m in v.msgs:
        if m.role == "system":
            continue
        for bi, b in enumerate(m.blocks):
            if b.kind in ("thinking", "media") or len(b.text) == 0:
                continue
            if b.kind == "text" and is_digest(b.text):
                continue
            text = "\n".join(input_strings(b.input)) if b.kind == "call" else strip_brief(b.text) if b.kind == "text" else b.text
            raw = text.split("\n")
            big = len(raw) > head_n + tail_n
            skip_from = head_n if big else len(raw)
            skip_to = len(raw) - tail_n if big else len(raw)
            at = 0
            for li, r in enumerate(raw):
                if skip_from <= li < skip_to:
                    continue
                l = trim(_WS.sub(" ", r))
                if len(l) < 3:
                    continue
                if len(l) <= line_max:
                    add(m.index, bi, at, l)
                    at += 1
                else:
                    s = 0
                    while s < len(l) and s < line_max * 12:
                        add(m.index, bi, at, l[s : s + line_max])
                        at += 1
                        s += line_max
    return _Index(archive_key(archive), lines, post)


def _index_of(archive: Archive) -> _Index:
    ix = archive._index
    if ix is None or ix.key != archive_key(archive):
        ix = _build_index(archive)
        archive._index = ix
    return ix


def _visible_text(visible: "str | Sequence[Any] | None") -> str:
    if visible is None:
        return ""
    if isinstance(visible, str):
        return _WS.sub(" ", visible.lower())
    parts: List[str] = []
    for m in normalize(list(visible), detect_format(list(visible))):
        for b in m.blocks:
            if len(b.text) > 0:
                parts.append(b.text)
    return _WS.sub(" ", "\n".join(parts).lower())


def rebrief(
    archive: Archive,
    message: str,
    *,
    max_tokens: float = 600,
    count_tokens: Optional[Callable[[str], int]] = None,
    visible: "str | Sequence[Any] | None" = None,
    recall_tool_name: Union[str, bool, None] = "recall",
    tag: str = "flashfold",
) -> str:
    """The lines of the archive that match ``message``, as a block of text to put in front of it.

    Returns '' when nothing in the archive matches well enough.
    ``recall_tool_name=False`` (or None) leaves the recall hint out.
    """
    count = count_tokens or estimate_tokens
    mt = max(40, math.floor(max_tokens if max_tokens is not None else 600))
    ix = _index_of(archive)
    n = len(ix.lines)
    if n == 0:
        return ""
    terms = _terms_of(strip_brief(message), 80)
    if not terms:
        return ""
    weight: List[float] = []
    lists: List[List[int]] = []
    for t in terms:
        lst = ix.post.get(t)
        if lst is None or len(lst) > max(8, n * BRIEF["common"]):
            continue
        lists.append(lst)
        weight.append(js_log(1 + n / len(lst)) * (1.5 if _DIGIT_OR_US.search(t) else 1))
    if not lists:
        return ""
    hits: Dict[int, List[int]] = {}
    for j, lst in enumerate(lists):
        for i in lst:
            h = hits.get(i)
            if h is None:
                hits[i] = [j]
            else:
                h.append(j)

    def raw(js: Sequence[int]) -> float:
        s = 0.0
        for j in js:
            s += weight[j]
        return s

    cands = [(i, js, raw(js) * (1 + 0.1 * (i / n))) for i, js in hits.items()]
    cands.sort(key=lambda c: (-c[2], -c[0]))
    cands = cands[:300]
    best = cands[0][2]
    seen = _visible_text(visible)

    tool = recall_tool_name if recall_tool_name not in (None, True) else ("recall" if recall_tool_name is True else False)
    header = (
        f"<{tag}-brief>\nLines from earlier in this conversation that match the message below, found by rule and quoted word for word"
        + ("." if tool is False else f" ([m12.3] is the original; `{tool}` reads it in full).")
        + "\n"
    )
    footer = f"</{tag}-brief>"
    room = mt * 4 - len(header) - len(footer)
    covered = [1.0] * len(lists)
    chosen: List[int] = []
    taken = set()
    again = BRIEF["again"]
    while cands and room > 40:
        top = -1
        top_gain = 0.0
        for k, (i, js, _s) in enumerate(cands):
            g = 0.0
            for j in js:
                g += weight[j] * covered[j]
            g *= 1 + 0.1 * (i / n)
            if g > top_gain:
                top_gain = g
                top = k
        if top == -1 or top_gain < best * BRIEF["floor"]:
            break
        i, js, _s = cands.pop(top)
        line = ix.lines[i]
        cost = len(line.text) + 16
        if cost > room:
            continue
        if len(seen) > 0 and line.text[:120].lower() in seen:
            for j in js:
                covered[j] *= again
            continue
        chosen.append(i)
        taken.add(i)
        room -= cost
        for j in js:
            covered[j] *= again
        nxt = ix.lines[i + 1] if i + 1 < n else None
        if (
            nxt is not None
            and nxt.mi == line.mi
            and nxt.bi == line.bi
            and (i + 1) not in taken
            and (len(line.text) < 60 or line.text.endswith(":"))
            and len(nxt.text) + 16 <= room
        ):
            chosen.append(i + 1)
            taken.add(i + 1)
            room -= len(nxt.text) + 16
    if not chosen:
        return ""
    chosen.sort()
    v = view(archive)
    out = [header]
    last = ""
    for i in chosen:
        l = ix.lines[i]
        ref = f"m{l.mi}.{l.bi}"
        if ref != last:
            m = v.msgs[l.mi]
            out.append(f"[{ref}] {label(m, m.blocks[l.bi])}:\n")
            last = ref
        out.append(f"  {l.text}\n")
    text = "".join(out) + footer
    while count(text) > mt and len(out) > 3:
        out.pop()
        text = "".join(out) + footer
    return text

"""Which names to list in the digest, ranked by how likely the session is to use them again.

foldback lists the code names from the conversation's prose and tool inputs,
ranked by how often and how lately they came up. flashfold lists code names,
file paths and file names, reads tool results too (a name the agent only saw in
a file it opened is still one it may need), leaves out names the kept messages
already show, and ranks them with a small model fitted on what real sessions
went on to use after a compaction (bench/fit_names.py, dev split only).
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Sequence, Tuple

from ._memo import memo
from ._find import Finder
from .anchors import EXT_RE, bare_files, identifiers, paths
from .turns import Turn

NAME_FEATURES = (
    "bias", "prose", "input", "result", "user", "recent", "near", "spread", "early", "long", "answer", "path", "file",
)

#: Fitted by bench/fit_names.py on the dev split; see the README's benchmark section.
NAME_WEIGHTS: Tuple[float, ...] = (-3.04, 0.4, 1.2, 0.71, 0.09, 0.28, 1.65, -1.19, 0.22, -0.16, 0.5, 0.36, 0.13)

#: How much of one text is read for names.
TEXT_CAP = 20000
#: Paths longer than this are shown by their last two parts.
PATH_SHOW = 60


class _Stat:
    __slots__ = ("show", "kind", "prose", "input", "result", "user", "answer", "first", "last", "msgs")

    def __init__(self, show: str, kind: int, at: int) -> None:
        self.show = show
        self.kind = kind  # 0 code name, 1 path, 2 file name
        self.prose = 0
        self.input = 0
        self.result = 0
        self.user = 0
        self.answer = 0
        self.first = at
        self.last = at
        self.msgs = 0


def _path_key(p: str) -> Tuple[str, str]:
    parts = [s for s in p.split("/") if s and s not in (".", "..", "~")]
    if len(parts) < 2:
        return "", ""
    short = parts[-2] + "/" + parts[-1]
    return "p:" + short, (p if len(p) <= PATH_SHOW else "…/" + short)


# Escaped newlines and tabs in JSON text ("\\nLean") would otherwise glue an "n" onto the next word.
_ESCAPE = re.compile(r"\\[ntr]")


@memo
def _found(t: str) -> Tuple[Tuple[str, str, int], ...]:
    """The names in one text: (key, how it is shown, kind)."""
    if "\\" in t:
        t = _ESCAPE.sub(" ", t)
    out: List[Tuple[str, str, int]] = [("i:" + w, w, 0) for w in identifiers(t)]
    if "." in t:
        in_paths = set()
        for p in paths(t):
            if "](" in p:  # a Markdown link: [text](url)
                p = p[: p.index("](")]
            key, show = _path_key(p)
            if key:
                out.append((key, show, 1))
            last = p[p.rfind("/") + 1:]
            if EXT_RE.search(last):
                in_paths.add(last)
        for f in bare_files(t):
            if f not in in_paths:
                out.append(("f:" + f, f, 2))
    return tuple(out)


def name_stats(turns: Sequence[Turn]) -> Dict[str, _Stat]:
    stats: Dict[str, _Stat] = {}

    def bump(key: str, show: str, kind: int, at: int, field: str) -> None:
        s = stats.get(key)
        if s is None:
            s = stats[key] = _Stat(show, kind, at)
        elif kind == 1 and len(show) < len(s.show):
            s.show = show
        setattr(s, field, getattr(s, field) + 1)
        if at != s.last or s.msgs == 0:
            s.msgs += 1
        if at > s.last:
            s.last = at

    def add(text: str, at: int, field: str) -> None:
        for key, show, kind in _found(text[:TEXT_CAP] if len(text) > TEXT_CAP else text):
            bump(key, show, kind, at, field)

    for t in turns:
        for a in t.asks:
            add(a.text, a.msg, "user")
        for a in t.notes:
            add(a.text, a.msg, "prose")
        for a in t.answer:
            add(a.text, a.msg, "answer")
        for c in t.calls:
            add(c.text, c.msg, "input")
            if c.r_text:
                add(c.r_text, c.r_msg if c.r_msg >= 0 else c.msg, "result")
    return stats


def name_features(turns: Sequence[Turn], shown: str = "") -> Tuple[List[str], List[str], List[List[float]]]:
    """Every name of the conversation that ``shown`` does not already hold: (keys, how each is shown, measurements)."""
    stats = name_stats(turns)
    first = min((s.first for s in stats.values()), default=0)
    last = max((s.last for s in stats.values()), default=0)
    span = max(1, last - first)
    keys: List[str] = []
    show: List[str] = []
    rows: List[List[float]] = []
    seen = Finder(shown)
    for k, s in stats.items():
        if shown and k[2:] in seen:
            continue
        keys.append(k)
        show.append(s.show)
        rows.append(
            [
                1.0,
                math.log1p(s.prose),
                math.log1p(s.input),
                math.log1p(s.result),
                1.0 if s.user else 0.0,
                (s.last - first) / span,
                math.exp(-(last - s.last) / 40),
                math.log1p(s.msgs),
                (s.first - first) / span,
                math.log(len(s.show)),
                1.0 if s.answer else 0.0,
                1.0 if s.kind == 1 else 0.0,
                1.0 if s.kind == 2 else 0.0,
            ]
        )
    return keys, show, rows


def rank_names(turns: Sequence[Turn], shown: str = "", weights: Sequence[float] = NAME_WEIGHTS) -> List[str]:
    """Names as they should be shown, most likely to be needed first."""
    _, show, rows = name_features(turns, shown)
    scored = []
    for s, x in zip(show, rows):
        z = 0.0
        for a, b in zip(weights, x):
            z += a * b
        scored.append((-z, s))
    scored.sort()
    return [s for _, s in scored]


__all__ = ["NAME_FEATURES", "NAME_WEIGHTS", "name_features", "rank_names"]

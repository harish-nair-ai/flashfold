"""Reading back what compaction cut: by ref (t12, m340, m340.2) or by search."""

from __future__ import annotations

from ._jsmath import js_log

import math
import re
from itertools import islice
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ._js import deep_plain, jre, trim
from .normalize import default_human_text, normalize
from .render import clip, is_digest, share_out
from .stem import stem
from .turns import Turn, build_turns
from .types import Archive, Block, Msg


class View:
    __slots__ = ("msgs", "turns", "outputs", "key")

    def __init__(self, msgs: List[Msg], key: Any) -> None:
        self.msgs = msgs
        self.turns: Optional[List[Turn]] = None
        self.outputs: Optional[Dict[Tuple[int, int], List[_Piece]]] = None
        self.key = key


def archive_key(archive: Archive, full: bool = True) -> Any:
    """What a cached view of an archive is valid for.

    The TypeScript package keys its caches on the number of messages only, so
    a history edited in place (same length, different content) gives stale
    answers. This key also holds the identity of the list and of its first and
    last message, which catches the usual edits at no cost.
    """
    ms = archive.messages
    return (archive.format, full, id(ms), len(ms), id(ms[0]) if ms else 0, id(ms[-1]) if ms else 0)


def view(archive: Archive, full: bool = True) -> View:
    key = archive_key(archive, full)
    v = archive._view
    if v is None or v.key != key:
        v = View(normalize([deep_plain(m) for m in archive.messages] if full else archive.messages, archive.format, full), key)
        archive._view = v
    return v


def label(m: Msg, b: Block) -> str:
    k = b.kind
    if k == "text":
        return "USER" if m.role == "user" else "ASSISTANT" if m.role == "assistant" else "SYSTEM"
    if k == "thinking":
        return "thinking"
    if k == "call":
        return f"call {b.name if b.name is not None else 'tool'}"
    if k == "result":
        return f"result{f' of {b.name}' if b.name is not None else ''}{' (failed)' if b.error is True else ''}"
    if k == "media":
        return "media"
    return b.name or "other"


class _Piece:
    __slots__ = ("mi", "bi", "m", "b")

    def __init__(self, mi: int, bi: int, m: Msg, b: Block) -> None:
        self.mi = mi
        self.bi = bi
        self.m = m
        self.b = b


def _render_pieces(title: str, pieces: Sequence[_Piece], max_chars: int) -> str:
    shown = [p for p in pieces if len(p.b.text) > 0]
    heads = [
        f"[m{p.mi}.{p.bi}] {label(p.m, p.b)}{f' ({len(p.b.text)} chars)' if len(p.b.text) > 400 else ''}: " for p in shown
    ]
    overhead = len(title) + 1
    for h in heads:
        overhead += len(h) + 1
    caps = share_out([len(p.b.text) for p in shown], [1] * len(shown), max(0, max_chars - overhead), 120)
    out = [title]
    for p, h, cap in zip(shown, heads, caps):
        out.append(h + clip(p.b.text, cap, f"m{p.mi}.{p.bi}"))
    return "\n".join(out)


def _outputs(v: View, mi: int, bi: int) -> "List[_Piece]":
    """What the call in this block returned. Ids can repeat, so an output belongs to the latest call before it."""
    if v.outputs is None:
        v.outputs = {}
        calls: Dict[str, Tuple[int, int]] = {}
        unnamed: List[Tuple[int, int]] = []  # calls of the message before that have no id, as in OpenAI's older format
        for m in v.msgs:
            fresh = []
            for i, b in enumerate(m.blocks):
                if b.kind == "call":
                    if b.id:
                        calls[b.id] = (m.index, i)
                    else:
                        fresh.append((m.index, i))
                elif b.kind == "result":
                    at = calls.get(b.id) if b.id else unnamed[0] if len(unnamed) == 1 else None
                    if at is not None:
                        v.outputs.setdefault(at, []).append(_Piece(m.index, i, m, b))
            unnamed = fresh
    return v.outputs.get((mi, bi), [])


NEAR = 300
_SPLIT = jre(r"[\s,;:!?\"'`()[\]{}<>]+")


#: Words that say how a question is asked, not what it is about.
_FILLER = frozenset(
    "a about after all also am an and any are as at be been before being but by can could did do does doing done for from "
    "get got had has have he her him his how i if in into is it its just last me my of on or our out she should so some "
    "than that the their them then there these they this those to up us use used using was we were what when where which "
    "who whose why will with would you your".split()
)
_PLAIN = jre(r"^[a-z]{5,}$")
_HYPHENED = jre(r"^[a-z0-9]+(?:-[a-z0-9]+)+$")
#: Different words looked for in one search.
MAX_TERMS = 64


def _words(query: str) -> List[str]:
    """The different words of a query, each without the punctuation that ends a sentence.

    A hyphenated word is looked for as it is and as its parts, so retry-limit finds "retry limit".
    """
    out: Dict[str, None] = {}
    for t in _SPLIT.split(query):
        t = t.rstrip(".") if len(t.strip(".")) > 0 else ""
        for w in [t, *t.split("-")] if _HYPHENED.match(t) else [t]:
            if len(w) >= 2:
                out[w] = None
    return list(out)


def _root(term: str) -> str:
    """The part a plain word shares with its other forms (retry, retries; configure, configured). Names stay whole."""
    if not _PLAIN.match(term):
        return term
    s = stem(term)
    if s.endswith("y"):
        s = s[:-1]
    return s if len(s) >= 4 else term


def _whole_root(term: str, root: str) -> Any:
    """Matches the word itself in any of its forms, not a longer word that starts the same (retry, but not retrieve)."""
    if not _PLAIN.match(term):
        ending = ""
    elif stem(term) == root + "y":
        ending = r"(?:y|ys|ying|ies|ied|iers?|yings?)"
    else:
        ending = r"[a-z]{0,4}"
    return re.compile(r"(?<![a-z0-9_])" + re.escape(root) + ending + r"(?![a-z0-9_])")


def _search_foldback(v: View, query: str, max_chars: int) -> str:
    q = trim(query.lower())
    terms = list(dict.fromkeys(t for t in _SPLIT.split(q) if len(t) >= 2))
    if not terms:
        return "Give a search query of at least two characters."
    blocks: List[tuple] = []
    for m in v.msgs:
        if m.role == "system":
            continue
        for bi, b in enumerate(m.blocks):
            if len(b.text) == 0 or b.kind == "thinking":
                continue
            if b.kind == "text" and is_digest(b.text):
                continue
            blocks.append((m.index, bi, b.text.lower()))
    firsts = [[lower.find(t) for t in terms] for (_, _, lower) in blocks]
    weight: List[float] = []
    for ti in range(len(terms)):
        df = sum(1 for f in firsts if f[ti] != -1)
        weight.append(0.0 if df == 0 else js_log(1 + len(blocks) / df))
    order = sorted(range(len(terms)), key=lambda ti: -weight[ti])
    hits: List[tuple] = []
    for k, (mi, bi, lower) in enumerate(blocks):
        f = firsts[k]
        whole = 0.0
        for ti in range(len(terms)):
            if f[ti] != -1:
                whole += weight[ti]
        if whole == 0:
            continue
        best = 0.0
        pos = -1
        tried = 0
        for ti in order:
            if f[ti] == -1:
                continue
            tried += 1
            if tried > 2:
                break
            p = f[ti]
            n = 0
            while p != -1 and n < 8:
                near = lower[max(0, p - NEAR) : p + NEAR]
                s = 0.0
                for tj in range(len(terms)):
                    if f[tj] != -1 and terms[tj] in near:
                        s += weight[tj]
                if s > best:
                    best = s
                    pos = p
                p = lower.find(terms[ti], p + len(terms[ti]))
                n += 1
        phrase = lower.find(q) if len(terms) > 1 else -1
        if phrase != -1:
            pos = phrase
        hits.append((best + 0.25 * whole + (2 * whole if phrase != -1 else 0), mi, bi, pos))
    if not hits:
        return f'Nothing in the archive matches "{query}".'
    hits.sort(key=lambda h: (-h[0], -h[1], -h[2]))
    top = hits[:5]
    each = max(160, math.floor((max_chars - 80) / len(top)) - 60)
    out = [f'{len(hits)} block{"" if len(hits) == 1 else "s"} match "{query}". Best {len(top)}:']
    for _score, mi, bi, pos in top:
        m = v.msgs[mi]
        b = m.blocks[bi]
        start = max(0, pos - math.floor(each * 0.3))
        end = min(len(b.text), start + each)
        out.append(
            f"[m{mi}.{bi}] {label(m, b)} ({len(b.text)} chars):\n{'…' if start > 0 else ''}{b.text[start:end]}{'…' if end < len(b.text) else ''}"
        )
    return "\n".join(out)


#: How many blocks a search shows, and how many characters matching words may be apart to count as being together.
SHOWN = 12
TOGETHER = 250
#: Matches of one word looked at in one block.
MATCHES = 200


#: Fewer words than this and a line is mostly its numbers, so another number makes it another line.
FEW = 6
#: Words of a block compared with the ones already shown.
GIST = 50
#: What a code name made of the asked words counts for, next to the same words standing in prose.
NAMED = 2.2
#: Least characters of a block worth showing, with its heading. A small reply shows fewer blocks.
LEAST = 220
_WORD = re.compile(r"\w+")
_NAME = re.compile(r"(?<![a-z0-9])[a-z0-9]+(?:_+[a-z0-9]+)+")


def _gist(text: str, pos: int) -> Any:
    """What a block says from the line of the match on, numbers left out: the same report printed again has the same gist."""
    start = max(text.rfind("\n", 0, pos) + 1, pos - 60)
    if start and text[start - 1].isalnum():
        start = pos
    said = (w.group(0).lower() for w in _WORD.finditer(text, start))
    words = tuple(islice((w for w in said if not any(c.isdigit() for c in w)), GIST))
    return words if len(words) >= FEW else trim(text)


def _different(v: View, hits: Sequence[tuple], most: int) -> List[tuple]:
    """The best hits, without the ones that repeat a better or later one."""
    top: Dict[Any, tuple] = {}
    for hit in hits:
        top.setdefault(_gist(v.msgs[hit[1]].blocks[hit[2]].text, hit[3]), hit)
        if len(top) == most:
            break
    return list(top.values())


def _search(v: View, query: str, max_chars: int, lookups: bool = False) -> str:
    """The places in the archive where the query's rare words stand closest together.

    flashfold's own earlier lookups repeat the query and quote other blocks, so they are searched only when nothing else matches.
    """
    q = trim(query.lower())
    asked = _words(q)
    if not asked:
        return "Give a search query of at least two characters."
    # Filler words match nearly every block, so they are left out while the query says anything else.
    about = ([t for t in asked if t not in _FILLER] or asked)[:MAX_TERMS]
    roots = {_root(t): i for i, t in reversed(list(enumerate(about)))}
    terms = sorted(roots, key=lambda r: roots[r])
    tests = [_whole_root(about[roots[r]], r) for r in terms]
    # Inside a longer name the word is looked for by its root, or as it was asked where the root is too short to mean it.
    inner = [about[roots[r]] if stem(about[roots[r]]) == r + "y" else r for r in terms]
    # System messages before the conversation are always in view; the ones given later can have been folded away.
    head = 0
    while head < len(v.msgs) and v.msgs[head].role == "system":
        head += 1
    found: List[tuple] = []
    df = [0] * len(terms)
    for m in v.msgs[head:]:
        for bi, b in enumerate(m.blocks):
            if not b.text or b.lookup is not lookups or b.kind == "thinking" or (b.kind == "text" and is_digest(b.text)):
                continue
            lower = b.text.lower()
            at: List[tuple] = []
            for ti, t in enumerate(terms):
                if t not in lower:
                    continue
                word = about[roots[t]]
                whole = [(x.start(), ti, 1.0 if x.group(0) == word else 0.8) for x in islice(tests[ti].finditer(lower), MATCHES)]
                if whole:
                    at.extend(whole)
                else:
                    p = lower.find(inner[ti])
                    if p == -1:
                        continue
                    for _ in range(MATCHES):
                        at.append((p, ti, 0.5))
                        p = lower.find(inner[ti], p + len(inner[ti]))
                        if p == -1:
                            break
                df[ti] += 1
            if at:
                at.sort()
                found.append((m.index, bi, lower, at))
    if not found:
        return f'Nothing in the archive matches "{query}".' if lookups else _search(v, query, max_chars, True)
    total = len(found)
    idf = [js_log(1 + total / d) if d else 0.0 for d in df]
    at_root = {r: ti for ti, r in enumerate(terms)}
    hits: List[tuple] = []
    for mi, bi, lower, at in found:
        inside = [0] * len(terms)
        worth = [0.0] * len(terms)
        best = now = 0.0
        pos = end = at[0][0]
        lo = 0
        for x, ti, w in at:
            while x - at[lo][0] > TOGETHER:
                gone = at[lo][1]
                inside[gone] -= 1
                if inside[gone] == 0:
                    now -= worth[gone]
                    worth[gone] = 0.0
                lo += 1
            inside[ti] += 1
            gain = idf[ti] * w
            if gain > worth[ti]:
                now += gain - worth[ti]
                worth[ti] = gain
            if now > best + 1e-9:
                best, pos, end = now, at[lo][0], x
        anywhere: Dict[int, float] = {}
        for _, ti, w in at:
            anywhere[ti] = max(w, anywhere.get(ti, 0.0))
        score = best + 0.25 * sum(idf[ti] * w for ti, w in anywhere.items())
        # A code name made of the words asked for: "first insurance surcharge" is FIRST_INSURANCE_SURCHARGE.
        named = 0.0
        if len(anywhere) > 1 and "_" in lower:
            for n in _NAME.finditer(lower):
                made_of = {at_root[p] for p in map(_root, n.group(0).split("_")) if p in at_root}
                if len(made_of) > 1:
                    said = sum(idf[ti] for ti in made_of)
                    if said > named:
                        named = said
                        pos, end = n.span()
        score += NAMED * named
        phrase = lower.find(q) if len(asked) > 1 else -1
        if phrase != -1:
            score += 2 * sum(idf)
            pos, end = phrase, phrase + len(q)
        hits.append((score, mi, bi, pos, end))
    hits.sort(key=lambda h: (-h[0], -h[1], -h[2]))
    title = f'{len(hits)} block{"" if len(hits) == 1 else "s"} match "{query}". Best '
    room = max_chars - len(title) - 4
    top = _different(v, hits, max(1, min(SHOWN, room // LEAST)))
    blocks = [v.msgs[mi].blocks[bi] for _score, mi, bi, _pos, _end in top]
    names = [f"[m{h[1]}.{h[2]}] {label(v.msgs[h[1]], b)} ({len(b.text)} chars):\n" for h, b in zip(top, blocks)]
    # A short block leaves its room to the longer ones. Three characters are kept for the marks around a part.
    room = max(0, room - sum(len(n) + 3 for n in names))
    sizes = share_out([len(b.text) for b in blocks], [1] * len(top), room, 0)
    out = [f"{title}{len(top)}:"]
    for (_score, _mi, _bi, pos, end), b, name, size in zip(top, blocks, names, sizes):
        start = max(0, min(pos - 40, (pos + end) // 2 - size // 2) if end - pos < size else pos - 40)
        start = max(0, min(start, len(b.text) - size))
        stop = min(len(b.text), start + size)
        out.append(f"{name}{'…' if start > 0 else ''}{b.text[start:stop]}{'…' if stop < len(b.text) else ''}")
    return "\n".join(out)


#: Characters a block's output may take for its headings, on top of the limit for the text.
OUTPUT_HEAD = 80
_REF = jre(r"^\[?\s*([tm])(\d+)(?:\.(\d+))?\s*\]?$", "i")


def _int_opt(v: Any, default: int) -> int:
    if v is None:
        return default
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    except OverflowError:
        return 2**53 if v > 0 else default
    if math.isnan(f):
        return default
    if math.isinf(f):
        return default if f < 0 else 2**53
    return math.floor(f)


def recall(
    archive: Archive,
    request: "Mapping[str, Any] | str | None" = None,
    *,
    ref: Optional[str] = None,
    query: Optional[str] = None,
    offset: Optional[int] = None,
    max_chars: Optional[int] = None,
    human_text: Optional[Callable[[str], str]] = None,
    profile: str = "flashfold",
) -> str:
    """Read back what compaction cut.

    Give a ref from the digest (``t12``, ``m340``, ``m340.2``) or a search
    query, either as keywords or as the tool call's input dict (``ref``,
    ``query``, ``offset``, ``max_chars``/``maxChars``). A bare string is read
    as a ref when it looks like one and as a query otherwise. Returns plain
    text for the model to read; it never raises on bad input.

    With the default ``profile="flashfold"``, a search ranks blocks that hold a
    query word as a whole word first; ``profile="foldback"`` ranks exactly as foldback.
    """
    req: Dict[str, Any] = {}
    if isinstance(request, str):
        req["ref" if _REF.match(trim(request)) else "query"] = request
    elif isinstance(request, Mapping):
        req.update(request)
    if ref is not None:
        req["ref"] = ref
    if query is not None:
        req["query"] = query
    if offset is not None:
        req["offset"] = offset
    if max_chars is not None:
        req["maxChars"] = max_chars
    mc = req.get("maxChars")
    if mc is None:
        mc = req.get("max_chars")
    max_c = max(200, _int_opt(mc, 6000))
    off = max(0, _int_opt(req.get("offset"), 0))
    v = view(archive, profile != "foldback")

    r = req.get("ref")
    if isinstance(r, str) and len(trim(r)) > 0:
        mm = _REF.match(trim(r))
        if mm is None:
            return f'"{r}" is not a ref. Refs look like t12, m340 or m340.2.'
        kind = mm.group(1).lower()
        if max(len(mm.group(2)), len(mm.group(3) or "")) > 15:
            return f"There is no such ref. The archive has {len(v.msgs)} messages."
        a = int(mm.group(2))
        if kind == "t":
            if v.turns is None:
                head = 0
                while head < len(v.msgs) and v.msgs[head].role == "system":
                    head += 1
                base = human_text or default_human_text
                v.turns = build_turns(v.msgs, head, len(v.msgs), lambda t: "" if is_digest(t) else base(t))
            turn = v.turns[a - 1] if 0 <= a - 1 < len(v.turns) else None
            if turn is None:
                return f"There is no turn t{a}. The archive has {len(v.turns)} turns."
            pieces = []
            for mi in range(turn.start, turn.end):
                m = v.msgs[mi]
                for bi, b in enumerate(m.blocks):
                    if b.kind != "thinking":
                        pieces.append(_Piece(mi, bi, m, b))
            return _render_pieces(f"[t{a}] messages {turn.start}-{turn.end - 1}", pieces, max_c)
        m = v.msgs[a] if a < len(v.msgs) else None
        if m is None:
            return f"There is no message m{a}. The archive has {len(v.msgs)} messages."
        if mm.group(3) is None:
            pieces = [_Piece(a, bi, m, b) for bi, b in enumerate(m.blocks)]
            if profile != "foldback":
                pieces += [p for bi in range(len(m.blocks)) for p in _outputs(v, a, bi) if p.mi != a]
            return _render_pieces(f"[m{a}] {m.role}", pieces, max_c)
        bi = int(mm.group(3))
        b = m.blocks[bi] if bi < len(m.blocks) else None
        if b is None:
            return f"Message m{a} has no block {bi}. It has {len(m.blocks)}."
        outs = [p for p in _outputs(v, a, bi) if p.b.text] if profile != "foldback" and off == 0 else []
        # A long call leaves room for its output, and the other way round.
        room = share_out([len(b.text), sum(len(p.b.text) for p in outs)], [1, 1], max_c, 0)[0] if outs else max_c
        end = min(len(b.text), off + room)
        part = f", showing {off}-{end}" if off > 0 or end < len(b.text) else ""
        nxt = f". For the rest, ask again with offset {end}" if end < len(b.text) else ""
        shown = f"[m{a}.{bi}] {label(m, b)}, {len(b.text)} chars{part}{nxt}\n{b.text[off:end]}"
        return f"{shown}\n\n{_render_pieces('Its output:', outs, max_c - end + OUTPUT_HEAD)}" if outs else shown

    qy = req.get("query")
    if isinstance(qy, str) and len(trim(qy)) > 0:
        return (_search_foldback if profile == "foldback" else _search)(v, qy, max_c)
    return "Give a ref from the digest (t12, m340 or m340.2) or a search query."


DESCRIPTION = (
    "Read back earlier parts of this conversation that were folded out of view. Nothing was deleted: every earlier "
    "message, tool call and tool output is kept word for word, and this tool returns it. "
    "Call it whenever you need an exact detail from earlier that you cannot see (file contents, command output, error "
    "text, names, numbers), instead of saying it is missing or guessing. "
    "Pass `ref` with a ref from the digest or brief (t12 for a whole turn, m340 for a message, m340.2 for one block) to "
    "read the original, or `query` to search everything that was folded away. Use `offset` to continue reading a long block."
)

SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "ref": {"type": "string", "description": "A ref from the digest: t12, m340 or m340.2."},
        "query": {
            "type": "string",
            "description": "Words to search the cut content for. A few distinctive ones work best: a file name, a function name, part of an error message.",
        },
        "offset": {"type": "integer", "description": "Characters to skip when continuing a long block."},
        "max_chars": {"type": "integer", "description": "Longest reply in characters. Default 6000."},
    },
}


def recall_tool(format: str = "anthropic", name: str = "recall") -> Dict[str, Any]:
    """The tool definition to hand your model so it can call ``recall``."""
    import copy

    schema = copy.deepcopy(SCHEMA)
    if format == "openai":
        return {"type": "function", "function": {"name": name, "description": DESCRIPTION, "parameters": schema}}
    if format == "responses":
        return {"type": "function", "name": name, "description": DESCRIPTION, "parameters": schema, "strict": False}
    if format == "ai-sdk":
        return {"name": name, "description": DESCRIPTION, "parameters": schema}
    return {"name": name, "description": DESCRIPTION, "input_schema": schema}

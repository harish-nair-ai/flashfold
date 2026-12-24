"""Compaction for a loop that calls the model again and again: an agent, a chat server, a framework adapter.

``compact`` folds whenever a conversation is over budget, so every call would
cut in a new place and the provider's prompt cache would never match. ``fold``
folds only once the messages pass ``trigger``, and always at the same points,
worked out from the history alone. Between two points the messages sent only
grow at the end, which is what a prompt cache needs.

Once anything has been folded away it also puts the brief, the archived lines
that match what the person just asked, in front of their newest message.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Mapping, Optional, Pattern, Sequence, Tuple, Union

from ._js import deep_plain, is_obj, trim
from .brief import rebrief, strip_brief
from .compact import check_format, check_weights, compact, nested_media
from .normalize import default_human_text, detect_format, normalize
from .render import is_digest
from .tokens import estimate_fold_tokens, estimate_tokens
from .types import Archive, FoldResult
from .weights import check_line_weights

OVERHEAD = 4
MEDIA_TOKENS = 1000


class _Meta:
    __slots__ = ("role", "tokens", "said")

    def __init__(self, role: str, tokens: int, said: str) -> None:
        self.role = role
        self.tokens = tokens
        self.said = said


class _Brief:
    __slots__ = ("said", "text", "tokens", "inside", "before")

    def __init__(self, said: Any, text: str, tokens: int) -> None:
        self.said = said
        self.text = text
        self.tokens = tokens
        self.inside: Any = None
        self.before: Any = None


class _Entry:
    __slots__ = ("prefix", "key", "messages", "sources", "tokens", "cut", "archive", "briefs", "uses")

    def __init__(self, prefix: List[Any], key: Any, messages: List[Any], sources: List[int], tokens: int, cut: int, archive: Archive, uses: Tuple[Any, ...] = ()) -> None:
        self.prefix = prefix
        self.key = key
        self.messages = messages
        self.sources = sources
        self.tokens = tokens
        self.cut = cut
        self.archive = archive
        self.briefs: Dict[int, _Brief] = {}
        self.uses = uses  # the caller's functions the key names by id, held so the ids stay theirs


class FoldCache:
    """What ``fold`` keeps between calls: the size of each message and the folds already made.

    The TypeScript package keeps these in WeakMaps keyed on the message
    objects. Python dicts cannot be weakly referenced, so this keeps a strong
    reference to each message it measured and checks identity on every hit,
    bounded by ``max_messages`` and ``max_folds`` (least recently used go
    first). Each folding call has its own; the plain ``fold``
    function shares one.
    """

    def __init__(self, max_messages: int = 200_000, max_folds: int = 64) -> None:
        self.max_messages = max_messages
        self.max_folds = max_folds
        self._lock = threading.Lock()
        # The message and the counter are held next to the result: their ids are only theirs while they live.
        self._meta: "OrderedDict[Tuple[Any, ...], Tuple[Any, Any, _Meta]]" = OrderedDict()
        self._folds: "OrderedDict[Tuple[Any, ...], _Entry]" = OrderedDict()

    def clear(self) -> None:
        with self._lock:
            self._meta.clear()
            self._folds.clear()

    def meta(self, m: Any, fmt: str, count: Callable[[str], int], full: bool = True) -> _Meta:
        if not _has_identity(m):
            return _measure(m, fmt, count, full)
        k = (id(m), id(count), fmt, full)
        with self._lock:
            hit = self._meta.get(k)
            if hit is not None and hit[0] is m and hit[1] is count:
                self._meta.move_to_end(k)
                return hit[2]
        meta = _measure(m, fmt, count, full)
        with self._lock:
            self._meta[k] = (m, count, meta)
            while len(self._meta) > self.max_messages:
                self._meta.popitem(last=False)
        return meta

    def get_fold(self, k: Tuple[Any, ...], history: Sequence[Any]) -> Optional[_Entry]:
        with self._lock:
            e = self._folds.get(k)
            if e is None or not _same_prefix(e.prefix, history):
                return None
            self._folds.move_to_end(k)
            return e

    def put_fold(self, k: Tuple[Any, ...], e: _Entry) -> None:
        with self._lock:
            self._folds[k] = e
            self._folds.move_to_end(k)
            while len(self._folds) > self.max_folds:
                self._folds.popitem(last=False)


_SHARED = FoldCache()


def _has_identity(m: Any) -> bool:
    """True for a message that can be recognised next time: a dict or an SDK object, not a bare string."""
    return m is not None and not isinstance(m, (str, int, float))


def _measure(m: Any, fmt: str, count: Callable[[str], int], full: bool = True) -> _Meta:
    if full:
        m = deep_plain(m)
    nm = normalize([m], fmt, full)[0]
    chars = 0
    media = nested_media(m, nm) if full else 0
    result = False
    texts: List[str] = []
    allt: List[str] = []
    plain = count is estimate_tokens or count is estimate_fold_tokens
    for b in nm.blocks:
        chars += len(b.text)
        if b.kind == "media":
            media += 1
        elif b.kind == "result":
            result = True
        elif b.kind == "text":
            texts.append(b.text)
        if not plain and len(b.text) > 0:
            allt.append(b.text)
    if count is estimate_fold_tokens:
        body = math.ceil(chars / 3)
    elif count is estimate_tokens:
        body = math.ceil(chars / 4)
    else:
        body = count("\n".join(allt))
    return _Meta(nm.role, body + media * MEDIA_TOKENS + OVERHEAD, "\n".join(texts) if nm.role == "user" and not result else "")


def _same(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    try:
        return bool(a == b) and type(a) is type(b)
    except Exception:  # pragma: no cover
        return False


def _same_prefix(prefix: Sequence[Any], history: Sequence[Any]) -> bool:
    if len(history) < len(prefix):
        return False
    for i in range(len(prefix) - 1, -1, -1):
        if not _same(prefix[i], history[i]):
            return False
    return True


def _with_brief(m: Any, brief: str, fmt: str) -> Any:
    m = deep_plain(m)
    if not is_obj(m):
        return m
    c = m.get("content")
    if isinstance(c, str):
        out = dict(m)
        out["content"] = f"{brief}\n\n{c}"
        return out
    if isinstance(c, list):
        part = {"type": "input_text", "text": brief} if fmt == "responses" else {"type": "text", "text": brief}
        out = dict(m)
        out["content"] = [part, *c]
        return out
    return m


def _opt_key(v: Any) -> Any:
    if isinstance(v, Mapping):
        return tuple((k, _opt_key(v[k])) for k in v)
    if isinstance(v, (list, tuple)):
        return tuple(_opt_key(x) for x in v)
    if hasattr(v, "pattern"):
        return ("re", v.pattern, getattr(v, "flags", 0))
    return v


def fold(
    history: Sequence[Any],
    *,
    window: float = 128_000,
    trigger: Optional[float] = None,
    budget: Optional[float] = None,
    brief_tokens: float = 600,
    brief_placement: str = "inside",
    count_tokens: Optional[Callable[[str], int]] = None,
    format: Optional[str] = None,
    tail_share: Optional[float] = None,
    human_text: Optional[Callable[[str], str]] = None,
    state_tools: "str | Pattern[str] | None" = None,
    tail_block_chars: Optional[float] = None,
    recall_tool_name: Union[str, bool, None] = "recall",
    weights: Optional[Mapping[str, float]] = None,
    line_weights: Optional[Mapping[str, Sequence[float]]] = None,
    cache: Optional[FoldCache] = None,
    profile: str = "flashfold",
) -> FoldResult:
    """The messages to send the model for this history.

    Pass the whole history every time, never the messages a previous call returned.
    ``window`` is the model's context window in tokens; folding starts past
    ``trigger`` (default 70% of it) and brings the messages down to ``budget``
    (default 40%). ``brief_tokens=0`` leaves the brief out.
    """
    if isinstance(history, (str, bytes)) or not isinstance(history, Sequence):
        raise TypeError("flashfold: fold() takes a list of messages")
    if brief_placement not in ("inside", "before"):
        raise ValueError("flashfold: brief_placement must be 'inside' or 'before'")
    for name, v in (("window", window), ("trigger", trigger), ("budget", budget), ("brief_tokens", brief_tokens)):
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
            raise ValueError(f"flashfold: {name} must be a finite number, got {v!r}")
    check_weights(weights)
    if line_weights is not None:
        check_line_weights(line_weights)
    history = list(history)
    fmt = check_format(format) or detect_format(history)
    count = count_tokens or estimate_fold_tokens
    win = max(1000, math.floor(window))
    bud = max(64, math.floor(budget if budget is not None else win * 0.4))
    trig = max(math.floor(bud * 1.25), math.floor(trigger if trigger is not None else win * 0.7))
    hard = max(math.floor(win * 0.85), math.floor(trig * 1.1))
    btok = max(0, math.floor(brief_tokens if brief_tokens is not None else 600))
    human = human_text or default_human_text
    fc = cache or _SHARED
    n = len(history)
    tuned = profile != "foldback"
    meta = [fc.meta(m, fmt, count, tuned) for m in history]

    def is_human(i: int) -> bool:
        said = meta[i].said
        return len(said) > 0 and not is_digest(said) and len(trim(human(strip_brief(said)))) > 0

    head = 0
    while head < n and meta[head].role == "system":
        head += 1
    head_tokens = sum(meta[i].tokens for i in range(head))
    if tuned:
        # The system messages stay whatever is folded, so a fold has to come down far enough below the trigger
        # with them included. Otherwise every call would fold again and no prompt cache would match.
        bud = max(64, bud // 4, min(bud, math.floor(trig * 0.8) - head_tokens))
        trig = max(trig, math.floor((head_tokens + bud) * 1.25))
        hard = max(hard, math.floor(trig * 1.1))

    # 1. Where the folds fall, from the history alone.
    p = 0
    size = 0
    for k in range(n):
        size += meta[k].tokens
        if size > trig and k >= head:
            p = k + 1
            size = head_tokens + bud
    if p == 0:
        return FoldResult(messages=list(history), sources=list(range(n)), compacted=False, archive=Archive(format=fmt, messages=list(history)), tokens=size)

    opt_key = (
        fmt,
        bud,
        tail_share,
        tail_block_chars,
        recall_tool_name,
        _opt_key(weights),
        _opt_key(line_weights),
        _opt_key(state_tools),
        profile,
        id(count),
        id(human_text),
    )

    def fold_at(at: int) -> _Entry:
        last = history[at - 1]
        k = (id(last), at, opt_key)
        if _has_identity(last):
            e = fc.get_fold(k, history)
            if e is not None:
                return e
        prefix = history[:at]
        r = compact(
            prefix,
            budget=bud,
            format=fmt,
            force=True,
            tail_share=0.25 if tail_share is None else tail_share,
            count_tokens=count,
            human_text=human_text,
            state_tools=state_tools,
            tail_block_chars=tail_block_chars,
            recall_tool_name=recall_tool_name,
            weights=weights,
            line_weights=line_weights,
            profile=profile,
        )
        tail = r.stats.tail_messages
        tokens = 0
        for m in r.messages:
            tokens += fc.meta(m, fmt, count, tuned).tokens
        e = _Entry(prefix, k, r.messages, r.sources, tokens, at - tail, r.archive, (count, human_text))
        if _has_identity(last):
            fc.put_fold(k, e)
        return e

    def build(at: int) -> Tuple[List[Any], List[int], int, int]:
        entry = fold_at(at)
        base = entry.messages + history[at:]
        messages = list(base)
        sources = list(entry.sources) + list(range(at, n))
        targets: List[int] = []
        if btok > 0:
            for i in range(at - 1, max(entry.cut, head) - 1, -1):
                if is_human(i):
                    targets.append(i)
                    break
            for i in range(at, n):
                if is_human(i):
                    targets.append(i)
        brief_cost: Dict[int, int] = {}
        for h in reversed(targets):
            if h >= at:
                pos = len(entry.messages) + (h - at)
            else:
                pos = entry.sources.index(h) if h in entry.sources else -1
            if pos < 0:
                continue
            b = entry.briefs.get(h)
            if b is None or not _same(b.said, history[h]):
                text = rebrief(
                    entry.archive,
                    human(strip_brief(meta[h].said)),
                    max_tokens=btok,
                    count_tokens=count,
                    visible=base[: pos + 1],
                    recall_tool_name=recall_tool_name,
                    tag="foldback" if profile == "foldback" else "flashfold",
                )
                b = _Brief(history[h], text, count(text) + OVERHEAD if text else 0)
                entry.briefs[h] = b
            if b.tokens == 0:
                continue
            brief_cost[h] = b.tokens
            if brief_placement == "before":
                if b.before is None:
                    b.before = {"role": "user", "content": b.text}
                messages.insert(pos, b.before)
                sources.insert(pos, -1)
            else:
                if b.inside is None:
                    b.inside = _with_brief(messages[pos], b.text, fmt)
                messages[pos] = b.inside
        tokens = entry.tokens
        for h, c in brief_cost.items():
            if h < at:
                tokens += c
        over = -1
        for k in range(at, n):
            tokens += meta[k].tokens + brief_cost.get(k, 0)
            if over == -1 and tokens > hard:
                over = k + 1
        return messages, sources, tokens, over

    # 3. The estimate can miss: where the real size passes `hard`, fold again.
    v = build(p)
    guard = 0
    while guard < 3 and v[3] > p:
        p = v[3]
        v = build(p)
        guard += 1

    return FoldResult(messages=v[0], sources=v[1], compacted=True, archive=Archive(format=fmt, messages=list(history)), tokens=v[2])

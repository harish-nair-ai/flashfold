"""Compaction by rule: system messages, a digest of everything older, then the most recent messages word for word."""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Pattern, Sequence, Union

from ._js import is_obj, stringify, trim
from .brief import strip_brief
from .ledger import build_ledger
from .names import rank_names
from .normalize import default_human_text, detect_format, normalize
from .render import DEFAULT_WEIGHTS, TUNE, clip, is_digest, prepare, render_digest
from .tokens import estimate_tokens
from .turns import build_turns
from .types import FORMATS, SECTION_NAMES, Archive, CompactResult, CompactStats, Msg
from .weights import check_line_weights
from .work import build_work

PROFILES = ("flashfold", "foldback")
#: Share of the digest the code names may take in the flashfold profile (foldback: 0.04).
TUNED_NAMES_WEIGHT = 0.5

DEFAULT_STATE_TOOLS = re.compile(r"todo|plan|checklist", re.I)
#: What one image, document or audio clip is assumed to cost.
MEDIA_TOKENS = 1000

_DIGEST_HEAD = re.compile(r'^<(?:foldback|flashfold) v="1" covered="(\d+)" tail="(\d+)">', re.ASCII)


# --------------------------------------------------------------------- options


def _finite(name: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"flashfold: {name} must be a finite number, got {v!r}")
    return v


def check_weights(weights: Optional[Mapping[str, float]]) -> Dict[str, float]:
    """Section weights merged over the defaults. Unknown sections and negative or non-numeric weights are refused."""
    out = dict(DEFAULT_WEIGHTS)
    if weights is None:
        return out
    if not isinstance(weights, Mapping):
        raise TypeError("flashfold: weights must be a mapping of section name to weight")
    for k, v in weights.items():
        if k not in SECTION_NAMES:
            raise ValueError(f"flashfold: unknown section {k!r} in weights; known: {', '.join(SECTION_NAMES)}")
        if v is None:
            continue
        if _finite(f"weights[{k!r}]", v) < 0:
            raise ValueError(f"flashfold: weights[{k!r}] must not be negative")
        out[k] = v
    return out


def state_pattern(st: "str | Pattern[str] | None") -> Pattern[str]:
    if st is None:
        return DEFAULT_STATE_TOOLS
    if isinstance(st, str):
        return re.compile(st, re.I)
    if isinstance(st, re.Pattern):
        return st
    raise TypeError("flashfold: state_tools must be a regex pattern or a string")


def check_format(fmt: Optional[str]) -> Optional[str]:
    if fmt is None or fmt == "auto":
        return None
    if fmt not in FORMATS:
        raise ValueError(f"flashfold: unknown format {fmt!r}; known: auto, {', '.join(FORMATS)}")
    return fmt


# --------------------------------------------------------------- digest found


class _Found:
    __slots__ = ("index", "covered", "tail", "text")

    def __init__(self, index: int, covered: int, tail: int, text: str) -> None:
        self.index = index
        self.covered = covered
        self.tail = tail
        self.text = text


def _first_text(m: Any) -> str:
    if not is_obj(m):
        return ""
    c = m.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and is_obj(c[0]) and isinstance(c[0].get("text"), str):
        return c[0]["text"]
    return ""


def find_digest(messages: Sequence[Any]) -> Optional[_Found]:
    """The digest a previous ``compact`` call left in the conversation."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if not is_obj(m) or m.get("role") != "user":
            continue
        text = _first_text(m)
        if not is_digest(text):
            continue
        mm = _DIGEST_HEAD.match(text)
        if mm is not None:
            return _Found(i, int(mm.group(1)), int(mm.group(2)), text)
    return None


def digest_body(text: str) -> str:
    nl = text.find("\n")
    body = "" if nl == -1 else text[nl + 1 :]
    for footer in ("</foldback>", "</flashfold>"):
        if body.endswith(footer):
            body = body[: -len(footer)]
            break
    return trim(body)


# --------------------------------------------------------------- shrinking

Ref = Callable[[int], Optional[str]]


def _okeys_items(v: Mapping[str, Any]) -> List[str]:
    from ._js import okeys

    return okeys(v)


def shrink_value(v: Any, cap: int, ref: Optional[str]) -> Any:
    if isinstance(v, str):
        return clip(v, cap, ref) if len(v) > cap else v
    if isinstance(v, list):
        return [shrink_value(x, cap, ref) for x in v]
    if is_obj(v):
        return {k: shrink_value(v[k], cap, ref) for k in _okeys_items(v)}
    return v


def _with(raw: Mapping[str, Any], **kw: Any) -> Dict[str, Any]:
    out = dict(raw)
    for k, val in kw.items():
        out[k] = val
    return out


def _shrink_content(raw: Dict[str, Any], m: Msg, text_cap: int, ref: Ref) -> Dict[str, Any]:
    content = raw.get("content")
    if isinstance(content, str):
        return _with(raw, content=clip(content, text_cap, ref(0))) if len(content) > text_cap else raw
    if not isinstance(content, list):
        return raw
    out = []
    for bi, b in enumerate(content):
        nb = m.blocks[bi] if bi < len(m.blocks) else None
        if is_obj(b) and nb is not None and nb.kind == "text" and len(nb.text) > text_cap and isinstance(b.get("text"), str):
            out.append(_with(b, text=clip(b["text"], text_cap, ref(bi))))
        else:
            out.append(b)
    return _with(raw, content=out)


def _shrink_any(v: Any, cap: int, ref: Optional[str]) -> Any:
    return clip(v, cap, ref) if isinstance(v, str) else shrink_value(v, cap, ref)


def _shrink_responses(raw: Dict[str, Any], m: Msg, block_cap: int, text_cap: int, ref: Ref) -> Any:
    t = raw["type"] if isinstance(raw.get("type"), str) else "message"
    if t == "message":
        return _shrink_content(raw, m, text_cap, ref)
    copy = dict(raw)
    for bi, b in enumerate(m.blocks):
        if len(b.text) <= block_cap:
            continue
        if b.kind == "result":
            for key in ("output", "outputs", "results"):
                if raw.get(key) is not None:
                    copy[key] = _shrink_any(raw[key], block_cap, ref(bi))
        elif b.kind == "call":
            if isinstance(raw.get("arguments"), str):
                copy["arguments"] = (
                    stringify(shrink_value(b.input, block_cap >> 1, ref(bi)))
                    if is_obj(b.input) or isinstance(b.input, list)
                    else clip(raw["arguments"], block_cap, ref(bi))
                )
            for key in ("input", "action", "operation", "code"):
                if raw.get(key) is not None:
                    copy[key] = _shrink_any(raw[key], block_cap >> 1, ref(bi))
    return copy


def _shrink_ai_output(o: Any, cap: int, ref: Optional[str]) -> Any:
    if not is_obj(o) or not isinstance(o.get("type"), str):
        return _shrink_any(o, cap, ref)
    t = o["type"]
    if t in ("text", "error-text"):
        return _with(o, value=clip(o["value"], cap, ref)) if isinstance(o.get("value"), str) else o
    if t == "json":
        return {"type": "text", "value": clip(stringify(o.get("value")) or "", cap, ref)}
    if t == "error-json":
        return {"type": "error-text", "value": clip(stringify(o.get("value")) or "", cap, ref)}
    if t == "content":
        if not isinstance(o.get("value"), list):
            return o
        return _with(
            o,
            value=[_with(v, text=clip(v["text"], cap, ref)) if is_obj(v) and isinstance(v.get("text"), str) else v for v in o["value"]],
        )
    return o


def _shrink_ai_sdk(raw: Dict[str, Any], m: Msg, block_cap: int, text_cap: int, ref: Ref) -> Any:
    content = raw.get("content")
    if not isinstance(content, list):
        return _shrink_content(raw, m, text_cap, ref)
    out = []
    for bi, p in enumerate(content):
        nb = m.blocks[bi] if bi < len(m.blocks) else None
        if not is_obj(p) or nb is None:
            out.append(p)
        elif nb.kind == "text" and len(nb.text) > text_cap and isinstance(p.get("text"), str):
            out.append(_with(p, text=clip(p["text"], text_cap, ref(bi))))
        elif nb.kind == "call" and len(nb.text) > block_cap:
            key = "input" if "input" in p else "args"
            out.append(_with(p, **{key: _shrink_any(p.get(key), block_cap >> 1, ref(bi))}))
        elif nb.kind == "result" and len(nb.text) > block_cap:
            key = "output" if "output" in p else "result"
            out.append(_with(p, **{key: _shrink_ai_output(p.get(key), block_cap, ref(bi))}))
        else:
            out.append(p)
    return _with(raw, content=out)


def shrink_message(raw: Any, m: Msg, block_cap: int, text_cap: int, fmt: str, refs: bool = True) -> Any:
    """A copy of a kept message with oversized tool inputs, results and texts clipped. Thinking is never touched."""
    over = False
    for b in m.blocks:
        if b.kind in ("call", "result") and len(b.text) > block_cap:
            over = True
        elif b.kind == "text" and len(b.text) > text_cap:
            over = True
        if over:
            break
    if not over or not is_obj(raw):
        return raw

    def ref(bi: int) -> Optional[str]:
        return f"m{m.index}.{bi}" if refs else None

    if fmt == "responses":
        return _shrink_responses(raw, m, block_cap, text_cap, ref)
    if fmt == "ai-sdk":
        return _shrink_ai_sdk(raw, m, block_cap, text_cap, ref)
    if m.role == "tool":
        return _with(raw, content=clip(m.blocks[0].text, block_cap, ref(0)))

    copy = dict(raw)
    content = raw.get("content")
    if isinstance(content, str):
        if len(content) > text_cap:
            copy["content"] = clip(content, text_cap, ref(0))
    elif isinstance(content, list):
        out = []
        for bi, b in enumerate(content):
            nb = m.blocks[bi] if bi < len(m.blocks) else None
            if not is_obj(b) or nb is None:
                out.append(b)
            elif nb.kind == "result" and len(nb.text) > block_cap:
                out.append(_with(b, content=clip(nb.text, block_cap, ref(bi))))
            elif nb.kind == "call" and len(nb.text) > block_cap:
                out.append(_with(b, input=shrink_value(b.get("input"), block_cap >> 1, ref(bi))))
            elif nb.kind == "text" and len(nb.text) > text_cap and isinstance(b.get("text"), str):
                out.append(_with(b, text=clip(b["text"], text_cap, ref(bi))))
            else:
                out.append(b)
        copy["content"] = out
    tcs = raw.get("tool_calls")
    if isinstance(tcs, list):
        first = len(m.blocks) - len(tcs) - (1 if is_obj(raw.get("function_call")) else 0)
        new = []
        for k, tc in enumerate(tcs):
            idx = first + k
            nb = m.blocks[idx] if 0 <= idx < len(m.blocks) else None
            if not is_obj(tc) or not is_obj(tc.get("function")) or nb is None or nb.kind != "call":
                new.append(tc)
            elif len(nb.text) <= block_cap or not is_obj(nb.input):
                new.append(tc)
            else:
                args = stringify(shrink_value(nb.input, block_cap >> 1, ref(idx)))
                new.append(_with(tc, function=_with(tc["function"], arguments=args)))
        copy["tool_calls"] = new
    return copy


def _tail_cost(m: Msg, block_cap: int, text_cap: int) -> int:
    c = 8
    for b in m.blocks:
        if b.kind in ("call", "result"):
            c += min(len(b.text), block_cap)
        elif b.kind == "text":
            c += min(len(b.text), text_cap)
        elif b.kind == "media":
            c += MEDIA_TOKENS * 4
        else:
            c += len(b.text)
    return c


def calibrate(msgs: Sequence[Msg], head: int, count: Callable[[str], int]) -> float:
    """Characters per token for a custom counter, measured on a spread of the conversation's own text."""
    step = max(1, (len(msgs) - head) // 48)
    parts: List[str] = []
    for i in range(head, len(msgs), step):
        for b in msgs[i].blocks:
            if len(b.text) > 0:
                parts.append(b.text[:400])
                break
    sample = "\n".join(parts)
    if not sample:
        return 4
    cpt = len(sample) / max(1, count(sample))
    return min(10, max(1, cpt))


# ------------------------------------------------------------------ compact


def compact(
    messages: Sequence[Any],
    *,
    budget: float = 8000,
    tail_share: float = 0.25,
    count_tokens: Optional[Callable[[str], int]] = None,
    human_text: Optional[Callable[[str], str]] = None,
    weights: Optional[Mapping[str, float]] = None,
    line_weights: Optional[Mapping[str, Sequence[float]]] = None,
    recall_tool_name: Union[str, bool, None] = "recall",
    state_tools: "str | Pattern[str] | None" = None,
    archive: Optional[Archive] = None,
    format: Optional[str] = None,
    force: bool = False,
    tail_block_chars: Optional[float] = None,
    profile: str = "flashfold",
) -> CompactResult:
    """Compact a conversation by rule. No model is called, and the same input always gives the same output.

    The result is the system messages, then one user message holding a digest
    of everything older, then the most recent messages word for word.
    Everything that was cut stays in ``result.archive``, where ``recall`` can
    read it back.

    Pass the whole history each time, or the compacted messages plus the
    archive from the previous call. Either way the digest is rebuilt from the
    original messages, never from an older digest.

    ``recall_tool_name=False`` (or None) leaves refs and the recall hint out of the digest.

    ``profile="foldback"`` writes exactly the digest foldback would; the default,
    ``"flashfold"``, gives code names more room and ranks them with a model fitted
    on what real sessions used after a compaction (see ``flashfold.names``).
    """
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise TypeError("flashfold: compact() takes a list of messages")
    budget_i = max(64, math.floor(_finite("budget", budget)))
    ts = min(0.9, max(0.0, _finite("tail_share", tail_share)))
    count = count_tokens or estimate_tokens
    base_human = human_text or default_human_text

    def human(t: str) -> str:
        return "" if is_digest(t) else base_human(strip_brief(t))

    if profile not in PROFILES:
        raise ValueError(f"flashfold: unknown profile {profile!r}; known: {', '.join(PROFILES)}")
    tuned = profile == "flashfold"
    w = check_weights(weights)
    if tuned and (weights is None or weights.get("names") is None):
        w["names"] = TUNED_NAMES_WEIGHT
    if line_weights is not None:
        check_line_weights(line_weights)
    recall_tool: "str | bool" = (
        False if recall_tool_name is None or recall_tool_name is False else ("recall" if recall_tool_name is True else recall_tool_name)
    )
    stp = state_pattern(state_tools)
    fmt_opt = check_format(format)
    if tail_block_chars is not None:
        _finite("tail_block_chars", tail_block_chars)
    if archive is not None and not isinstance(archive, Archive):
        raise TypeError("flashfold: archive must be the Archive a previous call returned (load_archive turns a saved one back)")

    # 1. The full history: the archive plus whatever arrived since the last digest.
    messages = list(messages)
    found = find_digest(messages)
    carried = ""
    if found is not None and archive is not None and len(archive.messages) == found.covered:
        history = list(archive.messages) + messages[found.index + 1 + found.tail :]
    else:
        history = list(messages)
        if found is not None:
            carried = digest_body(found.text)
    fmt = fmt_opt if fmt_opt is not None else (archive.format if archive is not None else detect_format(history))
    msgs = normalize(history, fmt)
    arch = Archive(format=fmt, messages=history)
    n = len(msgs)

    # 2. Sizes.
    head = 0
    while head < n and msgs[head].role == "system":
        head += 1
    input_chars = 0
    media = 0
    for i in range(head, n):
        for b in msgs[i].blocks:
            input_chars += len(b.text)
            if b.kind == "media":
                media += 1
    cpt = calibrate(msgs, head, count) if count_tokens is not None else 4
    input_tokens = math.ceil(input_chars / 4) + media * MEDIA_TOKENS
    out_est = math.ceil(input_chars / cpt) + media * MEDIA_TOKENS
    if out_est <= budget_i and not force:
        return CompactResult(
            messages=list(history),
            digest="",
            archive=arch,
            stats=CompactStats(
                compacted=False,
                messages=n,
                tail_messages=n - head,
                turns=0,
                input_chars=input_chars,
                input_tokens=input_tokens,
                output_tokens=out_est,
                digest_tokens=0,
            ),
        )

    # 3. The recent messages kept word for word.
    budget_chars = math.floor(budget_i * cpt)
    tail_room = math.floor(budget_chars * ts)
    block_cap = max(200, math.floor(tail_block_chars if tail_block_chars is not None else 2000))
    if tail_block_chars is None and TUNE["tailBlockShare"] > 0:
        block_cap = max(200, min(block_cap, math.floor(tail_room * TUNE["tailBlockShare"])))
    text_cap = max(block_cap, budget_chars >> 1)
    call_at: Dict[str, int] = {}
    for i in range(head, n):
        for b in msgs[i].blocks:
            if b.kind == "call" and b.id is not None and b.id not in call_at:
                call_at[b.id] = i
    inf = math.inf
    earliest: List[float] = [inf] * (n + 1)
    for i in range(n - 1, head - 1, -1):
        e = earliest[i + 1]
        for b in msgs[i].blocks:
            if b.kind != "result" or b.id is None:
                continue
            at = call_at.get(b.id)
            if at is not None and at < e:
                e = at
        earliest[i] = e

    def valid_start(i: int) -> bool:
        m = msgs[i]
        if earliest[i] < i:
            return False
        if fmt == "responses" and i > head:
            prev = history[i - 1]
            if is_obj(prev) and prev.get("type") == "reasoning":
                return False
        if m.role == "assistant":
            return True
        if m.role != "user":
            return False
        for b in m.blocks:
            if b.kind == "result":
                return False
        return True

    cut = n
    acc = 0
    for i in range(n - 1, head - 1, -1):
        acc += _tail_cost(msgs[i], block_cap, text_cap)
        if acc > tail_room:
            break
        if valid_start(i):
            cut = i
    if n > head:
        last = msgs[n - 1]
        waiting = last.role != "assistant" or any(b.kind == "call" for b in last.blocks)
        if waiting:
            s = n - 1
            while s > head and not valid_start(s):
                s -= 1
            if valid_start(s) and s < cut:
                cut = s

    # 4. The digest of everything before the cut.
    turns = build_turns(msgs, head, cut, human)
    ledger = build_ledger(turns, stp)
    refs = recall_tool is not False
    tail_raw = [shrink_message(history[i], msgs[i], block_cap, text_cap, fmt, refs) for i in range(cut, n)]
    tail_parts: List[str] = []
    tail_media = 0
    for m in normalize(tail_raw, fmt):
        for b in m.blocks:
            if b.kind == "media":
                tail_media += 1
            elif len(b.text) > 0:
                tail_parts.append(b.text)
    tail_tokens = (count("\n".join(tail_parts)) if tail_parts else 0) + tail_media * MEDIA_TOKENS

    if tuned:
        ledger.terms = rank_names(turns, "\n".join(tail_parts))
    prepared = prepare(turns, ledger, line_weights, refs)
    work = build_work(build_turns(msgs, head, n, human) if cut < n else turns) if w["work"] > 0 else None
    floor_chars = math.floor(budget_chars * 0.25)
    chars = max(floor_chars, budget_chars - math.ceil(tail_tokens * cpt))
    digest = ""
    digest_tokens = 0
    for _round in range(4):
        digest = render_digest(turns, ledger, prepared, chars, w, n, n - cut, recall_tool, carried, work, "flashfold" if tuned else "foldback")
        digest_tokens = count(digest)
        target = max(budget_i - tail_tokens, math.floor(budget_i * 0.25))
        if digest_tokens <= target:
            break
        chars = math.floor(chars * (target / digest_tokens) * 0.97)

    # 5. Assemble.
    out: List[Any] = list(history[:head])
    out.append({"role": "user", "content": digest})
    out.extend(tail_raw)
    return CompactResult(
        messages=out,
        digest=digest,
        archive=arch,
        stats=CompactStats(
            compacted=True,
            messages=n,
            tail_messages=n - cut,
            turns=len(turns),
            input_chars=input_chars,
            input_tokens=input_tokens,
            output_tokens=digest_tokens + tail_tokens,
            digest_tokens=digest_tokens,
        ),
    )

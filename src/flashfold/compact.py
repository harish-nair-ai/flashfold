"""Compaction by rule: system messages, a digest of everything older, then the most recent messages word for word."""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Pattern, Sequence, Set, Tuple, Union

from ._js import deep_plain, is_obj, stringify, trim
from .brief import strip_brief
from .ledger import build_ledger
from .names import rank_names
from .normalize import default_human_text, detect_format, normalize, safe_json, written_part
from .render import DEFAULT_WEIGHTS, TUNE, clip, is_digest, prepare, render_digest, share_out
from .tokens import estimate_tokens
from .turns import build_turns
from .types import FORMATS, SECTION_NAMES, Archive, CompactResult, CompactStats, Msg
from .weights import check_line_weights
from .work import build_work

PROFILES = ("flashfold", "foldback")
#: Share of the digest the code names may take in the flashfold profile (foldback: 0.04).
TUNED_NAMES_WEIGHT = 0.5

#: The digest never takes more than this share of what the conversation held: past it, a line quoted out of
#: context is worth less than another recent message word for word. Only large budgets get there.
DIGEST_OF_INPUT = 0.12
#: One long block may take this share of the budget before it is clipped (never under 2,000 characters).
TAIL_BLOCK_SHARE = 1 / 16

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


def squeeze(text: str, most: float, count: Callable[[str], int]) -> str:
    """A digest cut to ``most`` tokens by leaving out its end. For budgets smaller than its shortest form."""
    nl, last = text.find("\n") + 1, text.rfind("</")
    first, body, footer = text[:nl], text[nl:last], text[last:]
    keep = len(body)
    while keep > 0 and (size := count(first + body[:keep] + footer)) > most:
        keep = min(keep - 1, math.floor(keep * most / size))
    return first + body[:keep] + footer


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


NOT_ITS_ARCHIVE = (
    "flashfold: this archive is not the one the digest in the messages was built from, so going on would lose the original "
    "messages. Pass the archive that the call which made the digest returned, or the whole history without one."
)


def _follows(archive: Archive, kept: Sequence[Any]) -> bool:
    """Whether the messages after a digest are the last ones of this archive. One that starts the same is enough:
    they may have been clipped, and the caller may have put a brief in front of one."""

    def starts(ms: Sequence[Any]) -> List[Tuple[Any, ...]]:
        return [
            (m.role, *((b.kind, strip_brief(b.text)[:40]) for b in m.blocks if b.kind != "thinking"))
            for m in normalize([deep_plain(x) for x in ms], archive.format)
        ]

    if not kept:
        return True
    return any(a == b for a, b in zip(starts(kept), starts(archive.messages[-len(kept) :])))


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


def fit_value(v: Any, cap: int, ref: Optional[str]) -> Any:
    """A tool input cut down to about ``cap`` characters of JSON, whatever its shape: long texts are clipped,
    and long lists and objects keep their first entries and say how many were left out."""
    if isinstance(v, str):
        return clip(v, cap, ref)
    if not isinstance(v, (list, dict)) or not v or len(safe_json(v)) <= cap:
        return v
    where = f", recall {ref}" if ref is not None else ""
    items: List[Tuple[Any, Any]] = list(v.items()) if isinstance(v, dict) else [(None, x) for x in v]
    sizes = [len(safe_json(x)) + (len(str(k)) + 4 if k is not None else 1) for k, x in items]
    # Entries that fit are kept whole; what they leave is shared by the long ones.
    room = max(0, cap - 40 - len(where))
    caps = share_out(sizes, [1] * len(sizes), room, min(48, room))
    kept: List[Tuple[Any, Any]] = []
    used = 0
    for (k, x), size, c in zip(items, sizes, caps):
        if used + min(size, max(c, 24)) > room:
            break
        kept.append((k, x if size <= c else fit_value(x, max(8, c - (size - len(safe_json(x)))), ref)))
        used += min(size, max(c, 24))
    gone = len(items) - len(kept)
    if isinstance(v, dict):
        out = dict(kept)
        if gone:
            out["…"] = f"(+{gone} more{where})"
        return out
    return [x for _, x in kept] + ([f"…(+{gone} more{where})"] if gone else [])


def clip_result(v: Any, text: str, cap: int, ref: Optional[str]) -> Any:
    """A tool result's content clipped to ``cap`` characters of text, with its images and documents left whole."""
    if not isinstance(v, list) or not _media_in(v):
        return clip(text, cap, ref)
    texts = [x["text"] if is_obj(x) and isinstance(x.get("text"), str) else "" for x in v]
    caps = share_out([len(t) for t in texts], [1] * len(texts), cap, 80)
    return [_with(x, text=clip(t, c, ref)) if len(t) > c > 0 else x for x, t, c in zip(v, texts, caps) if not t or c > 0]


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
        elif nb is not None and nb.kind == "other" and len(nb.text) > text_cap:
            out.append({"type": "text", "text": clip(nb.text, text_cap, ref(bi))})
        else:
            out.append(b)
    return _with(raw, content=out)


def _shrink_any(v: Any, cap: int, ref: Optional[str]) -> Any:
    return clip(v, cap, ref) if isinstance(v, str) else shrink_value(v, cap, ref)


def _shrink_responses(raw: Dict[str, Any], m: Msg, block_cap: int, text_cap: int, ref: Ref, tuned: bool = False) -> Any:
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
                    keep = tuned and isinstance(raw[key], list) and _media_in(raw[key])
                    copy[key] = clip_result(raw[key], b.text, block_cap, ref(bi)) if keep else _shrink_any(raw[key], block_cap, ref(bi))
        elif b.kind == "call":
            if isinstance(raw.get("arguments"), str):
                copy["arguments"] = (
                    stringify(_shrink_input(b.input, block_cap, ref(bi), tuned))
                    if is_obj(b.input) or isinstance(b.input, list)
                    else clip(raw["arguments"], block_cap, ref(bi))
                )
            for key in ("input", "action", "operation", "code"):
                if raw.get(key) is not None:
                    copy[key] = fit_value(raw[key], block_cap, ref(bi)) if tuned else _shrink_any(raw[key], block_cap >> 1, ref(bi))
    return copy


def _shrink_input(v: Any, cap: int, ref: Optional[str], tuned: bool) -> Any:
    return fit_value(v, cap, ref) if tuned else shrink_value(v, cap >> 1, ref)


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


def _shrink_ai_sdk(raw: Dict[str, Any], m: Msg, block_cap: int, text_cap: int, ref: Ref, tuned: bool = False) -> Any:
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
            out.append(_with(p, **{key: fit_value(p.get(key), block_cap, ref(bi)) if tuned else _shrink_any(p.get(key), block_cap >> 1, ref(bi))}))
        elif nb.kind == "result" and len(nb.text) > block_cap:
            key = "output" if "output" in p else "result"
            out.append(_with(p, **{key: _shrink_ai_output(p.get(key), block_cap, ref(bi))}))
        else:
            out.append(p)
    return _with(raw, content=out)


def shrink_message(raw: Any, m: Msg, block_cap: int, text_cap: int, fmt: str, refs: bool = True, tuned: bool = False) -> Any:
    """A copy of a kept message with oversized tool inputs, results and texts clipped. Thinking is never touched."""
    over = False
    for b in m.blocks:
        if b.kind in ("call", "result") and len(b.text) > block_cap:
            over = True
        elif b.kind in ("text", "other") and len(b.text) > text_cap:
            over = True
        if over:
            break
    if not over or not is_obj(raw):
        return raw

    def ref(bi: int) -> Optional[str]:
        return f"m{m.index}.{bi}" if refs else None

    if fmt == "responses":
        return _shrink_responses(raw, m, block_cap, text_cap, ref, tuned)
    if fmt == "ai-sdk":
        return _shrink_ai_sdk(raw, m, block_cap, text_cap, ref, tuned)
    if m.role == "tool":
        text = m.blocks[0].text
        return _with(raw, content=clip_result(raw.get("content"), text, block_cap, ref(0)) if tuned else clip(text, block_cap, ref(0)))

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
                new_content = clip_result(b.get("content"), nb.text, block_cap, ref(bi)) if tuned else clip(nb.text, block_cap, ref(bi))
                out.append(_with(b, content=new_content))
            elif nb.kind == "call" and len(nb.text) > block_cap:
                out.append(_with(b, input=_shrink_input(b.get("input"), block_cap, ref(bi), tuned)))
            elif nb.kind == "text" and len(nb.text) > text_cap and isinstance(b.get("text"), str):
                out.append(_with(b, text=clip(b["text"], text_cap, ref(bi))))
            elif nb.kind == "other" and len(nb.text) > text_cap:
                out.append({"type": "text", "text": clip(nb.text, text_cap, ref(bi))})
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
            elif len(nb.text) <= block_cap or not (is_obj(nb.input) or tuned):
                new.append(tc)
            else:
                if is_obj(nb.input) or isinstance(nb.input, list):
                    args = stringify(_shrink_input(nb.input, block_cap, ref(idx), tuned))
                else:
                    args = clip(nb.text, block_cap, ref(idx))
                new.append(_with(tc, function=_with(tc["function"], arguments=args)))
        copy["tool_calls"] = new
    return copy


# ------------------------------------------------------------------ images

_MEDIA_TYPES = frozenset(
    ("computer_screenshot", "image", "document", "audio", "video", "file", "media", "image_url", "file_url", "input_image", "input_file", "input_audio",
     "image-data", "image-url", "image-file-id", "file-data", "file-url", "file-id")
)  # fmt: skip
#: Where a message or a tool result keeps its parts, in every supported format.
_PART_KEYS = ("content", "output", "value")


def _is_media(v: Any) -> bool:
    return is_obj(v) and isinstance(v.get("type"), str) and v["type"] in _MEDIA_TYPES and not isinstance(v.get("text"), str) and written_part(v) is None


def _holds_parts(v: Any) -> bool:
    """False for the AI SDK's plain JSON results, where ``{"type": "file"}`` is a tool's own data."""
    return is_obj(v) and v.get("type") not in ("json", "error-json")


def _media_in(v: Any) -> int:
    """How many images, documents and clips a message holds, tool results included."""
    if isinstance(v, list):
        return sum(map(_media_in, v))
    if _is_media(v):
        return 1
    return sum(_media_in(v[k]) for k in _PART_KEYS if k in v) if _holds_parts(v) else 0


def nested_media(raw: Any, m: Msg) -> int:
    """Media parts inside the tool results of a message, which its text does not show."""
    if not any(b.kind == "result" for b in m.blocks):
        return 0
    return max(0, _media_in(raw) - sum(1 for b in m.blocks if b.kind == "media"))


def _drop_media(raw: Any, m: Msg, drop: int, fmt: str, refs: bool) -> Any:
    """A copy of a message with its first ``drop`` media parts replaced by a line of text that says where they were."""

    def strip(v: Any, bi: int) -> Any:
        nonlocal drop
        # A computer_call_output must hold its screenshot: the API takes no text there.
        if _is_media(v) and drop > 0 and v["type"] != "computer_screenshot":
            drop -= 1
            where = f", it was in m{m.index}.{bi}" if refs else ""
            return {"type": "input_text" if fmt == "responses" else "text", "text": f"[media left out to save room{where}]"}
        if isinstance(v, list):
            return [strip(x, bi) for x in v]
        return _with(v, **{k: strip(v[k], bi) for k in _PART_KEYS if k in v}) if _holds_parts(v) else v

    # Each part of a message is a block of its own; a lone tool result is block 0.
    if isinstance(raw.get("content"), list) and (fmt == "ai-sdk" or raw.get("role") != "tool"):
        return _with(raw, content=[strip(p, bi) for bi, p in enumerate(raw["content"])])
    return strip(raw, 0)


def _tail_cost(m: Msg, block_cap: int, text_cap: int) -> int:
    c = 8
    for b in m.blocks:
        if b.kind in ("call", "result"):
            c += min(len(b.text), block_cap)
        elif b.kind in ("text", "other"):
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
    _digest_only: bool = False,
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
    lead: Optional[List[Any]] = None
    if found is not None and archive is not None and len(archive.messages) == found.covered:
        if tuned and not _follows(archive, messages[found.index + 1 : found.index + 1 + found.tail]):
            raise ValueError(NOT_ITS_ARCHIVE)
        history = list(archive.messages) + messages[found.index + 1 + found.tail :]
        lead = messages[: found.index] if tuned else None
    elif tuned and found is not None and archive is not None:
        raise ValueError(NOT_ITS_ARCHIVE)
    else:
        history = list(messages)
        if found is not None:
            carried = digest_body(found.text)
    fmt = fmt_opt if fmt_opt is not None else (archive.format if archive is not None else detect_format(history))
    # Messages can be SDK objects. What is read and clipped is their plain form; what is kept whole is the object itself.
    plain = [deep_plain(m) for m in history] if tuned else history
    msgs = normalize(plain, fmt, tuned)
    arch = Archive(format=fmt, messages=history)
    n = len(msgs)

    # 2. Sizes.
    head = 0
    while head < n and msgs[head].role == "system":
        head += 1
    if lead is None:
        lead = list(history[:head])  # the caller's system messages, which may have changed since the archive was made
    input_chars = 0
    media = 0
    for i in range(head, n):
        for b in msgs[i].blocks:
            input_chars += len(b.text)
            if b.kind == "media":
                media += 1
        if tuned:
            media += nested_media(plain[i], msgs[i])
    cpt = calibrate(msgs, head, count) if count_tokens is not None else 4
    input_tokens = math.ceil(input_chars / 4) + media * MEDIA_TOKENS
    out_est = math.ceil(input_chars / cpt) + media * MEDIA_TOKENS
    if out_est <= budget_i and not force:
        return CompactResult(
            messages=lead + history[head:],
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
            sources=list(range(n)),
        )

    # Instructions given in the middle of the conversation stay in force, so they are kept beside the digest:
    # the newest first, each text once, in up to a quarter of the budget.
    rules: List[Tuple[int, Any]] = []
    if tuned:
        room_left = budget_i // 4
        seen_rules = set()
        for i in range(n - 1, head - 1, -1):
            if msgs[i].role != "system":
                continue
            text = "\n".join(b.text for b in msgs[i].blocks)
            if not text or text in seen_rules:
                continue
            seen_rules.add(text)
            size = count(text)
            raw = plain[i]
            if size > room_left:
                if room_left < 100:
                    break
                cap = math.floor(room_left * cpt * 0.9)
                raw = shrink_message(raw, msgs[i], cap, cap, fmt, recall_tool is not False, tuned)
                size = room_left
            rules.append((i, history[i] if raw is plain[i] else raw))
            room_left -= size
        rules.reverse()
        # ponytail: also set aside for rules that end up inside the kept messages; exact accounting if that ever costs much
        budget_i = max(64, budget_i - (budget_i // 4 - room_left))

    # 3. The recent messages kept word for word.
    budget_chars = math.floor(budget_i * cpt)
    tail_room = math.floor(budget_chars * ts)
    if tuned and ts > 0:
        tail_room = max(tail_room, budget_chars - math.floor(input_chars * DIGEST_OF_INPUT))

    # Tokens held back for the digest: a quarter of the budget, or less when the history is too short to need it.
    reserve = math.floor(budget_i * 0.25)
    if tuned and ts > 0:
        reserve = min(reserve, max(300, math.ceil(input_chars * DIGEST_OF_INPUT / cpt)))

    def caps_for(room: int) -> Tuple[int, int]:
        if tail_block_chars is not None:
            cap = max(200, math.floor(tail_block_chars))
        else:
            cap = max(2000, math.floor(budget_chars * TAIL_BLOCK_SHARE)) if tuned else 2000
            if TUNE["tailBlockShare"] > 0:
                cap = max(200, min(cap, math.floor(room * TUNE["tailBlockShare"])))
        return cap, max(cap, budget_chars >> 1)

    # Which message holds the call each result answers. Some servers use the same ids again in every step,
    # so a result belongs to the latest call before it.
    call_at: Dict[str, int] = {}
    made_at: Dict[Tuple[int, int], int] = {}
    for i in range(head, n):
        for bi, b in enumerate(msgs[i].blocks):
            if b.id is None:
                continue
            if b.kind == "call" and (tuned or b.id not in call_at):
                call_at[b.id] = i
            elif b.kind == "result" and b.id in call_at:
                made_at[i, bi] = call_at[b.id]
    # Calls of the last step whose results have not arrived yet: those results come after this call returns.
    open_from = n
    if tuned:
        i = n - 1
        done: Set[Optional[str]] = set()
        while i >= head and any(b.kind == "result" for b in msgs[i].blocks):
            done.update(b.id for b in msgs[i].blocks if b.kind == "result")
            i -= 1
        while i >= head and msgs[i].role == "assistant":
            if any(b.kind == "call" and b.id is not None and b.id not in done for b in msgs[i].blocks):
                open_from = i
            i -= 1
    inf = math.inf
    earliest: List[float] = [inf] * (n + 1)
    earliest[n] = open_from if open_from < n else inf
    for i in range(n - 1, head - 1, -1):
        e = earliest[i + 1]
        for bi, b in enumerate(msgs[i].blocks):
            if b.kind != "result" or b.id is None:
                continue
            at = made_at.get((i, bi)) if tuned else call_at.get(b.id)
            if at is not None and at < e:
                e = at
        earliest[i] = e

    def valid_start(i: int) -> bool:
        m = msgs[i]
        if earliest[i] < i:
            return False
        if fmt == "responses" and i > head:
            prev = plain[i - 1]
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

    def nested(i: int) -> int:
        return nested_media(plain[i], msgs[i]) if tuned else 0

    def find_cut(room: int, block_cap: int, text_cap: int) -> int:
        cut = n
        if _digest_only:
            return cut
        acc = 0
        for i in range(n - 1, head - 1, -1):
            acc += _tail_cost(msgs[i], block_cap, text_cap) + nested(i) * MEDIA_TOKENS * 4
            if acc > room:
                break
            if valid_start(i):
                cut = i
        if n > head:
            last = msgs[n - 1]
            waiting = last.role != "assistant" or open_from < n or any(b.kind == "call" for b in last.blocks)
            if waiting:
                s = n - 1
                while s > head and not valid_start(s):
                    s -= 1
                if valid_start(s) and s < cut:
                    cut = s
        return cut

    refs = recall_tool is not False

    def keep_tail(cut: int, block_cap: int, text_cap: int, drop: int = 0) -> Tuple[List[Any], List[str], int, int]:
        """The kept messages, their text, their size in tokens, and how many media parts they hold."""
        raws: List[Any] = []
        media_left = 0
        for i in range(cut, n):
            raw = plain[i]
            if tuned:
                has = left = _media_in(raw)
                if has and drop:
                    raw = _drop_media(raw, msgs[i], min(has, drop), fmt, refs)
                    left = _media_in(raw)
                    drop -= has - left
                media_left += left
            raw = shrink_message(raw, msgs[i], block_cap, text_cap, fmt, refs, tuned)
            raws.append(history[i] if raw is plain[i] else raw)
        parts: List[str] = []
        plain_media = 0
        for m in normalize(raws, fmt, tuned):
            for b in m.blocks:
                if b.kind == "media":
                    plain_media += 1
                elif len(b.text) > 0:
                    parts.append(b.text)
        held = media_left if tuned else plain_media
        return raws, parts, (count("\n".join(parts)) if parts else 0) + held * MEDIA_TOKENS, held

    def fit_tail(cut: int, block_cap: int, text_cap: int, most: float) -> Tuple[List[Any], List[str], int]:
        """``keep_tail``, held to ``most`` tokens: older media go first, then long blocks are clipped harder."""
        raws, parts, tokens, held = keep_tail(cut, block_cap, text_cap)
        if not tuned or tokens <= most:
            return raws, parts, tokens
        drop = max(0, held - math.floor(most / 2 / MEDIA_TOKENS))
        while True:
            raws, parts, tokens, _ = keep_tail(cut, block_cap, text_cap, drop)
            if tokens <= most or block_cap <= 24:
                return raws, parts, tokens
            shrink = min(0.8, most / tokens)
            block_cap = max(24, math.floor(block_cap * shrink))
            text_cap = max(24, math.floor(text_cap * shrink))

    block_cap, text_cap = caps_for(tail_room)
    cut = find_cut(tail_room, block_cap, text_cap)
    tail_raw, tail_parts, tail_tokens = fit_tail(cut, block_cap, text_cap, budget_i - reserve)

    # 4. The digest of everything before the cut.
    whole = build_turns(msgs, head, n, human) if w["work"] > 0 else None

    def digest_before(cut: int, parts: List[str], tokens: int) -> Tuple[str, int, int]:
        turns = build_turns(msgs, head, cut, human)
        ledger = build_ledger(turns, stp)
        if tuned:
            ledger.terms = rank_names(turns, "\n".join(parts))
        prepared = prepare(turns, ledger, line_weights, refs)
        work = build_work(whole if cut < n and whole is not None else turns) if w["work"] > 0 else None
        least = min(reserve, max(64, budget_i - tokens)) if tuned else reserve
        chars = max(math.floor(least * cpt) if tuned else math.floor(budget_chars * 0.25), budget_chars - math.ceil(tokens * cpt))
        text = ""
        size = 0
        for _round in range(4):
            text = render_digest(turns, ledger, prepared, chars, w, n, n - cut + sum(i < cut for i, _ in rules), recall_tool, carried, work, "flashfold" if tuned else "foldback")
            size = count(text)
            target = max(budget_i - tokens, least)
            if size <= target:
                break
            chars = math.floor(chars * (target / size) * 0.97)
        if tuned and size > target:
            text = squeeze(text, target, count)
            size = count(text)
        return text, size, len(turns)

    digest, digest_tokens, n_turns = digest_before(cut, tail_parts, tail_tokens)
    if tuned and ts > 0:
        # Room the digest had no use for goes to more of the recent messages.
        for _round in range(2):
            if cut <= head or budget_i - tail_tokens - digest_tokens < budget_i * 0.08:
                break
            room = budget_i - digest_tokens
            caps = caps_for(math.floor(room * cpt))
            more = find_cut(math.floor(room * cpt), *caps)
            if more >= cut and caps == (block_cap, text_cap):
                break
            raws, parts, tokens = fit_tail(more, *caps, room)
            if tokens <= tail_tokens:
                break
            block_cap, text_cap = caps
            cut, tail_raw, tail_parts, tail_tokens = more, raws, parts, tokens
            digest, digest_tokens, n_turns = digest_before(cut, tail_parts, tail_tokens)

    # 5. Assemble.
    out: List[Any] = list(lead)
    out.append({"role": "user", "content": digest})
    moved = [(i, raw) for i, raw in rules if i < cut]
    out.extend(raw for _, raw in moved)
    out.extend(tail_raw)
    return CompactResult(
        messages=out,
        digest=digest,
        archive=arch,
        stats=CompactStats(
            compacted=True,
            messages=n,
            tail_messages=n - cut,
            turns=n_turns,
            input_chars=input_chars,
            input_tokens=input_tokens,
            output_tokens=digest_tokens + tail_tokens,
            digest_tokens=digest_tokens,
        ),
        sources=[*(i if i < head else -1 for i in range(len(lead))), -1, *(i for i, _ in moved), *range(cut, n)],
    )

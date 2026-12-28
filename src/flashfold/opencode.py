"""What the OpenCode plugin runs: a digest in place of the older messages of a request, and reading back from the session.

OpenCode keeps every message, also the ones it summarized itself. Refs count along that full list when it is given, so
they hold however often the session is folded or compacted.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Tuple

from ._js import is_obj
from .claude_plugin import ASIDE_SHARE, TAIL_SHARE, write_digest
from .compact import DIGEST_OF_INPUT
from .pi_extension import TOOL, answer_from
from .render import clip
from .tokens import estimate_tokens

#: Stands in for a request the digest does not speak of, so that the turns after it keep their numbers.
GONE = "(gone)"
_GONE_LINE = re.compile(r"^\[t\d+\] USER: \(gone\)\n", re.M)

Message = Dict[str, Any]


def _parts(m: Message) -> List[Message]:
    parts = m.get("parts")
    return [p for p in parts if is_obj(p)] if isinstance(parts, list) else []


def _info(m: Message) -> Message:
    info = m.get("info")
    return info if is_obj(info) else {}


def _texts(m: Message) -> List[Message]:
    return [p for p in _parts(m) if p.get("type") == "text" and isinstance(p.get("text"), str) and p["text"] and not p.get("ignored")]


def _calls(m: Message) -> List[Tuple[Message, Message, str]]:
    """Each tool part with its state and what came back."""
    out = []
    for p in _parts(m):
        state = p.get("state")
        if p.get("type") == "tool" and isinstance(p.get("tool"), str) and is_obj(state):
            back = state.get("error") if state.get("status") == "error" else state.get("output")
            if not isinstance(back, str):
                back = "" if state.get("status") == "completed" else "[interrupted]"
            out.append((p, state, back))
    return out


def _convert(m: Message) -> List[Message]:
    """A message as the model saw it: one, or two when it holds calls."""
    role = _info(m).get("role")
    if role == "user":
        said = [p["text"] for p in _texts(m)]
        said += [f"[file: {p['filename']}]" for p in _parts(m) if p.get("type") == "file" and isinstance(p.get("filename"), str)]
        return [{"role": "user", "content": "\n".join(said)}]
    if role != "assistant":
        return []
    content: List[Message] = [{"type": "text", "text": p["text"]} for p in _texts(m)]
    results: List[Message] = []
    for n, (p, state, back) in enumerate(_calls(m)):
        call = f"{_info(m).get('id')}.{n}"
        content.append({"type": "tool_use", "id": call, "name": p["tool"], "input": state.get("input") or {}})
        results.append({"type": "tool_result", "tool_use_id": call, "content": back, "is_error": state.get("status") != "completed"})
    return [{"role": "assistant", "content": content}, *([{"role": "user", "content": results}] if results else [])]


def _blank(m: Message) -> Message:
    return {"role": m["role"], "content": GONE if m["role"] == "user" and isinstance(m["content"], str) and m["content"] else ""}


def _size(m: Message) -> int:
    return sum(len(p["text"]) for p in _texts(m)) + sum(len(json.dumps(s.get("input"), ensure_ascii=False)) + len(back) for _, s, back in _calls(m))


def _request(m: Message) -> str:
    """What the user typed: not what OpenCode adds to a message or writes in the user's name."""
    return "\n".join(p["text"] for p in _texts(m) if not p.get("synthetic")) if _info(m).get("role") == "user" else ""


def _read(data: bytes) -> Tuple[Message, List[Message]]:
    try:
        ask = json.loads(data)
    except (ValueError, RecursionError):
        raise ValueError("the request on stdin is not JSON") from None
    messages = ask.get("messages") if is_obj(ask) else None
    if not isinstance(messages, list) or not messages or not all(is_obj(m) for m in messages):
        raise ValueError("the request on stdin has no messages")
    return ask, messages


def _history(ask: Message, messages: List[Message]) -> List[Message]:
    """The whole session when it was sent along and holds these messages, or else the messages alone."""
    stored = ask.get("stored")
    if not isinstance(stored, list) or not all(is_obj(m) for m in stored):
        return messages
    ids = {_info(m).get("id") for m in stored}
    return stored if all(_info(m).get("id") in ids for m in messages if _convert(m)) else messages


def answer_fold(data: bytes, *, budget: float = 40000) -> Dict[str, Any]:
    """A digest of the older ``messages`` of a request, and the index of the first one that stays."""
    ask, messages = _read(data)
    n = len(messages)
    sizes = [_size(m) for m in messages]
    before = math.ceil(sum(sizes) / 4)
    room = max(400, math.floor(budget))
    aside = max(40, math.floor(room * ASIDE_SHARE))
    history = _history(ask, messages)
    asked = next((i for i in range(n - 1, -1, -1) if _request(messages[i])), None)

    def cut_for(tokens: float) -> int:
        """The earliest message from which the rest fits. The newest one always stays: the model has not read it yet."""
        keep, held = n - 1, sizes[-1]
        while keep > 1 and held + sizes[keep - 1] <= tokens * 4:
            keep -= 1
            held += sizes[keep]
        return keep

    def digest_for(keep: int) -> str:
        folded = messages[:keep]
        opening = [
            "The earlier part of this conversation, folded by flashfold. The messages after this one are the latest, word for word.",
            f'To read an original, call the {TOOL} tool with a ref such as "m12" from the digest, or a query.',
        ]
        # What OpenCode summarized is no longer in the request, so its summary is all there is of it.
        summaries = [m for m in folded if _info(m).get("role") == "assistant" and _info(m).get("summary") is True]
        for m in summaries:
            opening.append("OpenCode's own summary of what came before:\n" + clip("\n".join(p["text"] for p in _texts(m)), room))
        tell = {id(m): m for m in folded if m not in summaries}
        if history is not messages:
            by_id = {_info(m).get("id"): m for m in tell.values()}
            tell = {id(h): by_id[_info(h).get("id")] for h in history if _info(h).get("id") in by_id}
        older = [c for h in history for c in (_convert(tell[id(h)]) if id(h) in tell else map(_blank, _convert(h)))]
        while older and older[-1]["content"] in ("", GONE):
            older.pop()
        request = _request(messages[asked]) if asked is not None and asked < keep else ""
        text = write_digest(older, room, opening=opening, request=request, held=math.ceil(sum(sizes[keep:]) / 4), recall_tool=TOOL)
        return _GONE_LINE.sub("", text)

    if n < 2 or not any(sizes[:-1]):
        raise ValueError("there is nothing to fold before the newest message")
    # A short history needs only a short digest, which leaves more room for the latest messages.
    keep = cut_for(max(room * TAIL_SHARE, room - 2 * aside - before * DIGEST_OF_INPUT))
    digest = digest_for(keep)
    more = cut_for(room - estimate_tokens(digest))
    if more < keep and any(sizes[:more]):
        keep = more
        digest = digest_for(keep)
    return {"digest": digest, "keep": keep, "tokens_before": before, "tokens_after": math.ceil((len(digest) + sum(sizes[keep:])) / 4)}


def answer_recall(data: bytes) -> Dict[str, Any]:
    """The originals a ref names, or what a query finds, anywhere in the session."""
    ask, messages = _read(data)
    return answer_from(ask, [c for m in messages for c in _convert(m)])

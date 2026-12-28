"""What the Claude Code plugin runs when a session is compacted.

Claude Code hands a ``session.compact`` hook the conversation as it stands. The
answer says which of those messages stay word for word and gives a digest of
everything before them. The digest is built from the session's transcript file,
which still holds every original message, so a tenth compaction reads as well as
the first and its refs open in the MCP server's ``recall``.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ._js import is_obj
from .brief import rebrief
from .claude_code import convert, parse_records
from .compact import DIGEST_OF_INPUT, compact
from .normalize import default_human_text, text_of
from .render import clip
from .tokens import estimate_tokens
from .types import Archive

#: The share of the budget the latest messages get before the digest has said how much it needs.
TAIL_SHARE = 0.35
#: The most of the budget each of the newest request, the instructions and the lines that match them may take.
ASIDE_SHARE = 0.12

Pos = List[Optional[int]]


def _ids(m: Dict[str, Any], key: str) -> List[str]:
    return [c["tool_use_id"] for c in m.get(key) or [] if is_obj(c) and isinstance(c.get("tool_use_id"), str)]


def _read_request(data: bytes) -> Tuple[List[Dict[str, Any]], str]:
    try:
        ask = json.loads(data)
    except (ValueError, RecursionError):
        raise ValueError("the request on stdin is not JSON") from None
    messages = ask.get("messages") if is_obj(ask) else None
    if not isinstance(messages, list) or not messages:
        raise ValueError("the request on stdin has no messages")
    for m in messages:
        if not is_obj(m) or m.get("role") not in ("user", "assistant") or not isinstance(m.get("text"), str):
            raise ValueError("the request on stdin holds something that is not a message")
    said = ask.get("instructions")
    return messages, said.strip() if isinstance(said, str) else ""


def _size(m: Dict[str, Any]) -> int:
    """Characters of a message as Claude reads it. A result is counted where it stands, not again at its call."""
    n = len(m["text"])
    for c in m.get("toolUses") or []:
        n += len(json.dumps(c.get("input"), ensure_ascii=False))
    for r in m.get("toolResults") or []:
        n += len(r.get("text") or "")
    return n


def _locate(messages: Sequence[Dict[str, Any]], history: Sequence[Dict[str, Any]], at: Dict[str, int]) -> Pos:
    """For each message of the hook, the message of the transcript it is part of; None where there is none."""
    where: Pos = [at.get(m["handle"]) if isinstance(m.get("handle"), str) else None for m in messages]
    calls: Dict[str, int] = {}
    results: Dict[str, int] = {}
    texts: Dict[str, List[int]] = {}
    for i, h in enumerate(history):
        content = h["content"]
        for b in content if isinstance(content, list) else [{"type": "text", "text": content}]:
            if not is_obj(b):
                continue
            if b.get("type") == "tool_use":
                calls[str(b.get("id"))] = i
            elif b.get("type") == "tool_result":
                results[str(b.get("tool_use_id"))] = i
            elif b.get("type") == "text" and isinstance(b.get("text"), str):
                texts.setdefault(b["text"], []).append(i)
    before = len(history)
    for k in range(len(messages) - 1, -1, -1):  # from the end, so that "continue" said ten times finds its own place
        m = messages[k]
        if where[k] is None:
            found = [calls[i] for i in _ids(m, "toolUses") if i in calls] or [results[i] for i in _ids(m, "toolResults") if i in results]
            if found:
                where[k] = found[0]
            elif m["text"]:
                where[k] = next((i for i in reversed(texts.get(m["text"], [])) if i <= before), None)
        w = where[k]
        if w is not None:
            before = min(before, w)
    return where


def _starts(messages: Sequence[Dict[str, Any]], where: Pos) -> List[int]:
    """The places a kept part may begin: no result without its call, no answer of the model cut in two."""
    out = []
    made: Dict[str, int] = {}
    for k, m in enumerate(messages):
        for i in _ids(m, "toolUses"):
            made[i] = k
    earliest = len(messages)  # the first call that something from here on answers
    for k in range(len(messages) - 1, -1, -1):
        m = messages[k]
        for i in _ids(m, "toolResults"):
            earliest = min(earliest, made.get(i, -1))
        if where[k] is not None and earliest >= k and not _ids(m, "toolResults") and (k == 0 or where[k - 1] != where[k]):
            out.append(k)
    out.reverse()
    return out


def _open_call(messages: Sequence[Dict[str, Any]]) -> Optional[int]:
    """The first call still waiting for its result, which must stay for that result to answer."""
    done = {i for m in messages for i in _ids(m, "toolResults")}
    k = len(messages) - 1
    first = None
    while k >= 0 and (messages[k]["role"] == "assistant" or _ids(messages[k], "toolResults")):
        if any(i not in done for i in _ids(messages[k], "toolUses")):
            first = k
        k -= 1
    return first


def _newest_request(history: Sequence[Dict[str, Any]]) -> str:
    for h in reversed(history):
        if h["role"] == "user" and not (isinstance(h["content"], list) and any(is_obj(b) and b.get("type") == "tool_result" for b in h["content"])):
            said = default_human_text(text_of(h["content"]))
            if said:
                return said
    return ""


def write_digest(
    older: List[Dict[str, Any]],
    room: int,
    *,
    opening: Sequence[str],
    instructions: str = "",
    request: str = "",
    held: int = 0,
    recall_tool: str = "recall",
) -> str:
    """The digest of ``older`` with what goes in front of it, in ``room`` tokens less the ``held`` ones."""
    aside = max(40, math.floor(room * ASIDE_SHARE))
    parts = list(opening)
    if instructions:
        parts.append("The user asked this compaction to mind: " + clip(instructions, aside * 4))
    if request:
        parts.append("The user's newest request, word for word:\n" + clip(request, aside * 4))
    if instructions and older:
        lines = rebrief(Archive(format="anthropic", messages=older), instructions[:4000], max_tokens=aside, recall_tool_name=recall_tool)
        if lines:
            parts.append(lines)
    left = room - estimate_tokens("\n\n".join(parts)) - held
    if older:
        parts.append(compact(older, budget=max(300, left), force=True, format="anthropic", recall_tool_name=recall_tool, _digest_only=True).digest)
    return "\n\n".join(parts)


def compact_session(messages: List[Dict[str, Any]], jsonl: str, *, budget: float = 40000, session: str = "", instructions: str = "") -> Dict[str, Any]:
    """``messages`` as Claude Code's hook has them and the text of the transcript they come from."""
    history, at = convert(parse_records(jsonl))
    if not history:
        raise ValueError("the transcript holds no messages")
    where = _locate(messages, history, at)
    known = [m["text"] or m.get("toolUses") or m.get("toolResults") for m in messages]
    found = sum(1 for k, w in zip(known, where) if k and w is not None)
    if found == 0 or found * 2 < sum(1 for k in known if k) - 1:  # the first may be an earlier digest or summary
        raise ValueError("the transcript is not the one these messages come from")

    sizes = [_size(m) for m in messages]
    before = math.ceil(sum(sizes) / 4)
    # A session that would fit is still being compacted because someone asked, so it gets at least a third smaller.
    room = max(400, min(math.floor(budget), max(1000, before * 2 // 3)))
    n = len(messages)
    starts = [*_starts(messages, where), n]
    waiting = _open_call(messages)
    last = max((s for s in starts if waiting is None or s <= waiting), default=0)

    def cut_for(tokens: float) -> int:
        """The earliest start whose messages fit, or the last one there is."""
        best, held, k = last, 0, n
        for s in reversed(starts):
            while k > s:
                k -= 1
                held += sizes[k]
            if held > tokens * 4:
                break
            best = min(best, s)
        return best

    aside = max(40, math.floor(room * ASIDE_SHARE))
    # Messages of the file that the conversation no longer holds: the user went back and took another way. They stay in
    # the history, so that refs to later messages hold, but the digest does not speak of them.
    here = {w for w in where if w is not None}
    rows = set(at.values())
    first = min(here)
    live = [{"role": h["role"], "content": ""} if i > first and i in rows and i not in here else h for i, h in enumerate(history)]

    def digest_for(keep: int) -> str:
        upto = where[keep] if keep < n else len(history)
        older = live[:upto]
        opening = [
            "This conversation continues from an earlier part that flashfold compacted. "
            + ("The messages after this one are the latest, word for word. " if keep < n else "")
            + "Carry on from where it stopped, without a recap.",
            f'To read an original, call flashfold\'s recall tool with session "{session}" and a ref such as "m12" from the digest, or a query.',
        ]
        request = _newest_request(live)
        return write_digest(
            older,
            room,
            opening=opening,
            instructions=instructions,
            request=request if request == _newest_request(older) else "",
            held=math.ceil(sum(sizes[keep:]) / 4),
        )

    # A short history needs only a short digest, which leaves more room for the latest messages.
    keep = cut_for(max(room * TAIL_SHARE, room - 2 * aside - before * DIGEST_OF_INPUT))
    digest = digest_for(keep)
    more = cut_for(room - estimate_tokens(digest))  # what the digest had no use for goes to the latest messages
    if more < keep:
        keep = more
        digest = digest_for(keep)
    return {
        "digest": digest,
        "keep": keep,
        "tokens_before": before,
        "tokens_after": math.ceil((len(digest) + sum(sizes[keep:])) / 4),
    }


def answer(data: bytes, transcript: "str | os.PathLike[str]", *, budget: float = 40000, session: Optional[str] = None) -> Dict[str, Any]:
    """The hook's request on stdin to the answer on stdout. Raises ValueError or OSError with one line that says why."""
    messages, instructions = _read_request(data)
    path = Path(transcript)
    jsonl = path.read_text(encoding="utf-8", errors="replace")
    return compact_session(messages, jsonl, budget=budget, session=session or f"{path.resolve().parent.name}/{path.stem}", instructions=instructions)

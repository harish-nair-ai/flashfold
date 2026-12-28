"""What the Pi extension runs: a digest in place of Pi's own compaction summary, and reading back from the session.

Pi hands an extension the entries of the session branch. They still hold every original message after a compaction,
so both the digest and ``recall`` work from them and nothing has to be stored.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

from ._js import is_obj
from .claude_plugin import write_digest
from .normalize import text_of
from .recall import recall
from .types import Archive

TOOL = "flashfold_recall"
#: Stands in for a request that was edited away, so that the turns after it keep their numbers.
GONE = "(a message that was taken out of the conversation)"

Message = Dict[str, Any]


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    blocks = [b for b in content if is_obj(b)] if isinstance(content, list) else []
    text = "\n".join(b["text"] for b in blocks if b.get("type") == "text" and isinstance(b.get("text"), str))
    return text or ("[image]" if any(b.get("type") == "image" for b in blocks) else "")


def _answer(content: Any) -> List[Message]:
    """An answer's text and calls. Thinking and signatures stay out."""
    out: List[Message] = []
    for b in content if isinstance(content, list) else [{"type": "text", "text": content}]:
        if not is_obj(b):
            continue
        if b.get("type") == "text" and isinstance(b.get("text"), str) and b["text"]:
            out.append({"type": "text", "text": b["text"]})
        elif b.get("type") == "toolCall" and isinstance(b.get("name"), str):
            out.append({"type": "tool_use", "id": str(b.get("id")), "name": b["name"], "input": b.get("arguments") or {}})
    return out


def _result(call: Any, text: str, error: bool) -> Message:
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": str(call), "content": text, "is_error": error}]}


def _messages(entry: Message, edits: Dict[str, Any]) -> List[Message]:
    """An entry as the model saw it. How many messages it gives never depends on later edits, so refs hold."""
    kind = entry.get("type")
    m = entry.get("message") if kind == "message" else entry
    if not is_obj(m):
        return []
    role = m.get("role") if kind == "message" else kind
    if role == "bashExecution":  # a command the user ran; with !! the model does not get to see it
        command = m.get("command")
        if not isinstance(command, str) or m.get("excludeFromContext"):
            return []
        call = {"type": "tool_use", "id": str(entry.get("id")), "name": "bash", "input": {"command": command}}
        output = m.get("output")
        return [{"role": "assistant", "content": [call]}, _result(entry.get("id"), output if isinstance(output, str) else "", bool(m.get("exitCode")))]
    content = m.get("summary") if role == "branch_summary" else m.get("content")
    original = content
    if entry.get("id") in edits:
        new = edits[entry["id"]]
        content = new.get("content") if is_obj(new) else ""
    if role in ("user", "custom", "custom_message", "branch_summary"):
        return [{"role": "user", "content": _text(content) or (GONE if _text(original) else "")}]
    if role == "assistant":
        return [{"role": "assistant", "content": _answer(content)}]
    if role == "toolResult":
        return [_result(m.get("toolCallId"), _text(content), m.get("isError") is True)]
    return []


def _read(data: bytes) -> Tuple[Dict[str, Any], List[Message], Dict[str, Any]]:
    try:
        ask = json.loads(data)
    except (ValueError, RecursionError):
        raise ValueError("the request on stdin is not JSON") from None
    entries = ask.get("entries") if is_obj(ask) else None
    if not isinstance(entries, list) or not entries or not all(is_obj(e) for e in entries):
        raise ValueError("the request on stdin has no session entries")
    edits = {e["targetId"]: e.get("replacement") for e in entries if e.get("type") == "context_edit" and isinstance(e.get("targetId"), str)}
    return ask, entries, edits


def _said(m: Message) -> bool:
    return bool(m["content"]) and m["content"] != GONE


def _size(m: Message) -> int:
    if isinstance(m["content"], str):
        return len(m["content"])
    return sum(len(b.get("text") or b.get("content") or "") if b["type"] != "tool_use" else len(json.dumps(b["input"], ensure_ascii=False)) for b in m["content"])


def answer_compact(data: bytes, *, budget: float = 12000) -> Dict[str, Any]:
    """The digest of everything on the branch before ``firstKeptEntryId``."""
    ask, entries, edits = _read(data)
    first = ask.get("firstKeptEntryId")
    cut = next((i for i, e in enumerate(entries) if isinstance(first, str) and e.get("id") == first), None)
    if cut is None:
        raise ValueError("firstKeptEntryId names no entry of the session")
    older = [m for e in entries[:cut] for m in _messages(e, edits)]
    if not any(_said(m) for m in older):
        raise ValueError("nothing was said before the messages that are kept")

    def request(part: List[Message]) -> Optional[Tuple[Any, str]]:
        for e in reversed(part):
            if e.get("type") == "message" and is_obj(e.get("message")) and e["message"].get("role") == "user":
                for m in _messages(e, edits):
                    if _said(m):
                        return e.get("id"), text_of(m["content"])
        return None

    newest = request(entries)
    said = ask.get("instructions")
    digest = write_digest(
        older,
        max(400, math.floor(budget)),
        opening=[f'To read an original, call the {TOOL} tool with a ref such as "m12" from the digest, or a query.'],
        instructions=said.strip() if isinstance(said, str) else "",
        request=newest[1] if newest and newest == request(entries[:cut]) else "",
        recall_tool=TOOL,
    )
    return {"digest": digest, "tokens_before": math.ceil(sum(map(_size, older)) / 4), "tokens_after": math.ceil(len(digest) / 4)}


def answer_recall(data: bytes) -> Dict[str, Any]:
    """The originals a ref names, or what a query finds, anywhere on the branch."""
    ask, entries, edits = _read(data)
    return answer_from(ask, [m for e in entries for m in _messages(e, edits)])


def answer_from(ask: Dict[str, Any], messages: List[Message]) -> Dict[str, Any]:
    """The answer to a recall request. A model may send what it has no use for as null, "" or 0."""
    call: Dict[str, Any] = {k: ask[k] for k in ("ref", "query") if isinstance(ask.get(k), str) and ask[k].strip()}
    if not call:
        raise ValueError("recall needs a ref or a query")
    n = ask.get("maxChars")
    if isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0:
        call["maxChars"] = n
    return {"text": recall(Archive(format="anthropic", messages=messages), call)}

"""Reading Claude Code session transcripts (the .jsonl files under ~/.claude/projects)
into Anthropic-format messages that ``compact`` accepts."""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Tuple, Union

from ._js import UNDEF, is_obj, jre, parse_json, trim, trim_start


def _wrap(text: str) -> str:
    return text if trim_start(text).startswith("<") else f"<system-reminder>\n{text}\n</system-reminder>"


_INTERRUPT = jre(r"^\[Request interrupted by user[^\]]*\]\s*$")


def _typed(text: str, meta: bool) -> str:
    if meta:
        return _wrap(text)
    return f"<user-interrupt>{text}</user-interrupt>" if _INTERRUPT.search(text) else text


def _is_result(b: Any) -> bool:
    return is_obj(b) and b.get("type") == "tool_result"


def from_claude_code(records: Iterable[Any]) -> List[Dict[str, Any]]:
    """Convert transcript records (one parsed JSONL line each) to messages.

    Sub-agent records and Claude Code's own compaction summaries are left out:
    the transcript still holds the original messages, so the output is the full
    history. Text the harness injected is wrapped in <system-reminder> tags.
    """
    return convert(records)[0]


def convert(records: Iterable[Any]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """``from_claude_code``, and for each row's uuid the index of the message that holds it."""
    out: List[Dict[str, Any]] = []
    at: Dict[str, int] = {}
    last_assistant_id: Any = UNDEF
    after_boundary = False
    for r in records:
        if not is_obj(r) or r.get("isSidechain") is True:
            continue
        t = r.get("type")
        if t == "system" and r.get("subtype") == "compact_boundary":
            after_boundary = True
            continue
        uuid, first = r.get("uuid"), at.get(r["copyOf"]) if isinstance(r.get("copyOf"), str) else None
        if first is not None:  # after a compaction Claude Code writes the messages it kept once more
            if isinstance(uuid, str):
                at[uuid] = first
            continue
        if t == "attachment":
            a = r.get("attachment")
            if is_obj(a) and a.get("type") == "queued_command" and isinstance(a.get("prompt"), str) and a["prompt"]:
                out.append({"role": "user", "content": a["prompt"]})
                last_assistant_id = UNDEF
            continue
        if t not in ("user", "assistant"):
            continue
        digest_row = after_boundary and t == "user" and r.get("rowSource") == "hook"
        after_boundary = False
        if digest_row:  # what a plugin put in place of the older messages, which are all above
            continue
        m = r.get("message")
        if not is_obj(m):
            continue
        c = m.get("content")
        if t == "assistant":
            if isinstance(c, list):
                allb = c
            elif isinstance(c, str) and c:
                allb = [{"type": "text", "text": c}]
            else:
                allb = []
            blocks = [
                b
                for b in allb
                if not (is_obj(b) and b.get("type") == "text" and isinstance(b.get("text"), str) and trim(b["text"]) == "No response requested.")
            ]
            if not blocks:
                continue
            prev = out[-1] if out else None
            mid = m.get("id", UNDEF)
            if mid is not UNDEF and mid == last_assistant_id and prev is not None and prev["role"] == "assistant":
                prev["content"].extend(blocks)
            else:
                out.append({"role": "assistant", "content": list(blocks)})
            if isinstance(uuid, str):
                at[uuid] = len(out) - 1
            last_assistant_id = mid
            continue
        if r.get("isCompactSummary") is True:
            continue
        last_assistant_id = UNDEF
        meta = r.get("isMeta") is True
        if isinstance(c, str):
            if c:
                out.append({"role": "user", "content": _typed(c, meta)})
                if isinstance(uuid, str):
                    at[uuid] = len(out) - 1
            continue
        if not isinstance(c, list) or not c:
            continue
        blocks = [
            {**b, "text": _typed(b["text"], meta)} if is_obj(b) and b.get("type") == "text" and isinstance(b.get("text"), str) else b
            for b in c
        ]
        only_results = all(_is_result(b) for b in blocks)
        prev = out[-1] if out else None
        if (
            only_results
            and prev is not None
            and prev["role"] == "user"
            and isinstance(prev["content"], list)
            and all(_is_result(b) for b in prev["content"])
        ):
            prev["content"].extend(blocks)
        else:
            out.append({"role": "user", "content": list(blocks)})
        if isinstance(uuid, str):
            at[uuid] = len(out) - 1
    return out, at


def parse_claude_code(jsonl: Union[str, bytes]) -> List[Dict[str, Any]]:
    """Parse the text of a transcript file and convert it. Lines that are not valid JSON are skipped."""
    return from_claude_code(parse_records(jsonl))


def parse_records(jsonl: Union[str, bytes]) -> List[Any]:
    """The rows of a transcript that ``convert`` reads."""
    if isinstance(jsonl, bytes):
        jsonl = jsonl.decode("utf-8", errors="replace")
    records: List[Any] = []
    for line in jsonl.split("\n"):
        if not line:
            continue
        if '"message"' in line or '"queued_command"' in line or '"compact_boundary"' in line:
            try:
                records.append(parse_json(line))
            except (ValueError, RecursionError):
                pass
    return records


def read_claude_code(path: "str | os.PathLike[str]") -> List[Dict[str, Any]]:
    """Read a transcript file from disk and convert it."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return parse_claude_code(f.read())

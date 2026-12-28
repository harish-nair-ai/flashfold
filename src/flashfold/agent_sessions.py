"""Where Codex CLI and Gemini CLI keep their past sessions, and how to read them for ``flashfold mcp --agent``."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Tuple

from ._js import parse_json
from .claude_code import _wrap
from .normalize import is_responses_item

Message = Dict[str, Any]
#: The folder a session ran in and its messages. No messages means the session is left out.
Read = Tuple[str, List[Message]]


class Agent(NamedTuple):
    app: str
    format: str
    #: Folders to look in. A session found in two of them is read from the later one.
    roots: Callable[[], List[Path]]
    files: Callable[[Path], Iterator[Tuple[str, Path]]]
    read: Callable[[Path], Read]


def _dict(v: Any) -> Dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _list(v: Any) -> List[Any]:
    return v if isinstance(v, list) else []


def _str(v: Any) -> str:
    return v if isinstance(v, str) else ""


def _rows(data: bytes) -> List[Dict[str, Any]]:
    out = []
    for line in data.decode("utf-8", errors="replace").split("\n"):
        try:
            row = parse_json(line)
        except (ValueError, RecursionError):  # a broken line, or one still being written
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


# ---------- Codex ----------

_INJECTED = re.compile(r"\s*# AGENTS\.md instructions")


def _codex_roots() -> List[Path]:
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    return [home / "archived_sessions", home / "sessions"]


def _codex_files(root: Path) -> Iterator[Tuple[str, Path]]:
    for suffix in (".jsonl.zst", ".jsonl"):  # the plain file wins
        for p in root.rglob("rollout-*" + suffix):
            yield p.name[: -len(suffix)], p


def _codex_bytes(path: Path) -> bytes:
    if path.suffix != ".zst":
        return path.read_bytes()
    try:
        from compression import zstd  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        try:
            import zstandard as zstd  # type: ignore[import-not-found,no-redef,unused-ignore]
        except ImportError:
            raise OSError("reading it needs Python 3.14 or the zstandard package") from None
    with zstd.open(path, "rb") as f:
        data: bytes = f.read()
    return data


def _codex_message(m: Message) -> Message:
    """The message with text the app added to it marked as such."""
    kinds = _list(_dict(m.get("internal_chat_message_metadata_passthrough")).get("content_item_kinds"))
    content = m.get("content")
    if m.get("role") != "user" or not isinstance(content, list):
        return m
    out = []
    for i, b in enumerate(content):
        text = b.get("text") if isinstance(b, dict) else None
        if isinstance(text, str):
            kind = kinds[i] if i < len(kinds) else None
            # Newer versions say who wrote it; older ones say nothing, or "unknown".
            if not kind.startswith("user.") if isinstance(kind, str) and "." in kind else _INJECTED.match(text):
                b = {**b, "text": _wrap(text)}
        out.append(b)
    return {**m, "content": out}


def _codex_text(m: Message) -> str:
    return "".join(_str(_dict(b).get("text")) for b in _list(m.get("content")))


def read_codex(path: Path) -> Read:
    project, out = "", []
    for row in _rows(_codex_bytes(path)):
        kind, item = row.get("type"), row.get("payload")
        if "payload" not in row:  # how older versions wrote it
            kind, item = "response_item", row
        if not isinstance(item, dict):
            continue
        if kind == "session_meta":
            if item.get("parent_thread_id") or "subagent" in _dict(item.get("source")):
                return project, []
            project = project or _str(item.get("cwd"))
        elif kind == "compacted":
            # Older versions don't mark the reply that holds the summary, which is quoted here.
            said = _codex_text(out[-1]) if out and out[-1].get("role") == "assistant" else ""
            if said and _str(item.get("message")).endswith(said):
                out.pop()
        elif kind == "response_item" and _dict(row.get("metadata")).get("compaction_output") is not True:
            t = item.get("type")
            if t == "message" and isinstance(item.get("role"), str):
                item = _codex_message(item)
            elif not is_responses_item(t) or (t == "reasoning" and not (item.get("summary") or item.get("content"))):
                continue
            out.append({k: v for k, v in item.items() if k not in ("encrypted_content", "internal_chat_message_metadata_passthrough")})
    return project, out


# ---------- Gemini CLI ----------


def _gemini_roots() -> List[Path]:
    return [Path(os.environ.get("GEMINI_CLI_HOME") or Path.home()) / ".gemini" / "tmp"]


def _gemini_files(root: Path) -> Iterator[Tuple[str, Path]]:
    for suffix in (".json", ".jsonl"):  # a resumed .json session goes on in a .jsonl that holds all of it
        for p in root.glob("*/chats/session-*" + suffix):
            yield f"{p.parent.parent.name}/{p.name[: -len(suffix)]}", p


def _gemini_rows(path: Path) -> List[Dict[str, Any]]:
    data = path.read_bytes()
    if path.suffix == ".json":
        whole = parse_json(data.decode("utf-8", errors="replace"))
        return [whole] if isinstance(whole, dict) else []
    return _rows(data)


def _gemini_history(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every message the session ever had, once.

    Gemini CLI edits its history by appending rows: ``$rewindTo`` and
    ``$patch.removeIds`` take messages out and ``$patch.updates`` shortens them.
    Those are not followed, so the originals stay. When it compacts, it writes a
    summary and copies of the messages it kept, under new ids, right before the
    row that removes the old ones. Those are left out.
    """
    history: Dict[str, Dict[str, Any]] = {}
    new: List[str] = []  # first seen since the last row that is not a message
    for row in rows:
        mid = row.get("id")
        if isinstance(mid, str) and "$patch" not in row:
            if mid not in history:
                new.append(mid)
            history[mid] = row
            continue
        if _dict(row.get("$patch")).get("removeIds"):
            for copied in new:
                del history[copied]
        new = []
        for m in _list(row.get("messages")) + _list(_dict(row.get("$set")).get("messages")):
            if isinstance(m, dict) and isinstance(m.get("id"), str):
                history.setdefault(m["id"], m)
    return list(history.values())


def _gemini_parts(v: Any) -> List[Dict[str, Any]]:
    return [{"text": p} if isinstance(p, str) else p for p in (v if isinstance(v, list) else [v]) if isinstance(p, (str, dict))]


def _gemini_result(response: Dict[str, Any], fallback: str, failed: bool) -> Message:
    r = response.get("response")
    if isinstance(r, dict):
        failed = failed or bool(r.get("error"))
        said = [r[k] for k in ("output", "error") if r.get(k)]
        r = "\n".join(x if isinstance(x, str) else json.dumps(x, ensure_ascii=False) for x in said) if said else json.dumps(r, ensure_ascii=False)
    elif not isinstance(r, str):
        r = "" if r is None else json.dumps(r, ensure_ascii=False)
    b: Message = {"type": "tool_result", "tool_use_id": _str(response.get("id")) or fallback, "content": r}
    return {**b, "is_error": True} if failed else b


def _gemini_messages(history: List[Dict[str, Any]]) -> List[Message]:
    out: List[Message] = []
    answered = set()
    for m in history:
        role = {"user": "user", "gemini": "assistant"}.get(_str(m.get("type")))
        if role is None:  # notes the app shows the user
            continue
        blocks: List[Message] = []
        results: List[Message] = []
        calls = [c for c in _list(m.get("toolCalls")) if isinstance(c, dict)]
        known = {_str(c.get("id")) for c in calls}
        for t in _list(m.get("thoughts")):
            thought = ": ".join(x for x in (_str(_dict(t).get("subject")), _str(_dict(t).get("description"))) if x)
            if thought:
                blocks.append({"type": "thinking", "thinking": thought})
        for p in _gemini_parts(m.get("content")):
            call, response, media = _dict(p.get("functionCall")), _dict(p.get("functionResponse")), _dict(p.get("inlineData")) or _dict(p.get("fileData"))
            if call:
                if _str(call.get("id")) not in known:
                    calls.append(call)
            elif response:
                results.append(_gemini_result(response, "", False))
            elif media:
                blocks.append({"type": "text", "text": f"[{_str(media.get('mimeType')) or 'file'} {_str(media.get('fileUri'))}".rstrip() + "]"})
            elif _str(p.get("text")) and not p.get("thought"):
                blocks.append({"type": "text", "text": p["text"]})
        for c in calls:
            cid = _str(c.get("id"))
            blocks.append({"type": "tool_use", "id": cid, "name": _str(c.get("name")) or "tool", "input": _dict(c.get("args"))})
            for p in _gemini_parts(c.get("result")) if c.get("result") else []:
                response = _dict(p.get("functionResponse")) or ({"response": p["text"]} if _str(p.get("text")) else {})
                if response:
                    results.append(_gemini_result(response, cid, c.get("status") == "error"))
        fresh = [r for r in results if not r["tool_use_id"] or r["tool_use_id"] not in answered]
        answered.update(r["tool_use_id"] for r in fresh)
        if role == "user":
            blocks, fresh = fresh + blocks, []
        if blocks:
            out.append({"role": role, "content": blocks})
        if fresh:
            out.append({"role": "user", "content": fresh})
    return out


def read_gemini(path: Path) -> Read:
    folder = path.parent.parent
    try:
        project = (folder / ".project_root").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        project = ""
    rows = _gemini_rows(path)
    if any(r.get("kind") == "subagent" for r in rows if "sessionId" in r):
        return project, []
    return project or folder.name, _gemini_messages(_gemini_history(rows))


#: Claude Code is not here: ``mcp`` reads it itself.
AGENTS: Dict[str, Agent] = {
    "codex": Agent("Codex", "responses", _codex_roots, _codex_files, read_codex),
    "gemini": Agent("Gemini CLI", "anthropic", _gemini_roots, _gemini_files, read_gemini),
}

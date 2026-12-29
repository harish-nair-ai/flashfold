"""Every supported wire format turned into one common shape."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from ._js import UNDEF, is_obj, jre, js_number, nullish, okeys, parse_json, stringify, to_plain, trim, trim_start
from ._scan import strip_tagged
from .lookups import answers_lookup, is_lookup
from .types import Block, Msg

CALL_TYPES = frozenset(["tool_use", "server_tool_use", "mcp_tool_use"])
MEDIA_TYPES = frozenset(["image", "image_url", "input_image", "input_audio", "audio", "document", "file", "input_file"])


def _is_result_type(t: Any) -> bool:
    return isinstance(t, str) and (t == "tool_result" or t.endswith("_tool_result"))


def safe_json(v: Any) -> str:
    if isinstance(v, str):
        return v
    try:
        s = stringify(v)
    except (RecursionError, ValueError, TypeError):
        return ""
    return "" if s is None else s


RESPONSES_ITEMS = frozenset(
    [
        "message",
        "reasoning",
        "item_reference",
        "compaction",
        "unknown",
        "mcp_list_tools",
        "mcp_approval_request",
        "mcp_approval_response",
        "tool_search_output",
    ]
)


def is_responses_item(t: Any) -> bool:
    """A top-level item type of the OpenAI Responses API or the OpenAI Agents SDK."""
    return isinstance(t, str) and (
        t in RESPONSES_ITEMS or t.endswith("_call") or t.endswith("_call_output") or t.endswith("_call_result")
    )


RESPONSES_PARTS = frozenset(["input_text", "output_text", "input_image", "input_file", "summary_text"])
AI_SDK_PARTS = frozenset(
    ["tool-call", "tool-result", "reasoning", "reasoning-file", "tool-approval-request", "tool-approval-response"]
)


def _peek(o: Any, key: str) -> Any:
    """One field of a message or part, dict or SDK object, without converting the whole of it."""
    if is_obj(o):
        return o.get(key, UNDEF)
    if o is None or isinstance(o, (str, int, float, list)):
        return UNDEF
    if isinstance(o, Mapping):
        return o.get(key, UNDEF)
    v = getattr(o, key, UNDEF)
    if v is UNDEF and not hasattr(o, "type") and not hasattr(o, "role"):
        p = to_plain(o)  # an object that shows its fields only when converted
        return p.get(key, UNDEF) if is_obj(p) else UNDEF
    return v


def detect_format(messages: Sequence[Any]) -> str:
    """Guess the shape of a message array. A plain text chat is valid in all of them."""
    openai = False
    anthropic = False
    responses = False
    for m in messages:
        mt = _peek(m, "type")
        if mt == "message":
            responses = True
        elif is_responses_item(mt):
            return "responses"
        role = _peek(m, "role")
        content = _peek(m, "content")
        if isinstance(content, list):
            for b in content:
                t = _peek(b, "type")
                if not isinstance(t, str):
                    continue
                if t in AI_SDK_PARTS or (t == "image" and _peek(b, "image") is not UNDEF) or (t == "file" and _peek(b, "mediaType") is not UNDEF):
                    return "ai-sdk"
                if t in RESPONSES_PARTS:
                    return "responses"
                if t in CALL_TYPES or _is_result_type(t) or t == "thinking" or t == "redacted_thinking":
                    anthropic = True
                elif t == "image_url" or t == "input_audio":
                    openai = True
        if role == "tool" or role == "function" or isinstance(_peek(m, "tool_calls"), list) or not (nullish(_peek(m, "function_call")) or isinstance(_peek(m, "function_call"), str)):
            openai = True
    if anthropic:
        return "anthropic"
    if openai:
        return "openai"
    if responses:
        return "responses"
    for m in messages:
        if _peek(m, "role") == "developer":
            return "openai"
    return "anthropic"


def written_part(b: Any) -> Optional[str]:
    """The text of a part that holds text of its own without being a text part: a plain text document, a search result."""
    if not is_obj(b):
        return None
    if b.get("type") == "search_result":
        body, name = b.get("content"), b.get("source")
    elif b.get("type") == "document" and is_obj(b.get("source")) and b["source"].get("type") in ("text", "content"):
        src = b["source"]
        body, name = src.get("data") if src["type"] == "text" else src.get("content"), b.get("context")
    else:
        return None
    return "\n".join(x for x in (b.get("title"), name, text_of(body, True)) if isinstance(x, str) and x)


def text_of(content: Any, full: bool = False) -> str:
    """Flatten any content value (string, block array, nested tool result) to plain text.

    ``full`` reads the text of documents and search results too, which foldback leaves out.
    """
    if isinstance(content, str):
        return content
    if nullish(content):
        return ""
    if isinstance(content, list):
        parts: List[str] = []
        for b in content:
            b = to_plain(b)
            if isinstance(b, str):
                parts.append(b)
            elif is_obj(b):
                t = b.get("text", UNDEF)
                ty = b.get("type", UNDEF)
                written = written_part(b) if full else None
                if written is not None:
                    parts.append(written)
                elif isinstance(t, str):
                    parts.append(t)
                elif isinstance(ty, str) and ty in MEDIA_TYPES:
                    parts.append(f"[{ty}]")
                elif "content" in b:
                    parts.append(text_of(b["content"], full))
                else:
                    parts.append(safe_json(b))
        return "\n".join(parts)
    if is_obj(content):
        t = content.get("text", UNDEF)
        if isinstance(t, str):
            return t
        return safe_json(content)
    if content is True:
        return "true"
    if content is False:
        return "false"
    if isinstance(content, float):
        return js_string_number(content)
    p = to_plain(content)
    if p is not content:
        return text_of(p, full)
    return str(content)


def js_string_number(x: float) -> str:
    """``String(x)`` for a number."""
    s = js_number(x)
    if s is not None:
        return s
    if x != x:
        return "NaN"
    return "Infinity" if x > 0 else "-Infinity"


ERROR_HEAD = jre(
    r"^\s*(?:error\b|err!|fatal\b|traceback \(most recent call last\)|exception\b|panic:|command not found|permission denied|\[?stderr\]?:?\s*\S)",
    "i",
)
EXIT_CODE = jre(r"\b(?:exit(?:ed with)? (?:code|status)|returncode|exit_code)\s*[:=]?\s*(-?\d+)", "i")
EXIT_OPEN = jre(
    r"^\s*(?:<(returncode|exit_?code|exit_?status)>\s*(-?\d+)\s*<\/\1>|(?:exit(?:ed with)? (?:code|status)|returncode|exit_code)\s*[:=]?\s*(-?\d+))",
    "i",
)


def stated_exit(text: str) -> Optional[int]:
    """The exit code a tool result opens with, when its harness wrote one there."""
    m = EXIT_OPEN.search(text[:200] if len(text) > 200 else text)
    if m is None:
        return None
    g = m.group(2) if m.group(2) is not None else m.group(3)
    try:
        return int(g)
    except (TypeError, ValueError):  # pragma: no cover
        return None


EXIT_TAG = jre(r"^\s*<(returncode|exit_?code|exit_?status)>\s*-?\d+\s*<\/\1>[ \t]*\n?", "i")
WRAP_OPEN = jre(r"^\s*<(output|stdout|result)>[ \t]*\n?", "i")
WRAP_CLOSE = jre(r"\n?[ \t]*<\/(?:output|stdout|result)>\s*$", "i")


def unwrap_result(text: str) -> str:
    """A tool result without the tags a harness wrapped around the output."""
    if not text or trim_start(text)[:1] != "<":
        return text
    s = EXIT_TAG.sub("", text, count=1)
    if WRAP_OPEN.search(s):
        s = WRAP_OPEN.sub("", s, count=1)
        s = WRAP_CLOSE.sub("", s, count=1)
    return s


def looks_like_error(text: str) -> bool:
    """Used only where the wire format has no error flag (OpenAI tool messages)."""
    head = text[:400]
    if ERROR_HEAD.search(head):
        return True
    m = EXIT_CODE.search(head) or EXIT_CODE.search(text[-400:] if len(text) > 400 else text)
    return m is not None and m.group(1) != "0"


def _get(o: Dict[str, Any], k: str) -> Any:
    return o.get(k, UNDEF)


def _push_content(blocks: List[Block], content: Any, full: bool = False) -> None:
    if isinstance(content, str):
        if content:
            blocks.append(Block("text", content))
        return
    content = to_plain(content)
    if not isinstance(content, list):
        if is_obj(content) and isinstance(content.get("text"), str):
            blocks.append(Block("text", content["text"]))
        return
    for b in content:
        if isinstance(b, str):
            blocks.append(Block("text", b))
            continue
        b = to_plain(b)
        if not is_obj(b):
            blocks.append(Block("other", ""))
            continue
        t = b.get("type")
        t = t if isinstance(t, str) else ""
        if t in ("text", "input_text", "output_text"):
            v = b.get("text")
            blocks.append(Block("text", v if isinstance(v, str) else ""))
        elif t == "refusal":
            v = b.get("refusal")
            blocks.append(Block("text", v if isinstance(v, str) else ""))
        elif t == "thinking":
            v = b.get("thinking")
            blocks.append(Block("thinking", v if isinstance(v, str) else ""))
        elif t == "redacted_thinking":
            blocks.append(Block("thinking", ""))
        elif t in CALL_TYPES:
            inp = _get(b, "input")
            name = b.get("name")
            bid = b.get("id")
            blocks.append(
                Block(
                    "call",
                    safe_json(inp),
                    name=name if isinstance(name, str) else "tool",
                    input=inp,
                    id=bid if isinstance(bid, str) else None,
                )
            )
        elif _is_result_type(t):
            tid = b.get("tool_use_id")
            blocks.append(
                Block(
                    "result",
                    text_of(_get(b, "content"), full),
                    id=tid if isinstance(tid, str) else None,
                    error=b.get("is_error") is True,
                )
            )
        elif full and (written := written_part(b)) is not None:
            blocks.append(Block("other", written, name=t))
        elif t in MEDIA_TYPES:
            blocks.append(Block("media", f"[{t}]"))
        else:
            blocks.append(Block("other", ""))


def parse_args(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    try:
        return parse_json(raw)
    except (ValueError, RecursionError):
        return raw


def _str(v: Any) -> Optional[str]:
    return v if isinstance(v, str) and len(v) > 0 else None


def role_of(r: Any) -> str:
    if r == "assistant":
        return "assistant"
    if r == "system" or r == "developer":
        return "system"
    if r == "tool" or r == "function":
        return "tool"
    return "user"


def _output_text(output: Any) -> str:
    """Text of a tool output in the Responses API or the Agents SDK."""
    if isinstance(output, str):
        return output
    if nullish(output):
        return ""
    if isinstance(output, list):
        parts: List[str] = []
        for o in output:
            o = to_plain(o)
            if is_obj(o) and (isinstance(o.get("stdout"), str) or isinstance(o.get("stderr"), str)):
                if isinstance(o.get("stdout"), str) and o["stdout"]:
                    parts.append(o["stdout"])
                if isinstance(o.get("stderr"), str) and o["stderr"]:
                    parts.append(o["stderr"])
            else:
                parts.append(_output_text(o))
        return "\n".join(parts)
    output = to_plain(output)
    if is_obj(output):
        if isinstance(output.get("text"), str):
            return output["text"]
        if isinstance(output.get("logs"), str):
            return output["logs"]
        t = output.get("type")
        if isinstance(t, str) and (t in MEDIA_TYPES or t == "computer_screenshot"):
            return f"[{t}]"
        return text_of(output)
    return text_of(output)


def _first_defined(*vals: Any) -> Any:
    for v in vals:
        if not nullish(v):
            return v
    return vals[-1]


def _call_input(t: str, m: Dict[str, Any]) -> Any:
    action = m.get("action") if is_obj(m.get("action")) else UNDEF
    if t in ("function_call", "hosted_tool_call", "mcp_call", "tool_search_call"):
        r = parse_args(_get(m, "arguments"))
        return {} if nullish(r) else r
    if t == "custom_tool_call":
        return _get(m, "input")
    if t == "shell_call":
        cmds = action.get("commands") if action is not UNDEF else None
        cmds = cmds if isinstance(cmds, list) else []
        return {"command": "\n".join(c for c in cmds if isinstance(c, str))}
    if t == "local_shell_call":
        c = action.get("command", UNDEF) if action is not UNDEF else UNDEF
        if isinstance(c, list):
            cmd = " ".join(s for s in c if isinstance(s, str))
        elif isinstance(c, str):
            cmd = c
        else:
            cmd = ""
        return {"command": cmd}
    if t == "apply_patch_call":
        op = _get(m, "operation")
        return {} if nullish(op) else op
    if t == "file_search_call":
        return {"queries": _get(m, "queries")}
    if t == "code_interpreter_call":
        return {"code": _get(m, "code")}
    if not nullish(action):
        return action
    r = parse_args(_get(m, "arguments"))
    if not nullish(r):
        return r
    i = _get(m, "input")
    return {} if nullish(i) else i


def _responses_item(m: Dict[str, Any], msg: Msg) -> None:
    t = m.get("type")
    t = t if isinstance(t, str) else "message"
    if t == "message":
        msg.role = role_of(m.get("role"))
        _push_content(msg.blocks, _get(m, "content"))
        return
    msg.role = "assistant"
    if t == "reasoning":
        parts: List[str] = []
        for key in ("summary", "content", "rawContent"):
            lst = m.get(key)
            if not isinstance(lst, list):
                continue
            for p in lst:
                p = to_plain(p)
                if is_obj(p) and isinstance(p.get("text"), str):
                    parts.append(p["text"])
        msg.blocks.append(Block("thinking", "\n".join(parts)))
        return
    call_id = _str(m.get("call_id")) or _str(m.get("callId"))
    if t.endswith("_output") or t.endswith("_result"):
        msg.role = "tool"
        rid = call_id if call_id is not None else (_str(m.get("id")) if t == "local_shell_call_output" else None)
        msg.blocks.append(
            Block(
                "result",
                _output_text(_get(m, "output")),
                id=rid,
                name=_str(m.get("name")),
                error=True if m.get("status") == "failed" else None,
            )
        )
        return
    if t.endswith("_call"):
        inp = _call_input(t, m)
        bid = call_id if call_id is not None else _str(m.get("id"))
        named = t in ("function_call", "custom_tool_call", "hosted_tool_call", "mcp_call")
        name = (_str(m.get("name")) if named else None) or t[: -len("_call")]
        msg.blocks.append(Block("call", safe_json(inp), name=name, input=inp, id=bid))
        if t == "image_generation_call":
            msg.blocks.append(Block("media", "[image_generation]"))
            return
        err = _str(m.get("error"))
        if err is not None:
            inline: Any = err
        elif t == "code_interpreter_call":
            inline = _get(m, "outputs")
        elif t == "file_search_call":
            inline = _get(m, "results")
        elif t in ("mcp_call", "hosted_tool_call"):
            inline = _get(m, "output")
        else:
            inline = UNDEF
        if not nullish(inline):
            msg.blocks.append(Block("result", _output_text(inline), id=bid, error=err is not None))
        return
    msg.blocks.append(Block("other", ""))


def _ai_output_text(o: Any) -> str:
    o = to_plain(o)
    if not is_obj(o) or not isinstance(o.get("type"), str):
        return text_of(o)
    t = o["type"]
    v = _get(o, "value")
    if t in ("text", "error-text"):
        return v if isinstance(v, str) else safe_json(v)
    if t in ("json", "error-json"):
        return safe_json(v)
    if t == "execution-denied":
        r = o.get("reason")
        return f"[execution denied{': ' + r if isinstance(r, str) else ''}]"
    if t == "content":
        if not isinstance(v, list):
            return ""
        parts = []
        for x in v:
            x = to_plain(x)
            if is_obj(x):
                if isinstance(x.get("text"), str):
                    parts.append(x["text"])
                else:
                    ty = x.get("type")
                    parts.append(f"[{'media' if nullish(ty) else _jsstr(ty)}]")
            else:
                parts.append("")
        return "\n".join(parts)
    return text_of(o)


def _jsstr(v: Any) -> str:
    """``String(v)`` for the simple values a type field holds."""
    if isinstance(v, str):
        return v
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (int, float)):
        return safe_json(v)
    if isinstance(v, list):
        return ",".join("" if nullish(x) else _jsstr(x) for x in v)
    if is_obj(v):
        return "[object Object]"
    return str(v)


def _ai_output_failed(o: Any) -> bool:
    o = to_plain(o)
    return is_obj(o) and o.get("type") in ("error-text", "error-json", "execution-denied")


def _ai_sdk_message(m: Dict[str, Any], msg: Msg) -> None:
    msg.role = role_of(m.get("role"))
    c = _get(m, "content")
    if isinstance(c, str):
        if c:
            msg.blocks.append(Block("text", c))
        return
    if not isinstance(c, list):
        return
    for p in c:
        p = to_plain(p)
        if not is_obj(p):
            msg.blocks.append(Block("other", ""))
            continue
        t = p.get("type")
        if t == "text":
            v = p.get("text")
            msg.blocks.append(Block("text", v if isinstance(v, str) else ""))
        elif t == "reasoning":
            v = p.get("text")
            msg.blocks.append(Block("thinking", v if isinstance(v, str) else ""))
        elif t == "tool-call":
            inp = _get(p, "input") if "input" in p else _get(p, "args")
            msg.blocks.append(
                Block(
                    "call",
                    safe_json(inp),
                    name=_str(p.get("toolName")) or "tool",
                    input=parse_args(inp),
                    id=_str(p.get("toolCallId")),
                )
            )
        elif t == "tool-result":
            out = _get(p, "output") if "output" in p else _get(p, "result")
            msg.blocks.append(
                Block(
                    "result",
                    _ai_output_text(out),
                    id=_str(p.get("toolCallId")),
                    name=_str(p.get("toolName")),
                    error=_ai_output_failed(out),
                )
            )
        elif t in ("image", "file", "reasoning-file"):
            msg.blocks.append(Block("media", f"[{t}]"))
        else:
            msg.blocks.append(Block("other", ""))


def normalize(messages: Sequence[Any], fmt: str, full: bool = False) -> List[Msg]:
    """Turn a message array in any supported shape into one common shape.

    Message ``i`` of the output always describes message ``i`` of the input.
    ``full`` also reads text documents and search results (see ``text_of``).
    """
    out: List[Msg] = []
    calls: Dict[str, Block] = {}
    for i, raw in enumerate(messages):
        m = to_plain(raw)
        msg = Msg("user", [], i)
        if isinstance(m, str):
            msg.blocks.append(Block("text", m))
        elif is_obj(m) and fmt == "responses":
            _responses_item(m, msg)
        elif is_obj(m) and fmt == "ai-sdk":
            _ai_sdk_message(m, msg)
        elif is_obj(m):
            msg.role = role_of(m.get("role"))
            if msg.role == "tool":
                tcid = m.get("tool_call_id")
                name = m.get("name")
                msg.blocks.append(
                    Block(
                        "result",
                        text_of(_get(m, "content"), full),
                        id=tcid if isinstance(tcid, str) else None,
                        name=name if isinstance(name, str) else None,
                    )
                )
            else:
                _push_content(msg.blocks, _get(m, "content"), full)
                refusal = m.get("refusal")
                if isinstance(refusal, str) and refusal:
                    msg.blocks.append(Block("text", refusal))
                tcs = m.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        tc = to_plain(tc)
                        if not is_obj(tc):
                            continue
                        fn = tc.get("function")
                        if not is_obj(fn):
                            fn = tc.get("custom") if is_obj(tc.get("custom")) else tc
                        raw_args = _get(fn, "arguments")
                        if nullish(raw_args):
                            raw_args = _get(fn, "input")
                        name = fn.get("name")
                        tid = tc.get("id")
                        msg.blocks.append(
                            Block(
                                "call",
                                safe_json(raw_args),
                                name=name if isinstance(name, str) else "tool",
                                input=parse_args(raw_args),
                                id=tid if isinstance(tid, str) else None,
                            )
                        )
                fc = m.get("function_call")
                if is_obj(fc):
                    name = fc.get("name")
                    a = _get(fc, "arguments")
                    msg.blocks.append(
                        Block("call", safe_json(a), name=name if isinstance(name, str) else "tool", input=parse_args(a))
                    )
        for b in msg.blocks:
            if b.kind == "call":
                b.lookup = is_lookup(b, m.get("namespace") if is_obj(m) else None)
                if b.id:
                    calls[b.id] = b
            elif b.kind == "result":
                c = calls.get(b.id) if b.id else None
                if c is not None:
                    if b.name is None:
                        b.name = c.name
                    b.input = c.input
                    c.lookup = b.lookup = c.lookup or answers_lookup(c, b.text)
                if b.error is None:
                    b.error = looks_like_error(b.text) if fmt in ("openai", "responses") else False
                if b.error is not True:
                    code = stated_exit(b.text)
                    if code is not None and code != 0:
                        b.error = True
        out.append(msg)
    return out


def default_human_text(text: str) -> str:
    """The part of a user message a person typed.

    Agent harnesses inject text into user messages wrapped in custom tags
    (``<system-reminder>``, ``<task-notification>``); a tag name with a hyphen
    or underscore is taken to be one.
    """
    if "<" not in text:
        return trim(text)
    return trim(strip_tagged(text))


__all__ = [
    "detect_format",
    "normalize",
    "default_human_text",
    "text_of",
    "safe_json",
    "stated_exit",
    "unwrap_result",
    "looks_like_error",
    "is_responses_item",
    "okeys",
]

"""Folding for LangChain agents (langchain 1.x), as middleware.

    from langchain.agents import create_agent
    from flashfold.langchain import FoldMiddleware

    agent = create_agent(model, tools=tools, middleware=[FoldMiddleware(window=200_000)])

Before every model call the model is sent the folded messages, with the brief
in front of the newest one. The agent's state, and whatever your checkpointer
saves, keep every message. The middleware also adds the recall tool, which
reads back from that state.

Needs ``pip install "flashfold[langchain]"``.
"""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable, Dict, List, Optional

try:
    from langchain.agents.middleware import AgentMiddleware, ModelRequest
    from langchain.tools import ToolRuntime, tool
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
except ImportError as e:  # pragma: no cover - only without the extra
    raise ImportError('flashfold.langchain needs LangChain 1.x: pip install "flashfold[langchain]"') from e

from ._js import is_obj
from .fold import FoldCache, fold
from .normalize import MEDIA_TYPES
from .recall import DESCRIPTION, recall
from .types import Archive

__all__ = ["FoldMiddleware", "to_chat"]

_DROP_PARTS = ("tool_use", "tool_call", "function_call")


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    out = []
    for p in content:
        if isinstance(p, str) and p:
            out.append(p)
        elif is_obj(p) and isinstance(p.get("text"), str) and p["text"]:
            out.append(p["text"])
    return "\n".join(out)


def _tool_content(content: Any) -> Any:
    """A tool result's text, or its parts when there are images among them."""
    if isinstance(content, list) and any(is_obj(p) and p.get("type") in MEDIA_TYPES for p in content):
        return [{"type": "text", "text": p} if isinstance(p, str) else p for p in content]
    return _text_of(content)


def to_chat(m: BaseMessage, media: bool = True) -> Dict[str, Any]:
    """A LangChain message as an OpenAI Chat Completions message, which is what the folding reads.

    ``media=False`` leaves images out of tool results, as foldback does.
    """
    kind = getattr(m, "type", "")
    if kind == "ai":
        calls = list(getattr(m, "tool_calls", None) or [])
        content: Any = m.content
        if isinstance(content, list):
            # Anthropic models keep their tool calls in the content too; tool_calls holds the same.
            content = [p for p in content if not (is_obj(p) and p.get("type") in _DROP_PARTS)]
        out: Dict[str, Any] = {"role": "assistant", "content": content}
        if calls:
            out["tool_calls"] = [
                {
                    "id": c.get("id"),
                    "type": "function",
                    "function": {"name": c.get("name"), "arguments": json.dumps(c.get("args") or {}, ensure_ascii=False)},
                }
                for c in calls
            ]
        return out
    if kind == "tool":
        return {"role": "tool", "tool_call_id": getattr(m, "tool_call_id", None), "content": _tool_content(m.content) if media else _text_of(m.content)}
    if kind in ("system", "developer"):
        return {"role": "system", "content": m.content}
    return {"role": "user", "content": m.content}


def _args(s: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(s, str):
        return None
    try:
        v = json.loads(s)
    except ValueError:
        return None
    return v if isinstance(v, dict) else None


class _Chats:
    """Each LangChain message keeps one converted copy, so the fold cache recognises it next turn."""

    def __init__(self, media: bool = True, limit: int = 100_000) -> None:
        self._media = media
        self._map: Dict[int, Any] = {}
        self._limit = limit

    def of(self, m: BaseMessage) -> Dict[str, Any]:
        hit = self._map.get(id(m))
        if hit is not None and hit[0] is m:
            return hit[1]
        chat = to_chat(m, self._media)
        if len(self._map) >= self._limit:
            self._map.clear()
        self._map[id(m)] = (m, chat)
        return chat


def _back(sent: Any, source: int, originals: List[BaseMessage], chats: _Chats) -> BaseMessage:
    """The original where nothing changed, a new message where the folding changed it."""
    orig = originals[source] if 0 <= source < len(originals) else None
    if orig is not None and sent is chats.of(orig):
        return orig
    v = sent if is_obj(sent) else {}
    content = v.get("content")
    if content is None:
        content = ""
    if orig is None:
        return HumanMessage(content=content)
    kind = getattr(orig, "type", "")
    mid = getattr(orig, "id", None)
    if kind == "tool":
        status = getattr(orig, "status", None)
        return ToolMessage(
            content=content,
            tool_call_id=str(getattr(orig, "tool_call_id", "") or ""),
            name=getattr(orig, "name", None),
            status=status if status in ("success", "error") else "success",
            id=mid,
        )
    if kind == "ai":
        calls = list(getattr(orig, "tool_calls", None) or [])
        shrunk = v.get("tool_calls") if isinstance(v.get("tool_calls"), list) else []
        new_calls = []
        for k, c in enumerate(calls):
            f = shrunk[k].get("function") if k < len(shrunk) and is_obj(shrunk[k]) else None
            a = _args(f.get("arguments")) if is_obj(f) else None
            new_calls.append({**c, "args": a if a is not None else (c.get("args") or {}), "type": "tool_call"})
        return AIMessage(
            content=content,
            id=mid,
            additional_kwargs=dict(getattr(orig, "additional_kwargs", None) or {}),
            response_metadata=dict(getattr(orig, "response_metadata", None) or {}),
            tool_calls=new_calls,
        )
    if kind in ("system", "developer"):
        return SystemMessage(content=content, id=mid)
    return HumanMessage(content=content, id=mid)


class FoldMiddleware(AgentMiddleware):
    """Folds what each model call is sent. Takes the options of :func:`flashfold.fold` (not ``format``)."""

    def __init__(self, *, recall_tool_name: Any = "recall", human_text: Optional[Callable[[str], str]] = None, **options: Any) -> None:
        super().__init__()
        for bad in ("format", "brief_placement"):
            if bad in options:
                raise TypeError(f"FoldMiddleware does not take {bad!r}")
        self._options = dict(options, human_text=human_text, recall_tool_name=recall_tool_name)
        self._options.setdefault("cache", FoldCache())
        self._chats = _Chats(media=self._options.get("profile") != "foldback")
        self._human_text = human_text
        self.tools = [] if recall_tool_name is False else [self._recall_tool(recall_tool_name or "recall")]

    def _recall_tool(self, name: str) -> Any:
        chats = self._chats
        profile = self._options.get("profile", "flashfold")
        human_text = self._human_text

        def run(
            runtime: ToolRuntime,
            ref: Optional[str] = None,
            query: Optional[str] = None,
            offset: Optional[int] = None,
            maxChars: Optional[int] = None,
        ) -> str:
            state = getattr(runtime, "state", None)
            messages = state.get("messages") if isinstance(state, dict) else getattr(state, "messages", None)
            if not messages:
                return "Nothing to recall."
            req = {k: v for k, v in (("ref", ref), ("query", query), ("offset", offset), ("maxChars", maxChars)) if v is not None}
            return recall(Archive(format="openai", messages=[chats.of(m) for m in messages]), req, human_text=human_text, profile=profile)

        run.__name__ = name
        run.__doc__ = DESCRIPTION
        return tool(name, description=DESCRIPTION)(run)

    def _fold(self, request: ModelRequest) -> Optional[ModelRequest]:
        originals = list(request.messages)
        r = fold([self._chats.of(m) for m in originals], format="openai", **self._options)
        if not r.compacted:
            return None
        messages = [_back(m, r.sources[i], originals, self._chats) for i, m in enumerate(r.messages)]
        return request.override(messages=messages)

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], Any]) -> Any:
        folded = self._fold(request)
        return handler(folded if folded is not None else request)

    async def awrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[Any]]) -> Any:
        folded = self._fold(request)
        return await handler(folded if folded is not None else request)

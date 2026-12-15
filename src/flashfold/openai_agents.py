"""Folding for the OpenAI Agents SDK (``openai-agents``).

    from agents import Agent
    from flashfold.openai_agents import Flashfold

    fb = Flashfold(window=400_000)
    agent = Agent(name="coder", instructions="...", tools=[*tools, fb.recall])
    result = await fb.run(agent, items, session=session)     # or fb.run_sync(...)

``fb.run`` is ``Runner.run`` with a model input filter that sends the model the
folded items, with the brief in an item of its own just before the newest
message. Your items are never changed, so a session keeps them as they were.
Each run knows its own archive, so one ``Flashfold`` can serve any number of
conversations at once.

With a session, the SDK saves the run's own input the way the model was sent
it. So when the input carries history (anything before its last user message),
``fb.run`` adds that history to the session first, as it is, and runs with the
rest. The session ends up holding what it would without folding.

Needs ``pip install "flashfold[openai-agents]"``.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import inspect
import json
from typing import Any, Callable, Optional

try:
    from agents import FunctionTool, RunConfig, Runner
    from agents.run import CallModelData, ModelInputData
except ImportError as e:  # pragma: no cover - only without the extra
    raise ImportError('flashfold.openai_agents needs the OpenAI Agents SDK: pip install "flashfold[openai-agents]"') from e

from ._js import is_obj
from .fold import FoldCache, fold
from .recall import DESCRIPTION, SCHEMA, recall
from .types import Archive

__all__ = ["Flashfold"]


class _Turn:
    __slots__ = ("archive",)

    def __init__(self) -> None:
        self.archive: Optional[Archive] = None


_TURN: "contextvars.ContextVar[Optional[_Turn]]" = contextvars.ContextVar("flashfold_turn", default=None)


def _is_user_message(item: Any) -> bool:
    return is_obj(item) and item.get("role") == "user" and item.get("type") in (None, "message")


class Flashfold:
    """Folding for one or many agent runs. Takes the options of :func:`flashfold.fold` (not ``format``)."""

    def __init__(self, *, runner: Any = None, recall_tool_name: Any = "recall", human_text: Optional[Callable[[str], str]] = None, **options: Any) -> None:
        for bad in ("format", "brief_placement"):
            if bad in options:
                raise TypeError(f"Flashfold does not take {bad!r}")
        self._runner = runner if runner is not None else Runner
        self._options = dict(options, human_text=human_text, recall_tool_name=recall_tool_name)
        self._options.setdefault("cache", FoldCache())
        self._human_text = human_text
        self.recall = self._recall_tool(recall_tool_name or "recall")

    # ---------- the filter ----------

    def filter(self, data: CallModelData) -> ModelInputData:
        """The model input filter alone, for a ``RunConfig`` of your own. It folds; recall needs ``fb.run``."""
        md = data.model_data
        r = fold(list(md.input), format="responses", brief_placement="before", **self._options)
        turn = _TURN.get()
        if turn is not None:
            turn.archive = r.archive if r.compacted else None
        if not r.compacted:
            return md
        return dataclasses.replace(md, input=r.messages)

    def _config(self, run_config: Any) -> RunConfig:
        if isinstance(run_config, dict):
            run_config = RunConfig(**run_config)
        base = run_config if run_config is not None else RunConfig()
        theirs = base.call_model_input_filter
        if theirs is None:
            return dataclasses.replace(base, call_model_input_filter=self.filter)

        async def both(data: CallModelData) -> ModelInputData:
            # A filter of your own runs first; the folding works on what it returns.
            md = theirs(data)
            if inspect.isawaitable(md):
                md = await md
            return self.filter(dataclasses.replace(data, model_data=md))

        return dataclasses.replace(base, call_model_input_filter=both)

    # ---------- running ----------

    async def run(self, agent: Any, input: Any, *, run_config: Any = None, session: Any = None, **kwargs: Any) -> Any:
        """``Runner.run``, folding what each model call is sent. Same arguments, same result."""
        turn_input = input
        if session is not None and isinstance(input, list):
            last = len(input) - 1
            while last >= 0 and not _is_user_message(input[last]):
                last -= 1
            if last > 0:
                await session.add_items(list(input[:last]))
                turn_input = list(input[last:])
        token = _TURN.set(_Turn())
        try:
            return await self._runner.run(agent, turn_input, run_config=self._config(run_config), session=session, **kwargs)
        finally:
            _TURN.reset(token)

    def run_sync(self, agent: Any, input: Any, **kwargs: Any) -> Any:
        """``Runner.run_sync``, folding what each model call is sent."""
        return asyncio.run(self.run(agent, input, **kwargs))

    # ---------- recall ----------

    def _recall_tool(self, name: str) -> FunctionTool:
        human_text = self._human_text
        profile = self._options.get("profile", "flashfold")

        async def invoke(ctx: Any, args: str) -> str:
            turn = _TURN.get()
            if turn is None:
                return "flashfold: recall only works in a run started with fb.run()."
            if turn.archive is None:
                return "Nothing has been folded away in this conversation yet, so there is nothing to recall."
            try:
                req = json.loads(args) if args else {}
            except ValueError:
                req = {}
            return recall(turn.archive, req if isinstance(req, dict) else {}, human_text=human_text, profile=profile)

        params = {"type": "object", "properties": dict(SCHEMA["properties"]), "required": [], "additionalProperties": True}
        return FunctionTool(
            name=name,
            description=DESCRIPTION,
            params_json_schema=params,
            on_invoke_tool=invoke,
            strict_json_schema=False,
        )

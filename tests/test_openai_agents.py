import asyncio
import json

import pytest

pytest.importorskip("agents")

from agents import Agent, function_tool
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

from flashfold.openai_agents import Flashfold


def say(text):
    return ResponseOutputMessage(id="msg", type="message", role="assistant", status="completed",
                                 content=[ResponseOutputText(type="output_text", text=text, annotations=[])])


def call(cid, name, args):
    return ResponseFunctionToolCall(id=cid, call_id=cid, type="function_call", name=name, arguments=json.dumps(args))


class Scripted(Model):
    def __init__(self, replies):
        self.replies = replies
        self.seen = []

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kw):
        self.seen.append(list(input) if isinstance(input, list) else input)
        return ModelResponse(output=[self.replies.pop(0)], usage=Usage(), response_id=None)

    def stream_response(self, *a, **kw):  # pragma: no cover
        raise NotImplementedError


@function_tool
def run_shell(command: str) -> str:
    """Run a shell command."""
    return f"ran {command}: 12 passed"


def history(rounds=60):
    items = []
    for i in range(rounds):
        items.append({"role": "user", "content": f"Fix handler_{i} in src/mod_{i}.py; reject empty input. " + "context " * 200})
        items.append({"type": "function_call", "call_id": f"c{i}", "name": "run_shell", "arguments": json.dumps({"command": f"pytest tests/test_mod_{i}.py"})})
        items.append({"type": "function_call_output", "call_id": f"c{i}", "output": f"FAILED tests/test_mod_{i}.py::test_empty - ValueError handler_{i}\n" + "trace line\n" * 150})
        items.append({"role": "assistant", "content": f"handler_{i} now rejects empty input; tests pass."})
    items.append({"role": "user", "content": "Why did the handler_3 tests fail before, and is it fixed?"})
    return items


def test_run_folds_and_recall_reads_the_archive():
    fb = Flashfold(window=20_000)
    model = Scripted([call("r1", "recall", {"query": "handler_3 empty input"}), say("handler_3 failed on empty input; fixed.")])
    agent = Agent(name="coder", instructions="Help.", tools=[run_shell, fb.recall], model=model)
    items = history()
    res = asyncio.run(fb.run(agent, items))
    assert res.final_output == "handler_3 failed on empty input; fixed."
    first = model.seen[0]
    assert len(first) < len(items) / 4
    assert any("<flashfold" in json.dumps(x) for x in first[:3])
    outs = [x for x in res.to_input_list() if isinstance(x, dict) and x.get("type") == "function_call_output" and x.get("call_id") == "r1"]
    assert outs and "handler_3" in outs[0]["output"]
    # the caller's items are untouched
    assert items == history()


def test_short_run_is_unchanged_and_recall_outside_run():
    fb = Flashfold(window=200_000)
    model = Scripted([say("hi")])
    agent = Agent(name="a", instructions="x", model=model)
    res = fb.run_sync(agent, "hello")
    assert res.final_output == "hi"
    assert len(model.seen[0]) == 1

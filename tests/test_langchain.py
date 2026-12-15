import pytest

pytest.importorskip("langchain")

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain.tools import tool

from flashfold.langchain import FoldMiddleware


class Scripted(BaseChatModel):
    """Answers from a script and keeps what it was sent."""

    replies: list
    seen: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self.seen.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


@tool
def run_shell(command: str) -> str:
    """Run a shell command."""
    return f"ran {command}: 12 passed"


def long_history(rounds: int = 60):
    out = []
    for i in range(rounds):
        out.append(HumanMessage(f"Fix handler_{i} in src/mod_{i}.py; it must reject empty input. " + "context " * 200))
        out.append(AIMessage(content="", tool_calls=[{"id": f"c{i}", "name": "run_shell", "args": {"command": f"pytest tests/test_mod_{i}.py"}, "type": "tool_call"}]))
        out.append(ToolMessage(content=f"FAILED tests/test_mod_{i}.py::test_empty - ValueError handler_{i}\n" + "trace line\n" * 150, tool_call_id=f"c{i}"))
        out.append(AIMessage(content=f"handler_{i} now rejects empty input; tests pass."))
    out.append(HumanMessage("Why did the handler_3 tests fail before, and is it fixed?"))
    return out


def test_middleware_folds_and_keeps_state_whole():
    history = long_history()
    model = Scripted(replies=[
        AIMessage(content="", tool_calls=[{"id": "r1", "name": "recall", "args": {"query": "handler_3 empty input"}, "type": "tool_call"}]),
        AIMessage("handler_3 failed on empty input and is fixed."),
    ], seen=[])
    agent = create_agent(model, tools=[run_shell], middleware=[FoldMiddleware(window=20_000)])
    out = agent.invoke({"messages": history})
    # the model was sent far fewer messages than the history holds, starting with the digest
    first = model.seen[0]
    assert len(first) < len(history) / 4
    assert "<flashfold" in str(first[0].content) or "<flashfold" in str(first[1].content)
    # the agent's state keeps every message, plus the new ones
    assert len(out["messages"]) == len(history) + 3
    assert out["messages"][: len(history)] == history
    # recall read from the full state
    recalled = [m for m in out["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "r1"][0]
    assert "handler_3" in recalled.content
    assert out["messages"][-1].content == "handler_3 failed on empty input and is fixed."


def test_short_chat_is_sent_unchanged():
    model = Scripted(replies=[AIMessage("hi")], seen=[])
    agent = create_agent(model, tools=[run_shell], middleware=[FoldMiddleware(window=200_000)])
    msgs = [HumanMessage("hello")]
    agent.invoke({"messages": msgs})
    assert [m.content for m in model.seen[0]] == ["hello"]

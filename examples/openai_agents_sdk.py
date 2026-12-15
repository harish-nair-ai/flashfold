"""An OpenAI Agents SDK agent with flashfold folding each model call's input.

    pip install "flashfold[openai-agents] @ git+https://github.com/harish-nair-ai/flashfold"
    export OPENAI_API_KEY=...
    python examples/openai_agents_sdk.py
"""

from pathlib import Path

from agents import Agent, SQLiteSession, function_tool

from flashfold.openai_agents import Flashfold


@function_tool
def read_file(path: str) -> str:
    """Read a text file."""
    return Path(path).read_text(errors="replace")[:50_000]


ff = Flashfold(window=128_000)
agent = Agent(
    name="reader",
    instructions="Answer questions about the files in this folder.",
    tools=[read_file, ff.recall],  # ff.recall reads back anything that was folded
)

if __name__ == "__main__":
    session = SQLiteSession("demo")  # the session keeps every item; only what the model is sent gets folded
    result = ff.run_sync(agent, "Read README.md and sum it up in two lines.", session=session)
    print(result.final_output)

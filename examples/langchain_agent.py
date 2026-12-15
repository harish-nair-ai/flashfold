"""A LangChain 1.x agent with flashfold folding what each model call is sent.

    pip install langchain-openai "flashfold[langchain] @ git+https://github.com/harish-nair-ai/flashfold"
    export OPENAI_API_KEY=...
    python examples/langchain_agent.py

Any LangChain chat model works; swap init_chat_model's argument for your own.
"""

from pathlib import Path

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

from flashfold.langchain import FoldMiddleware


@tool
def read_file(path: str) -> str:
    """Read a text file."""
    return Path(path).read_text(errors="replace")[:50_000]


def build(model=None):
    model = model or init_chat_model("openai:gpt-4.1-mini")
    # FoldMiddleware adds the recall tool by itself.
    return create_agent(model, tools=[read_file], middleware=[FoldMiddleware(window=128_000)])


if __name__ == "__main__":
    agent = build()
    out = agent.invoke({"messages": [{"role": "user", "content": "Read README.md and sum it up in two lines."}]})
    print(out["messages"][-1].content)

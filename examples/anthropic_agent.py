"""A small coding agent on the Anthropic API, with flashfold keeping the history in budget.

    pip install anthropic "flashfold @ git+https://github.com/harish-nair-ai/flashfold"
    export ANTHROPIC_API_KEY=...
    python examples/anthropic_agent.py "Explain what src/flashfold/fold.py does"

The agent can list folders, read files and call `recall` to read back anything
that was folded out of view. It only reads; it never writes or runs anything.
"""

import os
import sys
from pathlib import Path

import anthropic

from flashfold import fold, recall, recall_tool

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
WINDOW = 200_000  # the model's context window, in tokens

TOOLS = [
    {
        "name": "list_dir",
        "description": "List the files in a folder.",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
    {
        "name": "read_file",
        "description": "Read a text file.",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
    recall_tool("anthropic"),
]


def run_tool(name: str, args: dict, archive) -> str:
    try:
        if name == "recall":
            return recall(archive, args)
        if name == "list_dir":
            return "\n".join(sorted(p.name for p in Path(args["path"]).iterdir()))
        if name == "read_file":
            return Path(args["path"]).read_text(errors="replace")[:50_000]
        return f"unknown tool: {name}"
    except Exception as e:  # tool errors go back to the model
        return f"error: {e}"


def main(task: str, client=None) -> str:
    client = client or anthropic.Anthropic()
    history = [{"role": "user", "content": task}]

    while True:
        folded = fold(history, window=WINDOW)  # always pass the full history
        if folded.compacted:
            print(f"[flashfold] folded {len(history)} messages to {len(folded.messages)}", file=sys.stderr)

        reply = client.messages.create(model=MODEL, max_tokens=4096, tools=TOOLS, messages=folded.messages)
        history.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in reply.content]})

        if reply.stop_reason != "tool_use":
            return "".join(b.text for b in reply.content if b.type == "text")

        history.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": b.id, "content": run_tool(b.name, b.input, folded.archive)}
            for b in reply.content if b.type == "tool_use"
        ]})


if __name__ == "__main__":
    print(main(" ".join(sys.argv[1:]) or "List the files in this folder and say what the project is."))

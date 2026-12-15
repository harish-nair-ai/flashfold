"""A small coding agent on OpenAI Chat Completions, with flashfold keeping the history in budget.

    pip install openai "flashfold @ git+https://github.com/harish-nair-ai/flashfold"
    export OPENAI_API_KEY=...
    python examples/openai_agent.py "Explain what src/flashfold/fold.py does"

Works with any OpenAI-compatible API: set OPENAI_BASE_URL and OPENAI_MODEL.
The agent only reads files; it never writes or runs anything.
"""

import json
import os
import sys
from pathlib import Path

from openai import OpenAI

from flashfold import fold, recall, recall_tool

MODEL = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")
WINDOW = 128_000  # the model's context window, in tokens


def _fn(name: str, description: str) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    }}


TOOLS = [_fn("list_dir", "List the files in a folder."), _fn("read_file", "Read a text file."), recall_tool("openai")]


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
    client = client or OpenAI()
    history = [{"role": "user", "content": task}]

    while True:
        folded = fold(history, window=WINDOW)  # always pass the full history
        if folded.compacted:
            print(f"[flashfold] folded {len(history)} messages to {len(folded.messages)}", file=sys.stderr)

        msg = client.chat.completions.create(model=MODEL, tools=TOOLS, messages=folded.messages).choices[0].message
        history.append(msg.model_dump(exclude_none=True))

        if not msg.tool_calls:
            return msg.content or ""

        for call in msg.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            history.append({"role": "tool", "tool_call_id": call.id,
                            "content": run_tool(call.function.name, args, folded.archive)})


if __name__ == "__main__":
    print(main(" ".join(sys.argv[1:]) or "List the files in this folder and say what the project is."))

"""Fold a long agent session and read back what was folded. No API key needed.

    pip install git+https://github.com/harish-nair-ai/flashfold
    python examples/quickstart.py
"""

from flashfold import fold, recall

# A made-up coding session in Anthropic's message format: the agent reads
# 150 files while hunting for a bug: about 160,000 tokens in all.
history = [{"role": "user", "content": "The billing tests fail. Find out why and fix them."}]
for i in range(150):
    history += [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": f"t{i}", "name": "Read", "input": {"file_path": f"src/billing/rule_{i}.py"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}",
             "content": f"def apply_rule_{i}(invoice):\n" + "    total = invoice.total\n" * 120},
        ]},
    ]
history.append({"role": "user", "content": "Which file had apply_rule_7 again?"})

# Fold for a model with a 32k context window.
result = fold(history, window=32_000)

print(f"{len(history)} messages in, {len(result.messages)} out, about {result.tokens:,} tokens")
print()
print(result.messages[0]["content"][:700], "...")
print()

# Nothing was deleted: the model can read anything back with the recall tool.
print(recall(result.archive, {"ref": "m16"}, max_chars=200))

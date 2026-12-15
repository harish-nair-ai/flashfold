"""Compact a Claude Code session and search what was cut. No API key needed.

    python examples/claude_code_transcript.py ~/.claude/projects/<project>/<session>.jsonl
    python examples/claude_code_transcript.py session.jsonl "parseConfig"
"""

import sys

from flashfold import compact, read_claude_code, recall

path = sys.argv[1]
history = read_claude_code(path)
result = compact(history, budget=8_000)

s = result.stats
print(f"{s.messages} messages, about {s.input_tokens:,} tokens -> {s.output_tokens:,} tokens")
print()
print(result.digest)

if len(sys.argv) > 2:
    print()
    print(recall(result.archive, {"query": sys.argv[2]}))

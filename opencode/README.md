# flashfold for OpenCode

Long OpenCode sessions stay small, with no model call, and the model can read back anything that was folded.

Add one line to `opencode.json`:

```json
{ "plugin": ["flashfold@git+https://github.com/harish-nair-ai/flashfold.git"] }
```

You need Python 3.10 or newer, or [uv](https://docs.astral.sh/uv/). The package runs the copy of flashfold it ships with.

Once a request passes about 100,000 tokens, the older messages are replaced by a digest: what you asked, the files, commands, errors and names, with refs such as `[m340]`. The latest messages go out unchanged. The model can open a ref, or search the session, with the `flashfold_recall` tool. Only the request changes. OpenCode's stored history keeps every message.

The digest stays the same from one request to the next, so your provider's prompt cache keeps working, until the session outgrows the limit again. Each new digest is built from the original messages.

To change the limits:

```json
{ "plugin": [["flashfold@git+https://github.com/harish-nair-ai/flashfold.git", { "foldAt": 60000, "budgetTokens": 25000 }]] }
```

`foldAt` is when to fold and `budgetTokens` is the most that is left afterwards. For a model with a small context window, both are lowered to fit.

If anything fails, the request goes out as it was and one notice says why. OpenCode's own compaction still works.

## Compared with OpenCode's own compaction

I loaded 22 stretches of about 103,000 tokens, from 13 of my own Claude Code sessions, into the real app and let it compact each one by itself and with flashfold. Haiku then answered 345 questions from what the app would send next, and Sonnet marked the answers without knowing which version they came from. 

| | OpenCode's own | flashfold | flashfold, same size |
|---|---|---|---|
| Answers right | 56.8% | 90.7% | 79.1% |
| About recent work | 85.9% | 94.7% | 81.2% |
| About older work | 28.6% | 86.9% | 77.1% |
| Average size in tokens | 12,500 | 33,500 | 11,600 |

Sonnet wrote OpenCode's summaries. The flashfold columns include up to 8 `flashfold_recall` lookups per stretch. Most of the lead comes from older work. Held to OpenCode's size, flashfold did slightly worse on recent work. Every question was asked once, and the sessions are one person's, so expect other numbers on yours. `bench/agents.py` runs the same test on your sessions.

Tried with OpenCode 1.18.30 on macOS. The hook it uses is marked experimental in OpenCode, so a later version may change it.

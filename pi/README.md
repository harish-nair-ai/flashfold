# flashfold for Pi

Pi's `/compact` and automatic compaction in a fraction of a second, with no model call.

```
pi install git:github.com/harish-nair-ai/flashfold
```

You need Python 3.10 or newer, or [uv](https://docs.astral.sh/uv/). The package runs the copy of flashfold it ships with.

Pi still decides when to compact and which recent messages stay. In place of the summary a model would write, it gets a digest of everything older: what you asked, the files, commands, errors and names, with refs such as `[m340]`. The model can open a ref, or search the session, with the `flashfold_recall` tool.

Every digest is built from the original messages in the session, so a later compaction doesn't summarize an earlier one. `/compact keep the migration details` quotes the older lines that match your words. If anything fails, Pi writes its own summary and a notice says why.

## Compared with Pi's own compaction

I loaded 22 stretches of about 103,000 tokens, from 13 of my own Claude Code sessions, into the real app and let it compact each one by itself and with flashfold. Haiku then answered 345 questions from what the app would send next, and Sonnet marked the answers without knowing which version they came from. 

| | Pi's own | flashfold | flashfold, same size |
|---|---|---|---|
| Answers right | 65.5% | 89.6% | 87.5% |
| About recent work | 97.1% | 97.6% | 97.6% |
| About older work | 34.9% | 81.7% | 77.7% |
| Average size in tokens | 23,400 | 31,000 | 23,400 |

Sonnet wrote Pi's summaries. The flashfold columns include up to 8 `flashfold_recall` lookups per stretch. Every question was asked once, and the sessions are one person's, so expect other numbers on yours. `bench/agents.py` runs the same test on your sessions.

Tried with Pi 1.12.0 on macOS.

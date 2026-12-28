# flashfold for Pi

Pi's `/compact` and automatic compaction in a fraction of a second, with no model call.

```
pi install git:github.com/harish-nair-ai/flashfold
```

You need Python 3.10 or newer, or [uv](https://docs.astral.sh/uv/). The package runs the copy of flashfold it ships with.

Pi still decides when to compact and which recent messages stay. In place of the summary a model would write, it gets a digest of everything older: what you asked, the files, commands, errors and names, with refs such as `[m340]`. The model can open a ref, or search the session, with the `flashfold_recall` tool.

Every digest is built from the original messages in the session, so a later compaction doesn't summarize an earlier one. `/compact keep the migration details` quotes the older lines that match your words. If anything fails, Pi writes its own summary and a notice says why.

Tried with Pi 1.12.0 on macOS and a stand-in model. How well a real model answers after it hasn't been measured on Pi yet.

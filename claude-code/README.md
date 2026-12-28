# flashfold for Claude Code

`/compact` in a fraction of a second, with no model call and no API key.

```
/plugin install flashfold --marketplace harish-nair-ai/flashfold
```

You need Claude Code 2.1.292 or newer and Python 3.10 or newer (or [uv](https://docs.astral.sh/uv/)). There is nothing to `pip install`: the plugin runs the copy of flashfold it ships with.

## What changes

Claude Code normally stops to have the model write a summary of your session. With the plugin, `/compact` and auto-compaction do this instead:

- Your latest messages stay word for word.
- Everything older becomes a digest: what you asked, the files, commands, errors and names, with refs such as `[m340]`.
- Claude can open any ref, or search the whole session, with the `recall` tool that comes with the plugin.

The digest is always rebuilt from the original messages in the session's transcript, so a later compaction does not summarize an earlier summary. `/compact keep the migration details` works too: the older lines that match your words are quoted in the digest.

If anything fails, Claude Code's own compaction runs and a notice says why.

## How it compares

I took 35 compactions Claude Code had made in my own sessions, had a model write 551 questions about the conversation before each one, and asked a small model (Haiku) to answer them from each version.

| | Size, on average | Recent work | Older work | All |
|---|---|---|---|---|
| Claude Code's own `/compact` | 11.6k tokens | 77.7% | 30.7% | 54.1% |
| This plugin | 33.8k tokens | 97.4% | 87.4% | 92.4% |
| This plugin, held to the same size as Claude Code's | 11.0k tokens | 86.1% | 77.3% | 81.7% |
| Claude Code's own, with `recall` added | 11.6k tokens | 90.9% | 80.9% | 85.8% |

At its default size the plugin keeps more text, so later requests are larger than after Claude Code's summary. Lower `budgetTokens` if you want them smaller. Much of the gain comes from `recall`: Claude Code's own summary does well too once the model can look things up.

These are one person's sessions, each question was asked once, and a model marked the answers. Run it on yours with [bench/head_to_head.py](../bench/head_to_head.py).

## Settings

| Setting | Default | |
|---|---|---|
| `enabled` | on | off gives you Claude Code's own summary |
| `budgetTokens` | 40000 | how large the digest and the kept messages may be together |

## Good to know

- The first time Claude uses `recall`, it indexes your past sessions into `~/.cache/flashfold`. After that only what changed is read. Nothing leaves your machine.
- A subagent's compaction is left to Claude Code.
- The plugin uses Claude Code's `session.compact` hook, which its documentation does not describe yet, so an update could change it. Users of a similar plugin [report](https://github.com/tamaratran/fast-jev-compaction/issues/151) that Claude Code skips this hook for accounts in a Team organization.
- Not tested on Windows.

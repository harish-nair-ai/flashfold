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

## Settings

| Setting | Default | |
|---|---|---|
| `enabled` | on | off gives you Claude Code's own summary |
| `budgetTokens` | 40000 | how large the digest and the kept messages may be together |

## Good to know

- `recall` matters. In [the project's test](../docs/benchmarks.md), questions about recent work were answered right 89% of the time with it and 47% from the digest alone, against 73% for the model's summary. That test used the library, on the author's own sessions, before this plugin existed.
- The first time Claude uses `recall`, it indexes your past sessions into `~/.cache/flashfold`. After that only what changed is read. Nothing leaves your machine.
- A subagent's compaction is left to Claude Code.
- The plugin uses Claude Code's `session.compact` hook, which its documentation does not describe yet, so an update could change it. Users of a similar plugin [report](https://github.com/tamaratran/fast-jev-compaction/issues/151) that Claude Code skips this hook for accounts in a Team organization.
- Not tested on Windows.

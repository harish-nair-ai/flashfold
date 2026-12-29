# flashfold for Codex and Gemini CLI

When Codex or Gemini CLI compacts a conversation, the model keeps a summary and loses the rest. The full text is still in the session file on your disk. This lets the model search that file and read any part of it back, along with every past session.

Codex:

```bash
codex mcp add flashfold -- uvx flashfold mcp --agent codex
```

Gemini CLI:

```bash
gemini mcp add -s user flashfold uvx flashfold mcp --agent gemini
```

These need [uv](https://docs.astral.sh/uv/). If you installed flashfold with pip, leave out `uvx`.

The model gets four tools: `search_sessions`, `list_sessions`, `session_digest` and `recall`. You can also ask for them, for example "search my past sessions for how we fixed the migration error".

Both apps still write their own summary when they compact, because neither lets a plugin replace it. For Claude Code, Pi and OpenCode, flashfold does replace it.

It reads `~/.codex/sessions`, `~/.codex/archived_sessions` and `~/.gemini/tmp`, and never changes them. The index is in `~/.cache/flashfold` and only your user can open it. flashfold makes no network calls. What a tool returns goes to your model provider, like the output of any other tool. Sub-agent sessions are left out. Codex sessions compressed as `.zst` need Python 3.14 or the `zstandard` package.

## Tested in the real apps

I made up a session of 126 steps, had Codex 0.180.0 and Gemini CLI 0.74.1 compact it, and then asked 12 questions with and without flashfold. The summary answered six of them. The other six were small details it had left out, such as how many tests passed in one run. No question mentioned flashfold or past sessions.

| Right answers | Codex | Codex with flashfold | Gemini CLI | Gemini CLI with flashfold |
|---|---|---|---|---|
| Details left out of the summary | 0 of 6 | 6 of 6 | 1 of 6 | 6 of 6 |
| Details in the summary | 6 of 6 | 6 of 6 | 6 of 6 | 6 of 6 |

The one Gemini CLI got right by itself was still in the messages it keeps.

Claude Sonnet was the model behind both apps, and it wrote the summary they both used. I haven't tested GPT or Gemini models, which may look things up less often. It's one small session on macOS, each question was asked once, and I picked the six details because the summary lacked them, so this shows that the lookup works, not how much a summary usually loses.

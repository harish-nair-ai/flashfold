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

Tried with Codex 0.180.0 and Gemini CLI 0.74.1 on macOS, with a scripted stand-in for the model. I haven't measured how often GPT or Gemini models look something up unprompted.

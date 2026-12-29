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

Google has stopped personal Google logins from working in Gemini CLI, so it needs an API key or a company account.

These need [uv](https://docs.astral.sh/uv/). If you installed flashfold with pip, leave out `uvx`.

The model gets four tools: `search_sessions`, `list_sessions`, `session_digest` and `recall`. You can also ask for them, for example "search my past sessions for how we fixed the migration error".

Some models don't think to look. If yours says it doesn't know, add this line to your `AGENTS.md` (Codex) or `GEMINI.md` (Gemini CLI):

```
If you need a detail from earlier work that you no longer have, such as an exact output, number or name, look it up with the flashfold MCP server before you rerun anything or say you do not know.
```

Both apps still write their own summary when they compact, because neither lets a plugin replace it. For Claude Code, Pi and OpenCode, flashfold does replace it.

It reads `~/.codex/sessions`, `~/.codex/archived_sessions` and `~/.gemini/tmp`, and never changes them. The index is in `~/.cache/flashfold` and only your user can open it. flashfold makes no network calls. What a tool returns goes to your model provider, like the output of any other tool. Sub-agent sessions are left out. Codex sessions compressed as `.zst` need Python 3.14 or the `zstandard` package.

## Tested in the real apps

I made up a session of 126 steps, had Codex 0.180.0 and Gemini CLI 0.74.1 compact it, and then asked 12 questions with and without flashfold. The summary answered six of them. The other six were small details it had left out, such as how many tests passed in one run. No question mentioned flashfold or past sessions.

| Right answers | Codex | Codex with flashfold | Gemini CLI | Gemini CLI with flashfold |
|---|---|---|---|---|
| Details left out of the summary | 0 of 6 | 6 of 6 | 1 of 6 | 6 of 6 |
| Details in the summary | 6 of 6 | 6 of 6 | 6 of 6 | 6 of 6 |

The one Gemini CLI got right by itself was still in the messages it keeps.

Claude Sonnet was the model behind both apps, and it wrote the summary they both used. That was with 0.6.0. With 0.6.1 it found all six details again in each app.

### GPT in Codex

I had GPT-6 Luna compact the same session in Codex and asked for the same six details. Its summary had none of them.

| | Missing details found |
|---|---|
| Codex by itself | 0 of 6 |
| With flashfold 0.6.0 | 1 of 6 |
| With flashfold 0.6.1 | 18 of 18, over three rounds |

With 0.6.0 GPT usually didn't look, because Codex had cut off the sentence that says when to. When it did look, it could find a command and miss its output. 0.6.1 fixes both.

### Gemini

I gave two Gemini models Claude's summary and asked for the six details. They ran in Google's Antigravity CLI 1.6.4, with flashfold reading the Gemini CLI session. flashfold can't read Antigravity's own sessions.

| Missing details found | Without flashfold | With 0.6.0 | With 0.6.1 | With 0.6.0 and the line above |
|---|---|---|---|---|
| Gemini Helium (medium) | 0 of 6 | 18 of 18 | 12 of 12 | not run |
| Gemini Hydrogen (medium) | 0 of 6 | 6 of 18 | 7 of 12 | 12 of 12 |

Whenever Hydrogen missed, it had never tried flashfold, so add the line if you use it. In this test the line was in `AGENTS.md`.

This is one small session on macOS, and I picked the six details because the summary lacked them. It shows that the lookup works, not how much a summary usually loses.

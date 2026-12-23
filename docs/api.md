# API reference

Everything below is importable from `flashfold` unless noted. All functions are pure Python, make no network calls, and never change the lists you pass in.

- [fold](#fold)
- [compact](#compact)
- [recall and recall_tool](#recall-and-recall_tool)
- [rebrief](#rebrief)
- [Archives](#archives)
- [Store](#store)
- [Claude Code transcripts](#claude-code-transcripts)
- [Token counting](#token-counting)
- [Adapters](#adapters)
- [Profiles](#profiles)
- [MCP server](#mcp-server)

## fold

```python
fold(history, *, window=128_000, trigger=None, budget=None, brief_tokens=600,
     brief_placement="inside", count_tokens=None, format=None, tail_share=None,
     human_text=None, state_tools=None, tail_block_chars=None, recall_tool_name="recall",
     weights=None, line_weights=None, cache=None, profile="flashfold") -> FoldResult
```

The messages to send the model for this history. Call it before every model call with the **whole** history, never with the messages a previous call returned.

| Option | Default | Meaning |
|---|---|---|
| `window` | `128_000` | the model's context window, in tokens |
| `trigger` | 70% of `window` | fold once the history is bigger than this |
| `budget` | 40% of `window` | the size a fold brings it down to |
| `brief_tokens` | `600` | room for older lines that match the newest user message; `0` turns the brief off |
| `brief_placement` | `"inside"` | `"inside"` puts the brief in the newest user message, `"before"` as its own message before it |
| `count_tokens` | `ceil(len / 3)` | any `str -> int` counter |
| `format` | detected | `"anthropic"`, `"openai"` or `"responses"` |
| `tail_share` | `0.25` | least share of the budget kept word for word; room the digest does not need is added to it |
| `human_text` | built in | `str -> str`: the part of a user message a person typed (drops harness tags like `<system-reminder>`) |
| `state_tools` | `None` | regex (or string) of tool names whose latest result is state worth keeping, e.g. a todo list |
| `tail_block_chars` | a sixteenth of the budget, at least 2,000 | the longest a single block in the kept tail may be before it is trimmed (the full text stays in the archive) |
| `recall_tool_name` | `"recall"` | the tool name the digest points to; `False` or `None` leaves refs out |
| `weights`, `line_weights` | tuned | override the scoring weights (advanced) |
| `cache` | shared | a `FoldCache`; the plain `fold` shares one across calls |
| `profile` | `"flashfold"` | see [Profiles](#profiles) |

Once a fold is made it is reused until the history passes the trigger again, so the start of each request stays the same and the provider's prompt cache keeps working. If the real size passes 85% of the window, it folds again at once.

**`FoldResult`**

| Field | Type | Meaning |
|---|---|---|
| `messages` | `list` | what to send the model, in the input's format |
| `sources` | `list[int]` | for each output message, the index of the history message it came from; `-1` for the digest |
| `compacted` | `bool` | whether anything is folded |
| `archive` | `Archive` | every original message, for `recall` |
| `tokens` | `int` | estimated size of `messages` |

**`FoldCache(max_messages=200_000, max_folds=64)`** holds message sizes and the folds already made. Pass your own per agent if you run many agents in one process; `clear()` empties it.

## compact

```python
compact(messages, *, budget=8_000, tail_share=0.25, count_tokens=None, human_text=None,
        weights=None, line_weights=None, recall_tool_name="recall", state_tools=None,
        archive=None, format=None, force=False, tail_block_chars=None,
        profile="flashfold") -> CompactResult
```

Compact once, to `budget` tokens. Returns the system messages, then one user message holding the digest, then the most recent messages word for word. If the history already fits, it comes back unchanged unless `force=True`.

To compact again later, pass the compacted messages plus new ones together with `archive=result.archive`. The digest is always rebuilt from the original messages, never from an older digest.

Default counter: `ceil(len / 4)`.

**`CompactResult`**: `messages`, `digest` (the digest text, `""` if nothing was cut), `archive`, `stats`, `sources` (for each output message, the index of the history message it stands for; `-1` for the digest).

An `archive` that is not the one the digest was built from raises `ValueError`.

**`CompactStats`**: `compacted`, `messages`, `tail_messages`, `turns`, `input_chars`, `input_tokens`, `output_tokens`, `digest_tokens`.

## recall and recall_tool

```python
recall(archive, request=None, *, ref=None, query=None, offset=None, max_chars=None, human_text=None,
       profile="flashfold") -> str
```

Read back what was folded. Pass the tool call's input as `request` (a dict with `ref`, `query`, `offset`, `max_chars`), or the same as keywords. A bare string is read as a ref when it looks like one and as a query otherwise.

- **Refs** come from the digest: `t12` is a whole turn, `m340` a message, `m340.2` one block of a message.
- **Queries** are keywords; the best matching blocks come back with their refs. With the default profile, blocks that hold a query word as a whole word (`apply_rule_7`, not `apply_rule_79`) rank first; `profile="foldback"` ranks exactly as foldback does.
- `offset` and `max_chars` page through long text.

It returns plain text for the model and never raises on bad input.

```python
recall_tool(format="anthropic", name="recall") -> dict
```

The tool definition to add to your tools: `"anthropic"`, `"openai"` (Chat Completions) or `"responses"`. `RECALL_SCHEMA` and `RECALL_DESCRIPTION` hold its parts if you build the tool yourself.

## rebrief

```python
rebrief(archive, message, *, max_tokens=600, count_tokens=None, visible=None,
        recall_tool_name="recall", tag="flashfold") -> str
```

The older lines of the archive that match `message`, quoted word for word, as a block to put in front of it. `fold` does this for you; use it directly only if you build your own loop around `compact`. Returns `""` when nothing matches well enough. `visible` (text or messages) leaves out lines the model can already see.

## Archives

An `Archive` holds the original messages and their format.

```python
save_archive(archive, *, gzip=False) -> str | bytes
load_archive(data) -> Archive
```

`load_archive` also reads archives saved by foldback's `saveArchive`.

## Store

```python
Store(path=":memory:", *, timeout=30.0)
```

Archives kept in SQLite with full-text search. Safe to share between threads of one process. Use it as a context manager or call `close()`.

| Method | What it does |
|---|---|
| `save(session, archive_or_messages, *, format=None, verify=False) -> int` | store a session; only messages added since the last save are written. Returns how many were written. `verify=True` compares every message to detect a rewritten history. |
| `recall(session, request=None, **kwargs) -> str` | `recall` on a stored session |
| `search(query, *, session=None, limit=10) -> list[Hit]` | full-text search, best first (BM25), across every session, one, or a list of them |
| `sessions() -> list[SessionInfo]` | every session, most recently updated first |
| `archive(session) -> Archive or None` | the stored archive |
| `delete(session) -> bool` | remove a session |

**`Hit`**: `session`, `ref`, `label`, `snippet`, `score`. **`SessionInfo`**: `id`, `format`, `messages`, `created`, `updated`.

## Claude Code transcripts

```python
read_claude_code(path) -> list[dict]        # a transcript file
parse_claude_code(jsonl) -> list[dict]      # transcript text
from_claude_code(records) -> list[dict]     # already parsed records
```

All three return Anthropic-format messages ready for `fold` or `compact`.

## Token counting

| Function | Counts |
|---|---|
| `estimate_fold_tokens(text)` | `ceil(len / 3)`, `fold`'s default, on the safe side for code and JSON |
| `estimate_tokens(text)` | `ceil(len / 4)`, the default of `compact` and `rebrief` |
| `chars_per_token(ratio)` | a counter for a ratio you measured |
| `tiktoken_counter(model_or_encoding="o200k_base")` | exact counts with `tiktoken` (`pip install "flashfold[tiktoken]"`) |

`detect_format(messages)` returns `"anthropic"`, `"openai"` or `"responses"`.

## Adapters

**LangChain 1.x**: `from flashfold.langchain import FoldMiddleware`

```python
FoldMiddleware(*, recall_tool_name="recall", human_text=None, **fold_options)
```

Agent middleware. Folds the messages each model call is sent (the agent's state keeps every message) and adds the `recall` tool, which reads from that state. Takes the options of `fold` except `format` and `brief_placement`. `flashfold.langchain.to_chat(message)` converts a LangChain message to a Chat Completions dict.

**OpenAI Agents SDK**: `from flashfold.openai_agents import Flashfold`

```python
Flashfold(*, runner=None, recall_tool_name="recall", human_text=None, **fold_options)
```

Takes the options of `fold` except `format` and `brief_placement`.

| Member | What it does |
|---|---|
| `recall` | the tool to add to your agent |
| `filter` | a `call_model_input_filter` for `RunConfig`, if you call `Runner` yourself |
| `await run(agent, input, *, run_config=None, session=None, **kwargs)` | `Runner.run` with the filter set |
| `run_sync(agent, input, **kwargs)` | the same, blocking |

## Profiles

| Profile | Output |
|---|---|
| `"flashfold"` (default) | learned ranking of paths, file names and code names; digest tagged `<flashfold v="1">` |
| `"foldback"` | byte for byte what foldback v0.3.1 and v0.4.0 write; digest tagged `<foldback v="1">` |

Both profiles read digests and briefs written by either, so you can switch at any time.

## MCP server

```bash
flashfold mcp [--projects ~/.claude/projects] [--db ~/.cache/flashfold/claude-code.db]
claude mcp add flashfold -- flashfold mcp
```

A Model Context Protocol server over stdio for your past Claude Code sessions. Tools:

| Tool | Arguments | Returns |
|---|---|---|
| `search_sessions` | `query`, `project?`, `limit?` | best matching blocks across sessions, each with a session id and ref |
| `list_sessions` | `project?`, `limit?` | the most recent sessions |
| `session_digest` | `session`, `budget?` | a flashfold digest of one session |
| `recall` | `session`, `ref?`, `query?`, `offset?`, `maxChars?` | part of a session word for word |

The index is updated before each tool call, reading only transcripts that changed. `FLASHFOLD_CLAUDE_PROJECTS` and `FLASHFOLD_DB` set the defaults. In Python, `flashfold.mcp.Sessions` gives the same tools as methods.

## Command line

`flashfold compact`, `flashfold recall`, `flashfold store` and `flashfold mcp`. Run `flashfold --help` or `flashfold <command> --help`. Also available as `python -m flashfold`.

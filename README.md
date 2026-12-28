<p align="center">
  <img src="https://raw.githubusercontent.com/harish-nair-ai/flashfold/main/docs/assets/logo.svg" alt="flashfold" width="390">
</p>

<p align="center">
  <b>Compact long AI agent conversations in milliseconds, without calling a model.</b><br>
  With its recall tool, a model answers more questions about earlier work than with its own summary. Loses nothing.
</p>

<p align="center">
  <a href="https://github.com/harish-nair-ai/flashfold/actions/workflows/test.yml"><img src="https://github.com/harish-nair-ai/flashfold/actions/workflows/test.yml/badge.svg" alt="tests"></a>
  <a href="https://pypi.org/project/flashfold/"><img src="https://img.shields.io/pypi/v/flashfold" alt="PyPI version"></a>
  <img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue" alt="python 3.10 to 3.13">
  <img src="https://img.shields.io/badge/dependencies-0-brightgreen" alt="zero dependencies">
  <img src="https://img.shields.io/badge/typed-yes-blue" alt="typed">
  <a href="https://github.com/harish-nair-ai/flashfold/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#integrations">Integrations</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="https://github.com/harish-nair-ai/flashfold/blob/main/docs/api.md">API reference</a> ·
  <a href="#faq">FAQ</a> ·
  <a href="https://github.com/harish-nair-ai/flashfold/blob/main/CHANGELOG.md">Changelog</a>
</p>

<p align="center">
  <a href="https://github.com/harish-nair-ai/flashfold/blob/media/flashfold-launch.mp4">
    <img src="https://raw.githubusercontent.com/harish-nair-ai/flashfold/media/preview.webp" alt="flashfold folds a long agent session in 79 ms, while the model's own summary takes 68.6 s and keeps fewer of the names the agent needs next" width="820">
  </a>
  <br>
  <sub>▶ <a href="https://github.com/harish-nair-ai/flashfold/blob/media/flashfold-launch.mp4">Watch the launch video</a> (1 minute, with sound)</sub>
</p>

---

When an agent's conversation outgrows the model's context window, most frameworks ask the model to summarize it. That takes about a minute, costs a full pass over the context, and drops the file paths and function names the agent needs a few steps later.

Even with a 1M token window, every turn re-sends the whole history: you pay for it on each request, the first token comes later, and models attend less well to details buried deep in a long context. Folding an 800k token session down to a 200k window sends [about 3.9x fewer input tokens](#cost-on-1m-context-models).

**flashfold does the same job with plain code.** The latest messages stay word for word, everything older becomes a compact digest, and nothing is thrown away: the agent can read any of it back with a `recall` tool.

Give your agent that tool. In a live question-and-answer test, answers were right 89% of the time with flashfold and `recall`, against 73% with the model's own summary. From the digest alone, without `recall`, they were right 47% of the time. See [Benchmarks](#benchmarks).

<p align="center">
  <img src="https://raw.githubusercontent.com/harish-nair-ai/flashfold/main/docs/assets/results.svg" alt="Names the agent needed later, still in context: flashfold 81.4% in 79 ms, foldback 50.6%, the model's own summary 34.4% in 68.6 s, last N tokens 25.5%" width="720">
</p>

|  | flashfold | Model's own summary |
|---|:---:|:---:|
| Time to compact | **79 ms** | 68.6 s |
| Names the agent needed later, still in context | **81.4%** | 34.4% |
| Cost | **free** | a model call over the whole chat |
| Same input gives the same output | **yes** | no |
| Can read back what was cut | **yes** | no |
| Questions answered right (31 sessions, 308 questions) | **89%** with `recall` | 73% |

<sub>Median over 135 real Claude Code compactions held out from tuning. See <a href="#benchmarks">Benchmarks</a>.</sub>

> Inspired by [foldback](https://github.com/parratt-labs/foldback). See [Acknowledgements](#acknowledgements).

## Table of contents

- [Features](#features)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Usage](#usage)
- [Integrations](#integrations)
- [Command line](#command-line)
- [Configuration](#configuration)
- [How it works](#how-it-works)
- [Benchmarks](#benchmarks)
- [Comparison](#comparison)
- [FAQ](#faq)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Features

- ⚡ **Fast.** About 79 ms for a full compaction, and about 1 ms per turn between folds.
- 🎯 **Keeps what matters.** A ranking fitted on real sessions keeps the paths, file names and code names the agent goes on to use.
- 🔁 **Lossless.** Every folded message stays in an archive the model can search and read back.
- 💾 **Prompt cache friendly.** It folds at fixed points, so the start of each request stays the same between folds.
- 🧩 **Works with what you have.** Anthropic, OpenAI Chat Completions and OpenAI Responses messages, Claude Code transcripts, LangChain 1.x and the OpenAI Agents SDK.
- 🔌 **Claude Code memory.** `flashfold mcp` lets Claude Code search and reread every past session on your machine.
- 🔀 **A proxy in place of compaction.** `flashfold proxy` folds every request on its way to the API, so Claude Code or any agent never waits for a summary.
- 📊 **See what compaction costs you.** `flashfold report` reads your own Claude Code transcripts and shows the waiting, the tokens and the names a summary dropped.
- 🗄️ **Built-in store.** Save archives to SQLite and search across every session.
- 🖥️ **Command line tool** for compacting, recalling and searching.
- 📦 **Zero dependencies**, fully typed, Python 3.10 to 3.13.
- 🔬 **Verified.** Its foldback-compatible profile matches foldback v0.3.1 and v0.4.0 output exactly on thousands of cases.

## Installation

```bash
pip install flashfold
```

With extras:

```bash
pip install "flashfold[langchain]"       # LangChain 1.x
pip install "flashfold[openai-agents]"   # OpenAI Agents SDK
pip install "flashfold[tiktoken]"        # exact token counts
```

To try the latest unreleased code: `pip install git+https://github.com/harish-nair-ai/flashfold`.

## Quickstart

Call `fold` before every model call, with your full history (`history` is your list of messages, `client` your Anthropic or OpenAI client):

```python
from flashfold import fold

result = fold(history, window=200_000)   # window = your model's context size, in tokens

response = client.messages.create(model=MODEL, max_tokens=4096, messages=result.messages)
```

That's the whole change. Until the history reaches 70% of the window, `result.messages` is your history unchanged. After that, older messages are folded into a digest and the request drops to about 40% of the window.

On a 1M context model you can still pass a smaller `window`, such as `200_000`, to cap what each request costs. flashfold folds as if the window were that size.

Keep appending to your own `history`, never to `result.messages`. flashfold rebuilds from the full history each time and caches its work, so this stays fast.

**Try it without an API key:** [`examples/quickstart.py`](https://github.com/harish-nair-ai/flashfold/blob/main/examples/quickstart.py) folds a made-up 160,000 token coding session for a 32k model.

```text
302 messages in, 24 out, about 15,199 tokens
```

## Usage

### Fold inside your agent loop

`fold` returns a `FoldResult`:

| Field | What it holds |
|---|---|
| `messages` | what to send the model |
| `compacted` | `True` if this call folded anything |
| `tokens` | estimated size of `messages` |
| `archive` | every original message, for `recall` |
| `sources` | for each output message, the index of the history message it came from (`-1` for the digest) |

### Let the model read back what was folded

Add the `recall` tool and answer its calls from the archive:

```python
from flashfold import fold, recall, recall_tool

tools = [*my_tools, recall_tool("anthropic")]   # or "openai", "responses"

result = fold(history, window=200_000)
...
if call.name == "recall":
    output = recall(result.archive, call.input)  # {"query": "rate limit"} or {"ref": "m340"}
```

The digest cites its sources as refs like `[m340]`, so the model knows exactly what to ask for.

### Compact once, by hand

```python
from flashfold import compact

result = compact(history, budget=8_000)   # budget in tokens

result.messages   # system messages, the digest, then the latest messages word for word
result.digest     # the digest text
result.stats      # sizes before and after

# compacting again later: pass the archive, so it rebuilds from the originals
again = compact(result.messages + new_messages, budget=8_000, archive=result.archive)
```

Save an archive with `save_archive(archive, gzip=True)` and load it with `load_archive(data)`.

### Store archives in SQLite

```python
from flashfold import Store

with Store("runs.db") as store:
    store.save("session-42", result.archive)   # writes only the new messages
    store.recall("session-42", {"query": "migration"})
    store.search("ECONNRESET")                  # full-text search across every session
    store.sessions()                            # what's stored
```

Safe to share between threads, and it survives restarts.

### Read Claude Code transcripts

```python
from pathlib import Path
from flashfold import compact, read_claude_code

history = read_claude_code(Path("~/.claude/projects/my-project/<session>.jsonl").expanduser())
print(compact(history, budget=8_000).digest)
```

## Integrations

<details open>
<summary><b>Claude Code (MCP server)</b></summary>

Give Claude Code a memory of every past session on your machine:

```bash
uv tool install flashfold          # or: pipx install flashfold
claude mcp add --scope user flashfold -- flashfold mcp
```

Claude Code starts `flashfold mcp` itself, so the `flashfold` command has to be on your `PATH` outside any virtualenv. `--scope user` makes it available in every project, not only the folder you ran the command in.

Claude Code then has four tools: `search_sessions` (full-text search across past sessions), `list_sessions`, `session_digest` (a flashfold digest of one session) and `recall` (read any part of a session word for word). The server indexes `~/.claude/projects` into `~/.cache/flashfold/claude-code.db`, only reads the transcripts, and updates the index as sessions change. It makes no network calls.

Ask things like *"How did we fix the migration error last week?"* or *"Which session touched `parseConfig`?"*.
</details>

<details open>
<summary><b>Claude Code (proxy, in place of its own compaction)</b></summary>

Run flashfold between Claude Code and the API, and Claude Code's conversation is folded on every request instead of being summarized by the model:

```bash
flashfold proxy --window 200000                 # leave it running
ANTHROPIC_BASE_URL=http://127.0.0.1:8788 claude
```

Until the conversation reaches 70% of `--window` each request goes to the API unchanged. After that, older messages become a flashfold digest and the request drops to about 40%. Claude Code sees the smaller size in each reply, so its own compaction doesn't start. Your API key or claude.ai login, every header and the response stream pass through untouched, and the newest turn is always sent word for word.

When a request is folded, the full conversation is saved to the same local index as the MCP server above, and the digest tells Claude which session to `recall` from. Add the MCP server too, so Claude can read back anything that was folded.

- `--window` is how much context to fold for. On a 1M token model, a smaller window still caps what each request costs.
- `--upstream` sends requests somewhere other than `https://api.anthropic.com`, such as your company's gateway. OpenAI Chat Completions and Responses requests are folded too.
- The proxy listens on `127.0.0.1` only, makes no other network calls and adds no dependencies.
- It learns how far its token estimate is from the API's count from each reply's usage, so long thinking or images don't push a request past the window.

Compaction by the model still happens if the API rejects a request as too long. Prompt caching keeps working, because a fold holds steady until the next one.
</details>

<details>
<summary><b>Anthropic SDK</b></summary>

```python
import anthropic
from flashfold import fold, recall, recall_tool

client = anthropic.Anthropic()
tools = [*my_tools, recall_tool("anthropic")]
history = [{"role": "user", "content": task}]

while True:
    folded = fold(history, window=200_000)
    reply = client.messages.create(model=MODEL, max_tokens=4096, tools=tools, messages=folded.messages)
    history.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in reply.content]})
    if reply.stop_reason != "tool_use":
        break
    history.append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": b.id,
         "content": recall(folded.archive, b.input) if b.name == "recall" else run_tool(b)}
        for b in reply.content if b.type == "tool_use"
    ]})
```

Full runnable version: [`examples/anthropic_agent.py`](https://github.com/harish-nair-ai/flashfold/blob/main/examples/anthropic_agent.py).
</details>

<details>
<summary><b>OpenAI SDK (Chat Completions)</b></summary>

```python
import json
from openai import OpenAI
from flashfold import fold, recall, recall_tool

client = OpenAI()
tools = [*my_tools, recall_tool("openai")]
history = [{"role": "user", "content": task}]

while True:
    folded = fold(history, window=128_000)
    msg = client.chat.completions.create(model=MODEL, tools=tools, messages=folded.messages).choices[0].message
    history.append(msg.model_dump(exclude_none=True))
    if not msg.tool_calls:
        break
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        out = recall(folded.archive, args) if call.function.name == "recall" else run_tool(call)
        history.append({"role": "tool", "tool_call_id": call.id, "content": out})
```

Full runnable version: [`examples/openai_agent.py`](https://github.com/harish-nair-ai/flashfold/blob/main/examples/openai_agent.py).
</details>

<details>
<summary><b>LangChain 1.x</b></summary>

```python
from langchain.agents import create_agent
from flashfold.langchain import FoldMiddleware

agent = create_agent(model, tools=tools, middleware=[FoldMiddleware(window=200_000)])
```

The middleware folds what each model call is sent and adds the `recall` tool. The agent's state, and whatever your checkpointer saves, keep every message. Example: [`examples/langchain_agent.py`](https://github.com/harish-nair-ai/flashfold/blob/main/examples/langchain_agent.py).
</details>

<details>
<summary><b>OpenAI Agents SDK</b></summary>

```python
from agents import Agent, SQLiteSession
from flashfold.openai_agents import Flashfold

ff = Flashfold(window=400_000)
session = SQLiteSession("my-run")   # any Agents SDK session; it keeps every item
agent = Agent(name="coder", instructions="...", tools=[*tools, ff.recall])

result = await ff.run(agent, "Fix the failing tests", session=session)   # or ff.run_sync(...)
```

`Flashfold` folds each model call's input through the SDK's `call_model_input_filter` and adds the `recall` tool. Your session keeps every item. Example: [`examples/openai_agents_sdk.py`](https://github.com/harish-nair-ai/flashfold/blob/main/examples/openai_agents_sdk.py).
</details>

## Command line

```bash
# show the digest of a Claude Code session
flashfold compact ~/.claude/projects/my-project/<session>.jsonl --budget 8000 --digest --stats

# compact a JSON list of messages, and keep what was cut
flashfold compact history.json --budget 8000 --out folded.json --archive run.archive.gz

# read back from the archive
flashfold recall run.archive.gz --query "parseConfig"
flashfold recall run.archive.gz --ref m340

# an MCP server over your past Claude Code sessions
flashfold mcp

# fold every request on its way to the model API (see Integrations)
flashfold proxy --window 200000

# what Claude Code's own compaction cost you, and what it dropped
flashfold report

# a SQLite store of archives
flashfold store save runs.db my-session history.json
flashfold store search runs.db "migration error"
flashfold store list runs.db
```

Input can be a JSON list of messages, JSON lines, a Claude Code transcript, or `-` for stdin. Run `flashfold <command> --help` for every option.

`flashfold report` reads your Claude Code transcripts (`~/.claude/projects` by default) and finds every compaction: how long you waited, how much context the summary re-read, and the paths, file names and code names the agent needed afterwards. It shows how many of those Claude's summary kept, and how many flashfold's digest of the same history, at the same size, would have kept. On the public transcripts in the benchmark it reads:

```text
flashfold report: 204 compaction(s) in 156 of 15602 transcript file(s) under .../agentic_coding_lab

  Waiting on compaction      4.1 h in total, 69 s median each
  Context summarized         34,233,681 tokens read again to write the summaries
  Triggered                  204 auto
  Names needed again after   251 (paths, file names and code names seen before the compaction)
    kept by Claude's summary 33%
    kept by flashfold        75% at the same size, in 83 ms median
```

Nothing leaves your machine. Add `--json` for the numbers alone.

## Configuration

| `fold(...)` option | Default | Meaning |
|---|---|---|
| `window` | `128_000` | the model's context window, in tokens |
| `trigger` | 70% of `window` | fold once the history is bigger than this |
| `budget` | 40% of `window` | the size a fold brings it down to |
| `brief_tokens` | `600` | room for older lines that match the newest message; `0` turns the brief off |
| `count_tokens` | about 3 characters per token (`compact` uses 4) | your own counter, e.g. `flashfold.tiktoken_counter()` |
| `recall_tool_name` | `"recall"` | the tool name the digest points to; `False` leaves refs out |
| `tail_share` | `0.25` | least share of the budget kept word for word; room the digest doesn't need goes there too |
| `tail_block_chars` | a sixteenth of the budget, at least 2,000 | the longest one block in the kept messages can be before it is clipped; the full text stays in the archive |
| `cache` | shared | a `FoldCache`, if you want one per agent |
| `profile` | `"flashfold"` | `"foldback"` gives output identical to foldback v0.3.1 and v0.4.0 |

`compact(...)` takes `budget` (default `8_000`), `tail_share`, `archive`, `force`, and the same `count_tokens`, `recall_tool_name` and `profile`. Every option is in the [API reference](https://github.com/harish-nair-ai/flashfold/blob/main/docs/api.md).

## How it works

```mermaid
flowchart LR
    A[Full history] --> B[Split into turns]
    B --> C[Track files, commands,<br>errors, URLs, names]
    C --> D[Score every line]
    D --> E[Fill the budget,<br>best lines first]
    C --> F[Rank names the agent<br>will need next]
    E --> G[Digest + latest messages<br>word for word]
    F --> G
    A --> H[(Archive)]
    H -. recall tool .-> G
```

1. **Parse.** Split the history into turns and track every file, command, error, URL and code name it touches.
2. **Score.** Rate each line of the conversation with a small linear model (from foldback) and fill the budget with the most useful lines first.
3. **Rank names.** List the paths, file names and code names the agent is most likely to need next, ranked by a model fitted on real sessions. This is flashfold's main addition.
4. **Render.** Write the digest in sections (timeline, files, commands, web, errors, state, names, work in progress) and keep the latest messages word for word.
5. **Brief.** Before the newest user message, quote the older lines that message is about, word for word.

No model is called at any step. The same input always gives the same output.

## Benchmarks

Each case is a point where a real Claude Code session was compacted. The score is how many of the file paths, file names and code names the agent used after that point (seen before it, and not re-read in between) are still in the compacted context. Every method gets the same size. Weights were tuned on a dev split, and these held-out results were scored once.

| Held-out test | flashfold | foldback | Model's summary | Last N tokens |
|---|:---:|:---:|:---:|:---:|
| 135 recorded compactions (247 items) | **81.4%** | 50.6% | 34.4% | 25.5% |
| 1,174 cut points in long sessions (17,135 items) | **91.7%** | 71.5% | n/a | 58.3% |
| A different kind of agent: math research (278 items) | **75.2%** | 52.2% | n/a | 45.0% |
| Median time per compaction | 79 ms | 65 ms | 68.6 s | 2 ms |

By kind, on recorded compactions flashfold keeps 89% of file names (foldback 60%), 83% of code names (61%) and 73% of paths (29.5%).

**Known limits**

- These numbers measure what the compacted context *contains*, not how well a model answers from it. [`bench/live.py`](https://github.com/harish-nair-ai/flashfold/blob/main/bench/live.py) runs that question-and-answer test with your own API key. On 31 of the author's own Claude Code sessions (308 questions about recent work), answers were right 89% of the time with flashfold and one round of `recall`, 73% with the model's own summary, and 47% with flashfold's digest and no `recall`.
- 148 of the 150 recorded sessions come from one project of small coding exercises. The math research row is the check on that.
- flashfold keeps fewer URLs than foldback (24% against 29%, on only 17 URLs) and is about 20% slower.

### Cost on 1M-context models

A long agent session that adds 2,000 tokens a step for 400 steps ends at 800k tokens, which fits a 1M window. Without folding, the 400 requests send 160.4M input tokens in total. With `fold(history, window=200_000)` they send 41.05M, about 3.9x fewer, and each request averages about 103k tokens instead of about 400k. With `window=400_000` the saving is about 2.1x.

This is an arithmetic model, not a measured bill: run [`bench/cost.py`](https://github.com/harish-nair-ai/flashfold/blob/main/bench/cost.py) with your own step size and window. Prompt caching makes re-sent tokens cheaper, but they still bill and still add time to the first token. flashfold keeps each request's start the same between folds, so caching still works with it.

Full method, data sources and how to reproduce: [docs/benchmarks.md](https://github.com/harish-nair-ai/flashfold/blob/main/docs/benchmarks.md).

## Comparison

|  | flashfold | foldback | Model summary (most frameworks) | Dropping old messages |
|---|:---:|:---:|:---:|:---:|
| Language | Python | TypeScript | any | any |
| Needs a model call | no | no | yes | no |
| Time | milliseconds | milliseconds | about a minute | instant |
| Same output every time | ✅ | ✅ | ❌ | ✅ |
| Lossless, with recall | ✅ | ✅ | ❌ | ❌ |
| Learned ranking of names to keep | ✅ | ❌ | n/a | ❌ |
| SQLite store with search | ✅ | ❌ | ❌ | ❌ |
| LangChain and OpenAI Agents adapters | ✅ | ❌ | varies | varies |
| Command line tool | ✅ | ❌ | ❌ | ❌ |
| MCP server for past Claude Code sessions | ✅ | ❌ | ❌ | ❌ |
| Proxy that folds any agent's requests | ✅ | ❌ | ❌ | ❌ |

## FAQ

<details>
<summary><b>Does the model lose anything when a conversation is folded?</b></summary>

Nothing is deleted. Every original message is in the archive, and the digest points at it with refs like `[m340]`. When the model needs an exact detail, it calls `recall` and gets the original text back.
</details>

<details>
<summary><b>My model has a 1M token window. Do I still need this?</b></summary>

Not to stay under the limit, but it still helps. Every turn re-sends the whole history, so a long session on a 1M model costs more and answers slower with each step, and details far back are easier for the model to miss. Folding at a smaller `window`, such as `200_000`, sends about 3.9x fewer input tokens over an 800k token session (see [Cost on 1M-context models](#cost-on-1m-context-models)), and `recall` brings back anything the agent needs from what was folded.
</details>

<details>
<summary><b>Will it break my prompt caching?</b></summary>

No. `fold` only folds at fixed points (70% of the window by default) and then holds that fold steady, so between folds each request starts exactly like the one before.
</details>

<details>
<summary><b>Which message formats work?</b></summary>

Anthropic Messages, OpenAI Chat Completions and OpenAI Responses, detected automatically, plus Claude Code transcripts through `read_claude_code`. The output is in the same format as the input.
</details>

<details>
<summary><b>How accurate is the token count?</b></summary>

By default `fold` estimates about 3 characters per token, which errs on the safe side for code and JSON, and `compact` estimates about 4. For exact counts pass `count_tokens=flashfold.tiktoken_counter()` (needs `tiktoken`, which downloads its encoding file the first time it runs) or any function that takes a string and returns a number.
</details>

<details>
<summary><b>Is it a drop-in replacement for foldback?</b></summary>

For Python users, yes. `profile="foldback"` gives output identical to foldback v0.3.1 and v0.4.0, checked field by field. The default profile keeps more of what the agent needs next.
</details>

<details>
<summary><b>Does it send my data anywhere?</b></summary>

No. flashfold runs locally, makes no network calls and has no dependencies. Only `bench/live.py`, which you run yourself, calls a model provider.
</details>

## Roadmap

- [x] Release on PyPI
- [ ] Publish live question-and-answer results from `bench/live.py`
- [ ] Add more varied public sessions to the benchmark
- [ ] Keep more URLs
- [x] Replace Claude Code's own compaction (`flashfold proxy`)

Ideas and requests are welcome in [issues](https://github.com/harish-nair-ai/flashfold/issues).

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/harish-nair-ai/flashfold/blob/main/CONTRIBUTING.md) for setup, tests and how to rerun the benchmark. Please follow the [Code of Conduct](https://github.com/harish-nair-ai/flashfold/blob/main/CODE_OF_CONDUCT.md), and report security issues as described in [SECURITY.md](https://github.com/harish-nair-ai/flashfold/blob/main/SECURITY.md).

## Acknowledgements

flashfold builds on the ideas, the digest design, the line scoring model and the benchmark of [foldback](https://github.com/parratt-labs/foldback) by parratt-labs (MIT). Its copyright notice is kept in [LICENSE](https://github.com/harish-nair-ai/flashfold/blob/main/LICENSE). Thank you to its authors, and to the authors of the public transcripts used in the benchmark: [marcoemrich/agentic_coding_lab](https://github.com/marcoemrich/agentic_coding_lab) and [ryantuck/erdos-ai](https://github.com/ryantuck/erdos-ai).

If you use flashfold in research, see [CITATION.cff](https://github.com/harish-nair-ai/flashfold/blob/main/CITATION.cff).

## License

[MIT](https://github.com/harish-nair-ai/flashfold/blob/main/LICENSE)

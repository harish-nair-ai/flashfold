# flashfold

**Compact AI agent chat histories in milliseconds, by rule, with no model call. And keep more of what the agent needs next.**

flashfold is inspired by [foldback](https://github.com/parratt-labs/foldback) by parratt-labs, and starts from a faithful Python port of it: with `profile="foldback"` it writes byte for byte what foldback v0.3.1 writes, checked against the original on thousands of cases. On top of that, flashfold learns which names a session goes on to need, and on held-out real coding sessions it keeps **79.8%** of them where foldback keeps 50.6% and the model's own summary keeps 34.4%. Full credit for the approach goes to foldback; see [What flashfold adds](#what-flashfold-adds).

```bash
pip install git+https://github.com/harish-nair-ai/flashfold
```

No dependencies. Python 3.9 or newer.

## Why not ask an LLM to compact?

When an agent's context fills up, the usual fix is to send the whole conversation to a model and wait for a summary. In the Claude Code sessions below that took a median of **68.6 seconds**, cost a full pass over the context, could give a different summary each time, and still lost most of the file paths and function names the agent needed a few steps later.

flashfold does the same job with plain code: **76 ms**, the same output every time, and nothing is thrown away. Everything it folds stays in an archive the model can read back with a `recall` tool.

## Results

Held-out sessions only: the weights were tuned on a separate dev split, and the test split was scored once at the end.

**What the agent needed next.** For each compaction, the items are the file paths, file names, code names and URLs that the agent used *after* the compaction, that appeared *before* it, and that it never re-read in between. A compacted context "keeps" an item if the item is in it.

| Held-out test | flashfold | foldback | Model's own summary | Last-N tokens |
|---|---|---|---|---|
| 135 real Claude Code compactions (247 items) | **79.8%** | 50.6% | 34.4% | 25.5% |
| 1,174 cut points in long sessions (17,135 items) | **91.4%** | 71.5% | n/a | 58.3% |
| Out-of-domain sessions (math research agent, 278 items) | **74.8%** | 52.2% | n/a | 45.0% |
| Specific words of the model's summary kept | **33.0%** | 29.7% | 100% | 21.5% |
| Median time per compaction | 76 ms | 66 ms | 68.6 s | 2 ms |

Every version gets the same size: the size of the model's summary plus the messages it kept (or 2.6% of the history at cut points, the median share in the recorded compactions).

By kind, on the recorded compactions flashfold keeps 84% of file names (foldback 60%), 83% of code names (61%) and 72% of paths (29%).

**What is not better.**
- URLs: flashfold keeps 23.5% of the few URLs at cut points (17 items) against foldback's 29.4%. Too few to tune on.
- Speed: flashfold is about 15% slower than the foldback profile, because it also reads tool results for names.
- The data is narrow: 148 of the 150 recorded sessions are one team's agent experiments on small coding katas. The out-of-domain row is the check on that, and it holds up, but more varied public sessions would make these numbers stronger.
- These numbers measure what the context *contains*, not whether a model answers better from it. foldback's own live test (DeepSeek and Grok answering questions) found its digest beat a model summary; `bench/live.py` runs that test for flashfold with your own API key. It has not been run for this release.

## Use it

### In your own agent loop

```python
from flashfold import fold

# before every model call, with the whole history
r = fold(history, window=200_000)
send(r.messages)          # keep appending to `history`, never to r.messages
```

Nothing changes until the chat fills 70% of the window. Then the older part is folded into a digest and the request drops to about 40% of the window. Between fold points every request starts exactly like the one before, so the provider's prompt cache keeps hitting. Before the newest user message, `fold` adds a short brief: the old lines that message is about, quoted word for word.

`history` is the list you already send: Anthropic, OpenAI Chat Completions or OpenAI Responses messages.

### Compact by hand

```python
from flashfold import compact, recall, rebrief

r = compact(history, budget=8000)
r.messages                 # system messages, the digest, then the recent messages word for word
r.stats.output_tokens

# anything folded away can be read back
recall(r.archive, {"query": "rate limit"})
recall(r.archive, {"ref": "m340"})

# compact again later: pass the archive, and it rebuilds from the originals
r2 = compact(r.messages + new_messages, budget=8000, archive=r.archive)
```

Give the model the `recall` tool (`flashfold.recall_tool("anthropic")`, or `"openai"`, `"responses"`) and answer its calls with `recall(archive, call_input)`.

### LangChain (1.x)

```python
from langchain.agents import create_agent
from flashfold.langchain import FoldMiddleware

agent = create_agent(model, tools=tools, middleware=[FoldMiddleware(window=200_000)])
```

### OpenAI Agents SDK

```python
from agents import Agent
from flashfold.openai_agents import Flashfold

ff = Flashfold(window=400_000)
agent = Agent(name="coder", instructions="...", tools=[*tools, ff.recall])
result = await ff.run(agent, items, session=session)    # or ff.run_sync(...)
```

Both adapters fold what each model call is sent, add the `recall` tool, and leave your stored messages untouched. Install with `pip install "flashfold[langchain]"` or `"flashfold[openai-agents]"` (Python 3.10+).

### Keep archives in SQLite

```python
from flashfold import Store

with Store("runs.db") as store:
    store.save("session-42", r.archive)            # writes only the new messages
    store.recall("session-42", {"query": "migration"})
    store.search("ECONNRESET")                     # full-text search across every session
```

Safe to share between threads; survives restarts.

### Command line

```bash
flashfold compact ~/.claude/projects/myproj/session.jsonl --budget 8000 --digest
flashfold compact history.json --budget 8000 --out folded.json --archive run.archive.gz
flashfold recall run.archive.gz --query "parseConfig"
flashfold store save runs.db my-session history.json
flashfold store search runs.db "migration error"
```

Claude Code transcripts (`.jsonl`) are read directly; so is `flashfold.read_claude_code(path)` in Python.

### Profiles

`profile="flashfold"` (the default) uses the learned name ranking. `profile="foldback"` reproduces foldback exactly, for anyone who needs output identical to the TypeScript package.

## How it works

flashfold parses the history into turns, tracks every file, command, error, URL and code name it touches, and scores each line of the conversation with a small linear model (from foldback). It then fills the budget greedily, best value per character first, and lays the result out as a digest with sections: timeline, files, commands, web, errors, state, names and work in progress. The most recent messages stay word for word.

What flashfold changes is the names section. foldback lists code names from the conversation's prose and tool inputs, ranked by how often and how recently they came up. flashfold also collects file paths and file names, also reads tool results (a function the agent saw in a file it opened is one it may need), leaves out names the kept messages already show, and ranks them with a logistic model fitted on what real sessions went on to use (`src/flashfold/names.py`, 13 features). That one change accounts for the gains above.

## What flashfold adds

- **Learned name ranking** that keeps far more of the paths, file names and code names an agent needs next, tuned on a dev split and tested on held-out sessions.
- **Profiles**: the tuned default, or byte-identical foldback output.
- **SQLite store** for archives, with incremental saves, full-text search across sessions, and recall after a restart.
- **Python adapters** for LangChain 1.x middleware and the OpenAI Agents SDK.
- **Command line tool** for compacting, recalling and searching.
- **A public, reproducible benchmark** in Python: case extraction that matches foldback's on all 198 recorded compactions, 1,717 more cut points, a dev/test split, weight fitting, and a live question-answer test for any OpenAI-compatible API.
- **Verification against the original**: a differential runner that compares every stage with the TypeScript package, plus a golden test in CI.

## Verified against foldback

`profile="foldback"` was compared field by field with foldback v0.3.1 on all 198 real recorded compactions and on more than 3,600 generated conversations (compact at many budgets, repeated compaction with an archive, fold across growing histories, recall, the brief, archive round trips, Claude Code transcripts, emoji, lone surrogates, malformed tool calls). Every output matched. JavaScript's number formatting, sorting, regular expressions, UTF-16 string lengths and `Math` functions are reproduced exactly. See `verify/README.md` to run it yourself.

## Reproduce the benchmark

```bash
sh bench/fetch_data.sh        # public transcripts, at fixed commits (about 4 GB)
PYTHONPATH=src python bench/cases.py bench/data/transcripts --out bench/data/rec.jsonl --cuts bench/data/cuts.jsonl
PYTHONPATH=src python bench/heldout.py bench/data/rec.jsonl bench/data/cuts.jsonl
```

Data: [marcoemrich/agentic_coding_lab](https://github.com/marcoemrich/agentic_coding_lab) (MIT, commit `f297714`) and [ryantuck/erdos-ai](https://github.com/ryantuck/erdos-ai) (Unlicense, commit `8c15e5b`). The exact files are listed in `bench/data/transcripts.tsv`; a file's name decides its split (FNV-1a hash, 30% dev). `bench/fit_names.py` refits the name ranking on the dev split. `bench/live.py` runs the model question-answer test: it sends transcript text to the provider you choose, caches every reply, and has `--dry-run` and `--fake` modes.

Results of this release are in `bench/heldout-results.json`.

## Credits

flashfold is built on the ideas, the digest design, the line model and the original benchmark of [foldback](https://github.com/parratt-labs/foldback) by parratt-labs, released under the MIT licence. Its copyright notice is kept in `LICENSE`. Thank you to the foldback authors, and to the authors of the public transcripts used for the benchmark.

## Licence

MIT. See `LICENSE`.

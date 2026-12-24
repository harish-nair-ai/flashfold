# Benchmarks

How flashfold was measured, what the numbers mean, and how to reproduce them.

## What is measured

Each case is a point where a real Claude Code session was compacted. For that point, the **items** are the file paths, file names, code names and URLs that the agent used *after* the compaction, that appeared *before* it, and that it never re-read in between. A compacted context **keeps** an item if the item appears in it.

Every method gets the same size: the size of the model's summary plus the messages it kept, or, at cut points, 2.6% of the history (the median share in the recorded compactions).

## Data

| Source | License | Commit | Used for |
|---|---|---|---|
| [marcoemrich/agentic_coding_lab](https://github.com/marcoemrich/agentic_coding_lab) | MIT | `f297714` | recorded compactions and cut points |
| [ryantuck/erdos-ai](https://github.com/ryantuck/erdos-ai) | Unlicense | `8c15e5b` | out-of-domain check (a math research agent) |

The exact files are listed in [`bench/data/transcripts.tsv`](../bench/data/transcripts.tsv) (804 rows). A file's name decides its split: FNV-1a hash modulo 10, values 0 to 2 are dev (30%), the rest test. All tuning used the dev split only. The test split was scored once, at the end.

## Results (held-out test split)

| Test | flashfold | foldback | Model's own summary | Last N tokens |
|---|:---:|:---:|:---:|:---:|
| 135 recorded compactions (247 items) | **81.4%** | 50.6% | 34.4% | 25.5% |
| 1,174 cut points in long sessions (17,135 items) | **91.7%** | 71.5% | n/a | 58.3% |
| Out of domain: math research agent (278 items) | **75.2%** | 52.2% | n/a | 45.0% |
| Specific words of the model's summary kept | **33.3%** | 29.7% | 100% | 21.5% |
| Median time per compaction (recorded) | 79 ms | 65 ms | 68.6 s | 2 ms |
| Median time per compaction (cut points) | 52 ms | 44 ms | n/a | n/a |

By kind, on the recorded compactions:

| Kind | flashfold | foldback |
|---|:---:|:---:|
| File names | 89% | 60% |
| Code names | 83% | 61% |
| Paths | 73% | 29.5% |

Raw numbers: [`bench/heldout-results.json`](../bench/heldout-results.json).

The first three rows are from version 0.2.0, which was scored on the test split once. Version 0.1.1 scored 81.8%, 91.7% and 75.2%: one item of the 247 differs, because 0.2.0 gives more of the budget to recent messages. The times are from version 0.1.1; the speed did not change. Version 0.1.0 scored 79.8%, 91.4% and 74.8% on the first three rows. The change between them is a bug fix in how names are read from tool input JSON, found by reading a real digest rather than by tuning, and it improves the dev split as well (77.9% to 79.4% on recorded compactions).

## Speed inside an agent loop

Simulating an agent that calls `fold` every turn on a 1,056 message session:

| Window | Median per turn | Slowest turn (a new fold) | Mean |
|---|:---:|:---:|:---:|
| 32k | 0.96 ms | 203 ms | 6.06 ms |
| 128k | 1.18 ms | 238 ms | n/a |

## Cost on 1M-context models

[`bench/cost.py`](../bench/cost.py) models the input tokens a long session sends. Each step adds 2,000 tokens and re-sends the whole request, for 400 steps (an 800k token session).

| Setting | Input tokens over 400 requests | Average per request |
|---|:---:|:---:|
| No folding | 160.4M | about 401k |
| `fold(window=400_000)` | 76.2M | about 191k |
| `fold(window=200_000)` | 41.05M | about 103k |

This is arithmetic, not a measured bill, and it does not measure answer quality. Prompt caching lowers the price of re-sent tokens but does not remove it, and does not remove the time it adds to the first token. flashfold holds each fold steady, so the start of each request stays cacheable between folds.

## What is not better

- **URLs.** flashfold keeps 23.5% of the URLs at cut points against foldback's 29.4%. There are only 17 such URLs, too few to tune on.
- **Speed.** flashfold is about 20% slower than the foldback profile, because it also reads tool results for names.
- **Narrow data.** 148 of the 150 recorded sessions come from one team's agent experiments on small coding exercises. The out-of-domain row checks this and holds up, but more varied public sessions would make the numbers stronger.
- **Containment, not answers.** These numbers measure what the context contains, not whether a model answers better from it. foldback's own live test (models answering questions from the digest) found its digest beat a model summary. [`bench/live.py`](../bench/live.py) runs that test for flashfold with your own API key. On 31 of the author's own Claude Code sessions (308 questions about recent work, answered by Claude Haiku and graded by Claude Sonnet), answers were right 89.0% of the time with flashfold and one round of `recall`, 72.7% with the model's own summary, 57.8% with the last messages only, and 47.1% with flashfold's digest and no `recall`. Those sessions are private, so this result cannot be reproduced from public data.

## Reproduce

```bash
sh bench/fetch_data.sh        # public transcripts at fixed commits, about 1.2 GB
PYTHONPATH=src python bench/cases.py bench/data/transcripts --out bench/data/rec.jsonl --cuts bench/data/cuts.jsonl
PYTHONPATH=src python bench/heldout.py bench/data/rec.jsonl bench/data/cuts.jsonl
```

- `bench/fit_names.py` refits the name ranking on the dev split.
- `bench/live.py` runs the model question-and-answer test against any OpenAI-compatible API. It sends transcript text to the provider you choose, caches every reply, and has `--dry-run` and `--fake` modes. Set `LIVE_API_KEY` (or `OPENAI_API_KEY`), and optionally `LIVE_BASE_URL`, `LIVE_MODEL` and `LIVE_JUDGE_MODEL`.

## Verified against foldback

With `profile="foldback"`, flashfold was compared field by field with foldback v0.3.1 (commit `7ec8874`) on all 198 recorded compactions and on more than 3,600 generated conversations: compaction at many budgets, repeated compaction with an archive, `fold` across growing histories, `recall`, the brief, archive round trips, Claude Code transcripts, emoji, lone surrogates and malformed tool calls. Every output matched. foldback v0.4.0 (commit `64ba0c2`) writes byte-identical output to v0.3.1 on 240 generated conversations, so the match holds for both versions. JavaScript's number formatting, sorting, regular expressions, UTF-16 string lengths and `Math` functions are reproduced exactly. A golden test runs in CI; [`verify/README.md`](../verify/README.md) shows how to rerun the full check.

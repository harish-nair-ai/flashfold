# Changelog

All notable changes to flashfold are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.6.1] - 2026-12-29

### Changed
- `recall` with the ref of a tool call also returns that call's output, within the same size limit. Before, it gave only the call, and the model had to find the output itself.
- Searches put flashfold's own earlier lookups after everything else. They repeat the query, so in a session that had been searched before they came first. An index written by an older version is updated the first time it is opened.
- The MCP server's instructions for Codex and Gemini CLI fit in the 250 characters Codex shows the model. Before, the end of them was cut off, and that is the part that says when to look something up.

### Documentation
- Results with GPT in Codex: it found 1 of 6 details its own summary had lost with 0.6.0, and 18 of 18 over three rounds with this version. See [docs/codex-and-gemini-cli.md](docs/codex-and-gemini-cli.md).

## [0.6.0] - 2026-12-29

### Added
- `flashfold mcp --agent codex` and `--agent gemini` let Codex and Gemini CLI search and read back their own sessions, including what came before a compaction. See [docs/codex-and-gemini-cli.md](docs/codex-and-gemini-cli.md).

### Fixed
- `compact` no longer fails on a tool result with a part whose `type` is a list or an object.

## [0.5.0] - 2026-12-29

### Added
- A Pi extension. `pi install git:github.com/harish-nair-ai/flashfold` replaces Pi's compaction summary with a flashfold digest and adds a `flashfold_recall` tool. See [pi/README.md](pi/README.md).
- An OpenCode plugin. `"plugin": ["flashfold@git+https://github.com/harish-nair-ai/flashfold.git"]` folds the older messages of long sessions before each request and adds a `flashfold_recall` tool. See [opencode/README.md](opencode/README.md).
- `bench/agents.py` compares flashfold with Pi's and OpenCode's own compaction in the real apps, on your sessions. On 22 stretches of the author's, answers were right 89.6% of the time against Pi's 65.5% (87.5% at Pi's size), and 90.7% against OpenCode's 56.8% (79.1% at OpenCode's size).
- `flashfold report` reads your Claude Code transcripts and shows how long its own compactions took and how many of the names Claude needed afterwards were still there. `--share` prints totals only, with nothing that names your files or projects.

## [0.4.0] - 2026-12-28

### Added
- A Claude Code plugin. `/plugin install flashfold --marketplace harish-nair-ai/flashfold` replaces Claude Code's own compaction with a flashfold digest, in a fraction of a second and with no model call, and brings the `recall` tools with it. See [claude-code/README.md](claude-code/README.md).
- `flashfold claude-compact`, the command the plugin runs.
- `bench/head_to_head.py` compares the plugin with Claude Code's own `/compact` on your sessions. On 35 compactions of the author's, answers were right 92.4% of the time against 54.1%, and 81.7% with the plugin held to the same size.
- `bench/live.py` has an `llm_recall` arm: the model's own summary with the same `recall` tool over the same archive, so the recall arm's lead can be split between the digest and the lookups.

### Fixed
- Claude Code transcripts: messages that Claude Code writes a second time after a compaction, and a digest a plugin put there, are no longer read as new messages.
- `flashfold mcp` finds sessions when `CLAUDE_CONFIG_DIR` points somewhere other than `~/.claude`.

### Documentation
- The README says what `recall` adds (answers right 89% of the time with it, 47% from the digest alone), that `tail_share` is a minimum, how long blocks in the kept messages are clipped (`tail_block_chars`), and that `compact` counts about 4 characters per token. The launch video and preview show the current held-out result, 81.4%.

## [0.3.0] - 2026-12-27

### Changed
- `recall` search answers plain questions better. A report or test run printed many times is shown once, code names made of the question's words come first ("first insurance surcharge rate" finds `FIRST_INSURANCE_SURCHARGE_RATE`), and a reply shows up to 12 blocks instead of 8.
- Short blocks in a search reply leave their unused room to the longer ones.

### Fixed
- A `recall` search reply stays inside `max_chars`. With small limits, or tools with long names, it could be several times longer.

`profile="foldback"` output is unchanged.

## [0.2.0] - 2026-12-24

### Changed
- `compact` and `fold` use the whole budget. Before, room the digest had no use for was left empty (as much as a third of a `fold` budget); now it goes to more recent messages, word for word. `tail_share` is the least they get.
- Long results in the kept messages are clipped at a sixteenth of the budget instead of always at 2,000 characters, so a `fold` of a 200k window keeps recent file reads whole.
- `recall` search understands plain questions: filler words are left out, other forms of a word match (`retries` finds `retry`), and blocks where the query's words stand close together come first.
- `bench/fetch_data.sh` downloads only the files the benchmark needs.

### Fixed
- The budget is a ceiling in cases where it was not: images and documents inside tool results (they were not counted at all), many tool results in one step, tool inputs made of many small values, tool arguments that are not JSON, and long messages split into parts. Media that does not fit is replaced by a line saying where `recall` finds it.
- Clipping an OpenAI Responses tool result no longer cuts through the image data inside it, and clipping an Anthropic one no longer drops its images.
- The caches are bounded by the text they hold as well as by their number of entries.
- SDK message objects are held to the budget and cached by `fold` like dicts are.
- Tool results are paired with the latest call that has their id, so servers that reuse ids in every step work. Parallel OpenAI Responses calls keep their results when a fold lands between them.
- `system` and `developer` messages given in the middle of a conversation are kept after the digest, and `recall` finds them.
- `fold` with a large system message no longer folds again on every call.
- A changed system prompt is the one sent when compacting again with an archive, and an archive of another conversation is refused.
- `session_digest` and `flashfold compact --digest` cover the newest work too.
- `Store`: several processes can open and save at once, a failed save keeps the stored session, and half an emoji in a message is no longer an error.
- MCP server: malformed requests get an error reply, one bad transcript does not stop the others, the project filter finds every match, and the index is readable by its owner only.
- Command line: line separators inside JSON strings lose no messages, skipped lines are reported, `{"messages": [...]}` is read, and a failed run leaves the `--out` file as it was.
- Long texts full of unclosed tags or heredocs no longer take seconds.

`profile="foldback"` output is unchanged.

## [0.1.3] - 2026-12-20

### Changed
- Docs: foldback is credited as the inspiration, and the foldback-compatible profile is documented as matching foldback v0.4.0 as well as v0.3.1.

## [0.1.2] - 2026-12-20

### Changed
- Published on PyPI: install with `pip install flashfold`. The source distribution now includes the tests, their data and `verify/`, so its tests run.

### Added
- A release workflow that publishes to PyPI with Trusted Publishing when a GitHub release is published.
- `bench/cost.py` and a "Cost on 1M-context models" section in the README and docs: folding an 800k token session at `window=200_000` sends about 3.9x fewer input tokens.
- A launch video and an animated preview at the top of the README. Both live on the `media` branch, so installing from GitHub doesn't download them.

## [0.1.1] - 2026-12-16

### Fixed
- Names in the digest no longer pick up an `n` or `t` from escaped newlines and tabs in tool input JSON (`nLean` for `Lean`), and paths no longer run into Markdown link targets. Held-out results improve to 81.8% on recorded compactions (from 79.8%) and 91.7% at cut points (from 91.4%); the dev split improves too.

- `recall` search ranks blocks that hold a query word as a whole word first, so `apply_rule_7` finds `apply_rule_7` before `apply_rule_79`. `profile="foldback"` keeps foldback's ranking.

### Added
- `flashfold mcp`: an MCP server that lets Claude Code search and reread past sessions (`search_sessions`, `list_sessions`, `session_digest`, `recall`).
- Help text for every command line option.
- README rewritten in a standard layout, with an API reference, a benchmark page, runnable examples, a contributing guide, a code of conduct, a security policy, a citation file and issue templates.

## [0.1.0] - 2026-12-15

First release.

### Added
- `fold`, `compact`, `recall` and `rebrief`: rule-based compaction of agent chat histories with no model call, for Anthropic, OpenAI Chat Completions and OpenAI Responses messages.
- A learned ranking of the paths, file names and code names an agent needs next (the `flashfold` profile, the default).
- The `foldback` profile, which writes exactly what foldback v0.3.1 writes.
- `Store`: archives in SQLite with incremental saves and full-text search across sessions.
- Adapters for LangChain 1.x (`FoldMiddleware`) and the OpenAI Agents SDK (`Flashfold`).
- The `flashfold` command line tool: `compact`, `recall` and `store`.
- Claude Code transcript reading.
- A reproducible benchmark on public transcripts, and a verification suite against the TypeScript original.

[Unreleased]: https://github.com/harish-nair-ai/flashfold/compare/v0.6.1...HEAD
[0.6.1]: https://github.com/harish-nair-ai/flashfold/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/harish-nair-ai/flashfold/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/harish-nair-ai/flashfold/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/harish-nair-ai/flashfold/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/harish-nair-ai/flashfold/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/harish-nair-ai/flashfold/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/harish-nair-ai/flashfold/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/harish-nair-ai/flashfold/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/harish-nair-ai/flashfold/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/harish-nair-ai/flashfold/releases/tag/v0.1.0

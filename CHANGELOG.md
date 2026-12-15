# Changelog

All notable changes to flashfold are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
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

[Unreleased]: https://github.com/harish-nair-ai/flashfold/compare/c131f4e...HEAD
[0.1.0]: https://github.com/harish-nair-ai/flashfold/commits/c131f4e

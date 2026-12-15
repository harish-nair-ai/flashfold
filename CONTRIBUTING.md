# Contributing to flashfold

Thank you for helping. Bug reports, benchmark data, docs fixes and code are all welcome.

## Ways to help

- **Report a bug** with the [bug report form](https://github.com/harish-nair-ai/flashfold/issues/new?template=bug_report.yml). A short history that shows the problem helps most.
- **Suggest a feature** with the [feature request form](https://github.com/harish-nair-ai/flashfold/issues/new?template=feature_request.yml).
- **Share benchmark data.** Public agent transcripts from other kinds of work make the benchmark stronger. Open an issue with a link and its license.
- **Send a pull request.** For anything larger than a small fix, open an issue first so we can agree on the approach.

## Set up

```bash
git clone https://github.com/harish-nair-ai/flashfold
cd flashfold
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                          # add ,langchain,openai-agents to test the adapters
pytest -q                                        # the full suite, about a minute
pytest -q -m "not slow"                          # skips the golden parity test
```

flashfold has no runtime dependencies, and that is deliberate. Please don't add one; optional integrations go behind an extra in `pyproject.toml`.

## Project layout

| Path | What's there |
|---|---|
| `src/flashfold/` | the package: `fold.py`, `compact.py`, `recall.py`, `store.py`, `names.py` (the learned ranking), the adapters and the CLI |
| `tests/` | pytest suite, including a golden test against foldback's output |
| `bench/` | the benchmark: case extraction, scoring, held-out evaluation, weight fitting, the live model test |
| `verify/` | the field-by-field comparison with the TypeScript original |
| `examples/` | runnable examples |
| `docs/` | API reference and benchmark details |

## Rules for changes

1. **Keep the `foldback` profile identical to foldback v0.3.1.** If you touch shared code, run `pytest -q` (the golden test) and, for larger changes, the full check in [`verify/README.md`](verify/README.md).
2. **Claims of "better" need numbers.** If a change is meant to keep more of what the agent needs, tune on the dev split only and report the held-out results from `bench/heldout.py` in the pull request. See [docs/benchmarks.md](docs/benchmarks.md).
3. **Same input, same output.** No randomness, no clocks, no network.
4. **Add a test** for every bug fix and new option.
5. **Update `CHANGELOG.md`** under Unreleased.

## Pull requests

- Keep each pull request to one change.
- Describe what a user would see before and after.
- CI runs the tests on Python 3.10 to 3.13; please make sure they pass.

## Code of conduct

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

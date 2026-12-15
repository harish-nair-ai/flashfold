# Checking flashfold against foldback

`profile="foldback"` is meant to write exactly what foldback (TypeScript, v0.3.1)
writes. These scripts check that on a generated corpus, field by field.

```bash
sh verify/prepare_original.sh                    # clones foldback v0.3.1 into .foldback-ts/
python verify/gen_corpus.py --cases 80 --seed 21 --out corpus.json
node --experimental-strip-types --no-warnings verify/ts_runner.ts corpus.json ts.jsonl   # Node 22+
PYTHONPATH=src python verify/py_runner.py corpus.json py.jsonl
python verify/compare.py ts.jsonl py.jsonl       # exits 1 and lists every difference, if any
```

The corpus covers compact (many budgets, forced and not), compact again on its
own output with the archive, fold across growing histories, recall by ref and
by query, the brief, archive save and load, and Claude Code transcripts, with
emoji, lone surrogates, odd roles, broken tool calls and very long blocks.
Node cannot read one file larger than about 500 MB, so run big corpora in
batches of about 80 cases.

`tests/test_parity.py` runs the same comparison on a small seeded corpus
against outputs saved from the original, so it needs no Node.

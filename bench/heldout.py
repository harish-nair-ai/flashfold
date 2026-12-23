"""The held-out comparison in the README: flashfold, foldback and the last-N-tokens baseline
on the test split of the recorded and cut cases.

    sh bench/fetch_data.sh
    PYTHONPATH=src python bench/cases.py bench/data/transcripts --out bench/data/rec.jsonl --cuts bench/data/cuts.jsonl
    PYTHONPATH=src python bench/heldout.py bench/data/rec.jsonl bench/data/cuts.jsonl --out bench/heldout-results.json
"""
import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

from run import flashfold_method, load, score, summarise, tail_method  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("recorded")
    ap.add_argument("cuts")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="heldout-results.json")
    a = ap.parse_args()
    rec = load(a.recorded, a.split)
    cuts = load(a.cuts, a.split)
    res = {}
    for name, m in (("flashfold", flashfold_method()), ("foldback", flashfold_method(profile="foldback")), ("tail", tail_method)):
        ra, rb = score(rec, m), score(cuts, m)
        src = collections.defaultdict(lambda: [0, 0])
        for c, r in zip(cuts, rb):
            k = "erdos" if c["file"].startswith("claude-session-logs") else "agentic-lab"
            src[k][0] += len(c["needed"])
            src[k][1] += len(r["hit"])
        res[name] = {
            "recorded": summarise(rec, ra),
            "cuts": summarise(cuts, rb),
            "cutsBySource": {k: (v[1] / max(1, v[0]), v[0]) for k, v in src.items()},
        }
        print(name, json.dumps(res[name]), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

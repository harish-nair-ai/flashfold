"""Score compaction settings on benchmark cases (from bench/cases.py).

For each case the history is compacted to the case's budget, and the score is
the share of the things the session went on to use (file paths, file names,
code names, web addresses) that the compacted context still holds. Recorded
cases also carry the model's own summary, so they report the model's score and
how many of the summary's specific words the compacted context holds.

    python bench/run.py cases.jsonl [cuts.jsonl] --split test
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from flashfold import compact
from flashfold._js import stringify
from flashfold.anchors import anchor_keys
from flashfold.tokens import estimate_tokens

from cases import content_tokens, messages_text

#: A cut case gets the budget a recorded compaction of the same history would have had:
#: the median share of the history the model's summary and kept messages came to.
CUT_SHARE = 0.0258
CUT_MIN = 1000

_CASES: List[dict] = []
_METHOD: Optional[Callable[[list, int], str]] = None


def budget_of(c: dict) -> int:
    if "budget" in c:
        return c["budget"]
    return max(CUT_MIN, math.ceil(CUT_SHARE * estimate_tokens(stringify(c["history"]))))


def flashfold_method(**options: Any) -> Callable[[list, int], str]:
    def run(history: list, budget: int) -> str:
        return messages_text(compact(history, budget=budget, **options).messages)

    return run


def tail_method(history: list, budget: int) -> str:
    text = messages_text(history)
    return text[max(0, len(text) - budget * 4):]


def _one(i: int) -> dict:
    c = _CASES[i]
    t0 = time.perf_counter()
    text = _METHOD(c["history"], budget_of(c))  # type: ignore[misc]
    ms = (time.perf_counter() - t0) * 1000
    keys = set(anchor_keys(text))
    out = {"i": i, "ms": ms, "hit": [a for a in c["needed"] if a in keys]}
    if "sum" in c:
        tok = content_tokens(text)
        out["sumHit"] = [t for t in c["sum"] if t in tok]
    return out


def score(cases: List[dict], method: Callable[[list, int], str], workers: int = 4) -> List[dict]:
    """Run ``method`` on every case; returns one row per case, in order."""
    global _CASES, _METHOD
    _CASES, _METHOD = cases, method
    if workers <= 1:
        return [_one(i) for i in range(len(cases))]
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(_one, range(len(cases)), chunksize=4)


def summarise(cases: List[dict], rows: List[dict]) -> Dict[str, Any]:
    need = hit = 0
    kinds: Dict[str, List[int]] = {}
    for c, r in zip(cases, rows):
        h = set(r["hit"])
        for a in c["needed"]:
            k = kinds.setdefault(a[0], [0, 0])
            k[0] += 1
            need += 1
            if a in h:
                k[1] += 1
                hit += 1
    out: Dict[str, Any] = {
        "cases": len(cases),
        "needed": need,
        "kept": hit / max(1, need),
        "byKind": {k: round(v[1] / max(1, v[0]), 4) for k, v in sorted(kinds.items())},
        "msMedian": statistics.median(r["ms"] for r in rows) if rows else 0,
    }
    rec = [(c, r) for c, r in zip(cases, rows) if "sum" in c]
    if rec:
        chains = {c["chain"] for c, _ in rec}
        df: Dict[str, set] = {}
        for c, _ in rec:
            for t in c["sum"]:
                df.setdefault(t, set()).add(c["chain"])
        limit = max(1, int(len(chains) * 0.25))
        sn = sh = 0
        for c, r in rec:
            h = set(r["sumHit"])
            for t in c["sum"]:
                if len(df[t]) > limit:
                    continue
                sn += 1
                sh += t in h
        n2 = sum(len(c["needed"]) for c, _ in rec)
        out["specifics"] = sh / max(1, sn)
        out["llmKept"] = sum(len(c["llmKeys"]) for c, _ in rec) / max(1, n2)
    return out


def load(path: str, split: str = "all") -> List[dict]:
    with open(path, encoding="utf-8") as fh:
        cases = [json.loads(line) for line in fh]
    return [c for c in cases if split == "all" or c["split"] == split]


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--split", default="all", choices=("all", "dev", "test"))
    ap.add_argument("--options", default="{}", help="compact() options as JSON")
    ap.add_argument("--tail", action="store_true", help="score the last-N-tokens baseline instead")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--line-weights", help="line weights JSON (as bench/fit.py writes)")
    a = ap.parse_args(argv)
    options = json.loads(a.options)
    if a.line_weights:
        from flashfold.weights import line_weights

        with open(a.line_weights, encoding="utf-8") as fh:
            options["line_weights"] = line_weights(json.load(fh))
    method = tail_method if a.tail else flashfold_method(**options)
    for f in a.files:
        cases = load(f, a.split)
        print(f, json.dumps(summarise(cases, score(cases, method, a.workers))))


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    main()

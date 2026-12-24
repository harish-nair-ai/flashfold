"""Fit the line weights on what sessions actually used after a compaction.

foldback's weights were fitted to imitate the summary a model wrote (does the
model's summary reflect this line?), on five compactions of one author. Here a
line is labelled by what the session itself did next: does the line hold a file
path, file name, code name or web address that the assistant went on to use
after the cut, without being shown it again? A logistic regression per kind of
line learns the difference from the shipped weights, with a penalty that keeps
it close to them.

Only dev cases are read. The result is judged on test cases by bench/run.py.

    python bench/fit.py cases.jsonl cuts.jsonl --out weights.json [--l2 4]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

import importlib

fc = importlib.import_module("flashfold.compact")
from flashfold import compact
from flashfold.anchors import anchor_keys
from flashfold.lines import FEATURES, GROUPS
from flashfold.weights import LINE_WEIGHTS

from run import budget_of, load

_CASES: List[dict] = []


def _rows(i: int) -> List[Tuple[str, List[float], int, int]]:
    """(group, features, label, case) for every line compact could have shown in case i."""
    c = _CASES[i]
    seen: List[object] = []
    real = fc.prepare

    def spy(*a, **k):  # type: ignore[no-untyped-def]
        p = real(*a, **k)
        seen.append(p)
        return p

    fc.prepare = spy
    try:
        compact(c["history"], budget=budget_of(c))
    finally:
        fc.prepare = real
    if not seen:
        return []
    need = set(c["needed"])
    out = []
    for u in seen[0].lines.units:  # type: ignore[attr-defined]
        y = 1 if need.intersection(anchor_keys(u.text)) else 0
        out.append((u.group, list(u.x), y, i))
    return out


def collect(cases: List[dict], workers: int = 4) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    global _CASES
    _CASES = cases
    with mp.get_context("fork").Pool(workers) as pool:
        parts = pool.map(_rows, range(len(cases)), chunksize=4)
    by: Dict[str, List[Tuple[List[float], int, int]]] = {g: [] for g in GROUPS}
    for rows in parts:
        for g, x, y, i in rows:
            by[g].append((x, y, i))
    return {g: (np.array([r[0] for r in v]), np.array([r[1] for r in v]), np.array([r[2] for r in v])) for g, v in by.items() if v}


def fit_group(x: np.ndarray, y: np.ndarray, w0: np.ndarray, l2: float, case: np.ndarray) -> np.ndarray:
    """Logistic regression starting from w0, penalised towards it. Each case counts equally, however many lines it has."""
    counts = np.bincount(case)
    sw = 1.0 / counts[case]
    sw *= len(np.unique(case)) / sw.sum() * 1.0
    used = np.abs(x).sum(axis=0) > 0

    def loss(d: np.ndarray) -> Tuple[float, np.ndarray]:
        w = w0 + d * used
        z = x @ w
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        eps = 1e-9
        ll = -(sw * (y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))).sum()
        g = x.T @ (sw * (p - y)) * used
        return ll + 0.5 * l2 * (d @ d), g + l2 * d

    r = minimize(loss, np.zeros_like(w0), jac=True, method="L-BFGS-B")
    return w0 + r.x * used


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--l2", type=float, default=4.0)
    a = ap.parse_args(argv)
    cases: List[dict] = []
    for f in a.files:
        cases.extend(load(f, "dev"))
    data = collect(cases)
    out: Dict[str, Dict[str, float]] = {}
    for g in GROUPS:
        w0 = np.array(LINE_WEIGHTS[g])
        if g not in data:
            w = w0
        else:
            x, y, case = data[g]
            print(f"{g}: {len(y)} lines, {int(y.sum())} hold something used later", file=sys.stderr)
            w = fit_group(x, y, w0, a.l2, case)
        out[g] = {f: round(float(v), 3) for f, v in zip(FEATURES, w) if abs(v) > 1e-9}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    main()

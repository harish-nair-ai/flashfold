"""Fit the ranking of code names in the digest (flashfold/names.py) on dev cases.

A name is labelled by whether the session used it after the cut without being
shown it again. Names the kept messages show are left out, as in compact().

    python bench/fit_names.py cases.jsonl cuts.jsonl [--l2 1]
"""
from __future__ import annotations

import argparse
import importlib
import multiprocessing as mp
import sys
from typing import List, Optional, Sequence

import numpy as np
from scipy.optimize import minimize

from flashfold import compact
from flashfold.names import NAME_FEATURES, name_features

from cases import messages_text
from run import budget_of, load

fc = importlib.import_module("flashfold.compact")
_CASES: List[dict] = []


def _rows(i: int):
    c = _CASES[i]
    got: list = []
    real = fc.build_ledger

    def spy(turns, *a, **k):  # type: ignore[no-untyped-def]
        got.append(turns)
        return real(turns, *a, **k)

    fc.build_ledger = spy
    try:
        r = compact(c["history"], budget=budget_of(c), profile="foldback")
    finally:
        fc.build_ledger = real
    if not got:
        return [], []
    head = next((k for k, m in enumerate(r.messages) if isinstance(m, dict) and isinstance(m.get("content"), str) and m["content"].startswith("<foldback")), 0)
    shown = messages_text(r.messages[head + 1:])
    keys, _, x = name_features(got[0], shown)
    need = set(c["needed"])
    return x, [1 if k in need else 0 for k in keys]


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--l2", type=float, default=1.0)
    a = ap.parse_args(argv)
    global _CASES
    for f in a.files:
        _CASES.extend(load(f, "dev"))
    with mp.get_context("fork").Pool(4) as pool:
        parts = pool.map(_rows, range(len(_CASES)), chunksize=4)
    xs, ys, sw = [], [], []
    for x, y in parts:
        if not x:
            continue
        xs.extend(x)
        ys.extend(y)
        sw.extend([1.0 / len(x)] * len(x))
    X, Y, W = np.array(xs), np.array(ys), np.array(sw)
    W *= len(parts) / W.sum()
    print(f"{len(Y)} names, {int(Y.sum())} used later", file=sys.stderr)

    def loss(w):
        z = np.clip(X @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        ll = -(W * (Y * np.log(p + 1e-9) + (1 - Y) * np.log(1 - p + 1e-9))).sum()
        reg = a.l2 * 0.5 * (w[1:] @ w[1:])
        g = X.T @ (W * (p - Y))
        g[1:] += a.l2 * w[1:]
        return ll + reg, g

    r = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    print(dict(zip(NAME_FEATURES, np.round(r.x, 2).tolist())))
    print(tuple(np.round(r.x, 2).tolist()))


if __name__ == "__main__":
    main()

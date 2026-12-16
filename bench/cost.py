"""Input tokens sent over a long agent session, with and without folding.

A plain arithmetic model, no API calls: every step adds `--step` tokens to the
history and sends the whole request again. With folding, the request is cut
to `budget` (40% of `window`) each time it passes `trigger` (70% of `window`),
which is what `fold(history, window=...)` does by default.

    python bench/cost.py --steps 400 --step 2000 --window 200000
"""
from __future__ import annotations

import argparse


def simulate(steps: int, step: int, window: int) -> tuple[int, int, int]:
    trigger, budget = int(window * 0.7), int(window * 0.4)
    history = sent = 0
    no_fold = folded = folds = 0
    for _ in range(steps):
        history += step
        sent += step
        if sent > trigger:
            sent = budget
            folds += 1
        no_fold += history
        folded += sent
    return no_fold, folded, folds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--step", type=int, default=2000, help="tokens added per step")
    ap.add_argument("--window", type=int, default=200_000, help="window passed to fold")
    a = ap.parse_args()
    no_fold, folded, folds = simulate(a.steps, a.step, a.window)
    print(f"final history      {a.steps * a.step:>13,} tokens")
    print(f"input, no folding  {no_fold:>13,} tokens")
    print(f"input, flashfold   {folded:>13,} tokens ({folds} folds, window={a.window:,})")
    print(f"ratio              {no_fold / folded:>13.1f}x fewer")


if __name__ == "__main__":
    main()

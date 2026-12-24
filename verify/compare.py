"""Compare the two runners' outputs, field by field, and report every difference.

    python verify/compare.py ts.jsonl py.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from typing import Any, List


def walk(a: Any, b: Any, path: str, out: List[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        if "__error" in a or "__error" in b:
            if not ("__error" in a and "__error" in b):
                out.append(f"{path}: error only on one side: ts={a.get('__error')!r} py={b.get('__error')!r}")
            return
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: missing on {'ts' if k not in a else 'py'} side")
            else:
                walk(a[k], b[k], f"{path}.{k}", out)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length ts={len(a)} py={len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out)
        return
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            if a == b:
                return
            out.append(f"{path}: number ts={a!r} py={b!r} (rel diff {abs(a - b) / max(abs(a), abs(b), 1e-300):.1e})")
            return
    if a != b:
        sa, sb = repr(a), repr(b)
        out.append(f"{path}: ts={sa[:160]} py={sb[:160]}")


def main() -> None:
    ts = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
    py = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8") if l.strip()]
    if len(ts) != len(py):
        print(f"record count differs: ts={len(ts)} py={len(py)}")
    diffs: List[str] = []
    bad_cases = 0
    kinds: Counter = Counter()
    fields = 0
    for a, b in zip(ts, py):
        d: List[str] = []
        walk(a, b, f"case{a.get('id', a.get('cc'))}", d)
        fields += 1
        if d:
            bad_cases += 1
            diffs.extend(d)
            for x in d:
                kinds[x.split(":")[0].split(".", 1)[-1].split("[")[0]] += 1
    errs = sum(1 for l in open(sys.argv[1], encoding="utf-8") if '"__error"' in l)
    print(f"records: {len(ts)}  identical: {len(ts) - bad_cases}  with differences: {bad_cases}  ts records with an error somewhere: {errs}")
    for k, v in kinds.most_common():
        print(f"  {v:6d}  {k}")
    for x in diffs[: int(sys.argv[3]) if len(sys.argv) > 3 else 40]:
        print(x)
    sys.exit(1 if bad_cases else 0)


if __name__ == "__main__":
    main()

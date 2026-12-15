"""Runs the Python port on a corpus and writes every stage's output as JSON lines,
in exactly the shape verify/ts_runner.ts writes for the original.

    python verify/py_runner.py corpus.json out.jsonl
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from typing import Any, Callable, Dict, Optional

from flashfold import compact, fold, load_archive, parse_claude_code, rebrief, recall, recall_tool, save_archive
from flashfold._js import stringify
from flashfold.brief import strip_brief
from flashfold.ledger import build_ledger
from flashfold.normalize import default_human_text, detect_format, normalize
from flashfold.render import MARK, prepare
from flashfold.select import fill
from flashfold.turns import build_turns
from flashfold.work import build_work

FULL = os.environ.get("FULL") == "1"


def H(x: Any) -> Any:
    if FULL:
        return json.loads(stringify(x) or "null")
    return hashlib.sha1((stringify(x) or "undefined").encode("utf-8", "surrogatepass")).hexdigest()


COUNTERS: Dict[str, Optional[Callable[[str], int]]] = {"default": None, "c33": lambda t: math.ceil(len(t) / 3.3)}


def human(t: str) -> str:
    return "" if t.startswith(MARK) else default_human_text(strip_brief(t))


def safe(f: Callable[[], Any]) -> Any:
    try:
        return f()
    except Exception as e:  # noqa: BLE001 - recorded, compared by presence
        return {"__error": f"{type(e).__name__}: {e}"}


def note(n: Any) -> Any:
    return [n.msg, n.block, n.text]


def call_j(c: Any) -> Any:
    return [c.turn, c.msg, c.block, c.name, c.text, c.r_msg, c.r_block, c.r_text, c.error]


def wc(w: Any) -> Any:
    return [w.call.msg, w.call.block, w.cmd, w.changed, [[e.path, e.op, e.code] for e in w.effects], w.ran]


def stats(s: Any) -> Dict[str, Any]:
    return {
        "compacted": s.compacted,
        "messages": s.messages,
        "tailMessages": s.tail_messages,
        "turns": s.turns,
        "inputChars": s.input_chars,
        "inputTokens": s.input_tokens,
        "outputTokens": s.output_tokens,
        "digestTokens": s.digest_tokens,
    }


def stages(msgs: Any) -> Any:
    fmt = detect_format(msgs)
    nm = normalize(msgs, fmt)
    head = 0
    while head < len(nm) and nm[head].role == "system":
        head += 1
    turns = build_turns(nm, head, len(nm), human)
    ledger = build_ledger(turns, re.compile("todo|plan|checklist", re.I))
    p = prepare(turns, ledger, None, True)
    fills = []
    for room in (200, 1500, 6000):
        chosen, used = fill(p.lines, p.value, room)
        fills.append([list(chosen), used])
    work = build_work(turns)
    return {
        "norm": H([[m.role, m.index, [[b.kind, b.text, b.name, b.id, b.error] for b in m.blocks]] for m in nm]),
        "turns": H([[t.n, t.start, t.end, [note(x) for x in t.asks], [note(x) for x in t.answer], t.unfinished, [note(x) for x in t.notes], [call_j(c) for c in t.calls], t.media] for t in turns]),
        "ledger": H({
            "files": [[f.path, f.read, f.edit, f.write, f.search, f.run, f.last, f.last_change, f.said, f.order, [[k, v] for k, v in f.symbols.items()]] for f in ledger.files],
            "commands": [[x.head, x.count, x.failed, x.last, x.example] for x in ledger.commands],
            "dirs": [[x.dir, x.count, x.last] for x in ledger.dirs],
            "web": [[x.url, x.count, x.last] for x in ledger.web],
            "errors": [[x.turn, x.msg, x.block, x.tool, x.target, x.line, x.count, x.resolved] for x in ledger.errors],
            "state": [[x.tool, x.turn, x.msg, x.block, x.text, x.later] for x in ledger.state],
            "terms": list(ledger.terms),
            "lastTurn": ledger.last_turn,
        }),
        "base": [p.base.root, p.base.cwd],
        "ranked": [f.path for f in p.ranked],
        "units": H([[u.ti, u.turn, u.group, u.msg, u.block, u.line, u.text, u.cost, list(u.x), list(u.words), u.head, u.later] for u in p.lines.units]),
        "heads": list(p.lines.heads),
        "wordWeight": list(p.lines.word_weight),
        "value": list(p.value),
        "fills": H(fills),
        "work": H(None if work is None else [work.turn, [wc(w) for w in work.changes], work.undone, [wc(w) for w in work.checks]]),
    }


def run_case(c: Dict[str, Any]) -> Dict[str, Any]:
    r: Dict[str, Any] = {"id": c["id"]}
    msgs = c["messages"]
    count = COUNTERS[c["counter"]]
    r["fmt"] = safe(lambda: detect_format(msgs))
    r["stages"] = safe(lambda: stages(msgs))

    def opts(b: float) -> Dict[str, Any]:
        o: Dict[str, Any] = {"budget": b, "count_tokens": count, "weights": c["weights"], "profile": "foldback"}
        if c["tail_share"] is not None:
            o["tail_share"] = c["tail_share"]
        if c["recall_false"]:
            o["recall_tool_name"] = False
        return o

    box: Dict[str, Any] = {}

    def one(b: float) -> Any:
        res = compact(msgs, **opts(b))
        if "archive" not in box:
            box["archive"] = res.archive
            box["first"] = res
        return {"messages": H(res.messages), "digest": res.digest, "stats": stats(res.stats)}

    r["compact"] = [safe(lambda b=b: one(b)) for b in c["budgets"]]

    def forced() -> Any:
        res = compact(msgs, force=True, **opts(c["budgets"][-1]))
        return {"messages": H(res.messages), "digest": res.digest, "stats": stats(res.stats)}

    r["forced"] = safe(forced)

    def incremental() -> Any:
        k = len(msgs) // 2
        r1 = compact(msgs[:k], force=True, **opts(c["budgets"][0]))
        r2 = compact(r1.messages + msgs[k:], archive=r1.archive, **opts(c["budgets"][0]))
        r3 = compact(r1.messages + msgs[k:], **opts(c["budgets"][0]))
        return [r2.digest, H(r2.messages), stats(r2.stats), r3.digest, stats(r3.stats)]

    r["incremental"] = safe(incremental)
    if "archive" in box:
        a = box["archive"]
        r["recall"] = [safe(lambda ref=ref: recall(a, {"ref": ref, "offset": c["offset"], "maxChars": 900}, profile="foldback")) for ref in c["refs"]]
        r["query"] = [safe(lambda q=q: recall(a, {"query": q, "maxChars": 1500}, profile="foldback")) for q in c["queries"]]
        r["brief"] = safe(
            lambda: [
                rebrief(a, c["brief_msg"], max_tokens=300, tag="foldback"),
                rebrief(a, c["brief_msg"], max_tokens=120, visible=box["first"].messages, recall_tool_name=False if c["recall_false"] else "recall", tag="foldback"),
            ]
        )

        def saved() -> Any:
            s = save_archive(a)
            back = load_archive(s)
            return [H(s), len(back.messages), back.format]

        r["saved"] = safe(saved)

    def folds() -> Any:
        n = len(msgs)
        lens = list(dict.fromkeys(x for x in [1, n // 4, n // 2, (3 * n) // 4, n - 1, n] if x > 0))
        out = []
        for L in lens:
            def f1(L: int = L) -> Any:
                f = fold(
                    msgs[:L],
                    window=c["fold_window"],
                    brief_tokens=c["fold_brief"],
                    brief_placement=c["fold_placement"],
                    recall_tool_name=False if c["recall_false"] else "recall",
                    profile="foldback",
                )
                return [H(f.messages), f.sources, f.compacted, f.tokens]

            out.append(safe(f1))
        return out

    r["fold"] = safe(folds)
    r["tools"] = H([recall_tool(f, "recall") for f in ("anthropic", "openai", "responses", "ai-sdk")])
    return r


def main() -> None:
    sys.setrecursionlimit(10000)
    corpus = json.load(open(sys.argv[1], encoding="utf-8"))
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        for c in corpus["cases"]:
            out.write(stringify(run_case(c)) + "\n")
        for c in corpus["claude_code"]:
            out.write(stringify({"cc": c["id"], "out": safe(lambda c=c: H(parse_claude_code(c["jsonl"])))}) + "\n")


if __name__ == "__main__":
    main()

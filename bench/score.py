"""Score compaction methods on cases exported from real Claude Code compactions.

Each case is the history as it stood when Claude Code compacted it, the size the
LLM's result had, and the things the session went on to use afterwards. A method
scores by how many of those things its compacted context still holds.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
import time
from typing import Callable, Dict, List

from flashfold.anchors import anchor_keys
from flashfold.normalize import text_of

TOKEN = re.compile(r"[A-Za-z0-9_]{3,40}")


def content_tokens(text: str) -> set:
    return {m.group(0).lower() for m in TOKEN.finditer(text)}


def messages_text(messages) -> str:
    parts: List[str] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for b in c:
                if not isinstance(b, dict):
                    continue
                if isinstance(b.get("text"), str):
                    parts.append(b["text"])
                elif b.get("type") == "tool_use":
                    parts.append(json.dumps(b.get("input", ""), ensure_ascii=False, separators=(",", ":")))
                elif b.get("type") == "tool_result":
                    parts.append(text_of(b.get("content")))
    return "\n".join(parts)


def load(path: str) -> List[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def run(cases: List[dict], methods: Dict[str, Callable[[list, int], str]], split: str = "all") -> dict:
    chains = {c["chain"] for c in cases}
    df: Dict[str, set] = {}
    for c in cases:
        for t in c["sum"]:
            df.setdefault(t, set()).add(c["chain"])
    df_limit = max(1, int(len(chains) * 0.25))
    out = {}
    sel = [c for c in cases if split == "all" or c["split"] == split]
    for name, fn in methods.items():
        need = hit = 0
        cats: Dict[str, List[int]] = {}
        spec_n = spec_h = 0
        ms: List[float] = []
        for c in sel:
            t0 = time.perf_counter()
            text = fn(c["history"], c["budget"])
            ms.append((time.perf_counter() - t0) * 1000)
            keys = anchor_keys(text)
            for a in c["needed"]:
                row = cats.setdefault(a[0], [0, 0])
                row[0] += 1
                need += 1
                if a in keys:
                    row[1] += 1
                    hit += 1
            tok = content_tokens(text)
            for t in c["sum"]:
                if len(df.get(t, ())) > df_limit:
                    continue
                spec_n += 1
                if t in tok:
                    spec_h += 1
        out[name] = {
            "cases": len(sel),
            "needed": need,
            "kept": hit / max(1, need),
            "by_kind": {k: v[1] / max(1, v[0]) for k, v in cats.items()},
            "specifics": spec_h / max(1, spec_n),
            "ms_median": statistics.median(ms),
            "ms_p90": sorted(ms)[int(0.9 * (len(ms) - 1))],
        }
    # the LLM, from the exported marks
    need = sum(len(c["needed"]) for c in sel)
    out["llm"] = {"needed": need, "kept": sum(len(c["llmKeys"]) for c in sel) / max(1, need)}
    out["tail"] = {"needed": need, "kept": sum(len(c["winKeys"]) for c in sel) / max(1, need)}
    return out

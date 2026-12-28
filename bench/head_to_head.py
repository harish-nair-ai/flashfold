"""The Claude Code plugin against Claude Code's own /compact, on compactions from your own sessions.

For every compaction Claude Code wrote itself (at most 3 per session), a model writes questions about the conversation
before it: half about its last 60,000 characters, half about the end of its first 60%. A question is kept only when its
quote is in that text word for word. The same model then answers them all from each version, and a second model, which
is not told the version, marks the answers.

  claude         what Claude Code had afterwards: its summary, the messages it kept and the files it attached again
  plugin         what the plugin gives at the same moment, with up to 8 `recall` lookups
  same_size      the plugin held to the size of `claude`, with the same lookups
  claude_recall  `claude` with the same lookups

THIS SENDS TEXT FROM YOUR SESSIONS TO CLAUDE, through the `claude` command you are logged in to, and uses your quota:
about 245 requests for the first two arms over 35 compactions, and more for the others. Replies are cached in --out.

    python bench/head_to_head.py --out h2h [--limit 35] [--arms claude,plugin,same_size,claude_recall] [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

import live  # noqa: E402
from cases import messages_text  # noqa: E402
from flashfold.claude_code import parse_claude_code  # noqa: E402
from flashfold.claude_plugin import compact_session  # noqa: E402
from flashfold.types import Archive  # noqa: E402

#: Attachments Claude Code adds after a compaction that carry work from before it.
CARRIED = ("file", "compact_file_reference", "plan_file_reference", "task_status", "todo_reminder", "edited_text_file")


class Client:
    def __init__(self, out: Path) -> None:
        self.cache, self.empty = out / "cache", out / "empty"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.empty.mkdir(exist_ok=True)

    def chat(self, model: str, system: str, user: str) -> str:
        path = self.cache / hashlib.sha256(json.dumps([model, system, user]).encode("utf-8", "surrogatepass")).hexdigest()
        if path.exists():
            return path.read_text(encoding="utf-8")
        argv = ["claude", "-p", "--model", model, "--system-prompt", system, "--tools", "", "--setting-sources", "project",
                "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"]
        d: Any = None
        for _ in range(4):
            r = subprocess.run(argv, input=user.encode("utf-8", "replace"), capture_output=True, cwd=self.empty, timeout=300)
            try:
                d = json.loads(r.stdout)
            except ValueError:
                continue
            d = d if isinstance(d, dict) else d[-1]
            if not d.get("is_error") and d.get("result"):
                path.write_text(d["result"], encoding="utf-8")
                return d["result"]
        raise RuntimeError(f"claude gave no reply: {str(d and d.get('result'))[:200]}")


def hook_message(row: Dict[str, Any]) -> Dict[str, Any]:
    """A transcript row as the plugin's hook gets it."""
    c = row["message"].get("content")
    blocks = [{"type": "text", "text": c}] if isinstance(c, str) else c or []

    def text(b: Dict[str, Any]) -> str:
        x = b.get("content")
        return x if isinstance(x, str) else "\n".join(y.get("text", "") for y in x or [] if isinstance(y, dict))

    out = {
        "role": row["type"],
        "text": "\n".join(b["text"] for b in blocks if b.get("type") == "text"),
        "toolUses": [{"tool_use_id": b["id"], "tool": b["name"], "input": b["input"]} for b in blocks if b.get("type") == "tool_use"],
        "handle": row["uuid"],
    }
    results = [{"tool_use_id": b["tool_use_id"], "text": text(b), "isError": bool(b.get("is_error"))} for b in blocks if b.get("type") == "tool_result"]
    return {**out, "toolResults": results} if results else out


def shown(messages: List[Dict[str, Any]]) -> str:
    parts = []
    for m in messages:
        parts.append(f"[{m['role']}] {m['text']}")
        parts += ["[tool call] " + json.dumps({"tool": u["tool"], "input": u["input"]}, ensure_ascii=False) for u in m["toolUses"]]
        parts += ["[tool result] " + r["text"] for r in m.get("toolResults", ())]
    return "\n".join(parts)


def said(r: Dict[str, Any]) -> bool:
    return r.get("type") in ("user", "assistant") and not r.get("isSidechain") and bool(r.get("message"))


def cases(root: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for f in sorted(root.glob("*/*.jsonl")):
        lines = f.read_text(encoding="utf-8", errors="replace").split("\n")
        rows: List[Dict[str, Any]] = []
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:
                r = None
            rows.append(r if isinstance(r, dict) else {})
        cuts = [i for i, r in enumerate(rows) if r.get("type") == "system" and r.get("subtype") == "compact_boundary"]
        mine = []
        for n, i in enumerate(cuts):
            by_id = {r["uuid"]: r for r in rows[:i] if r.get("uuid")}

            def after(b: int) -> List[Dict[str, Any]]:
                kept = ((rows[b].get("compactMetadata") or {}).get("preservedMessages") or {}).get("uuids") or []
                summary = [r for r in rows[b + 1 : b + 8] if r.get("isCompactSummary")]
                return summary + [by_id[u] for u in kept if u in by_id and said(by_id[u])] if summary else []

            stands = after(i)
            if not stands:
                continue
            start = after(cuts[n - 1]) if n else []
            messages = [hook_message(r) for r in start + [r for r in rows[cuts[n - 1] + 1 if n else 0 : i] if said(r) and not r.get("isCompactSummary")]]
            if len(messages) < 30:
                continue
            files = []
            for r in rows[i + 1 : i + 60]:
                if r.get("type") == "assistant":
                    break
                if r.get("type") == "attachment" and r["attachment"].get("type") in CARRIED:
                    files.append(json.dumps(r["attachment"], ensure_ascii=False))
            mine.append({"id": f"{f.stem[:8]}#{n}", "jsonl": "\n".join(lines[:i]), "messages": messages,
                         "claude": "\n\n".join([shown([hook_message(r) for r in stands]), *files])})
        random.Random(7).shuffle(mine)
        out += mine[:3]
    random.Random(11).shuffle(out)
    return out


def run(client: Client, case: Dict[str, Any], arms: List[str], model: str, judge: str) -> Optional[Dict[str, Any]]:
    history = parse_claude_code(case["jsonl"])
    full = messages_text(history)
    qs = []
    for part, source in (("recent", full[-60000:]), ("old", full[: int(len(full) * 0.6)][-60000:])):
        qs += [{**q, "part": part} for q in live.questions(client, model, source, 8) or []]
    if not qs:
        return None
    random.Random(case["id"]).shuffle(qs)
    archive = Archive(format="anthropic", messages=history)

    def plugin(budget: int) -> str:
        o = compact_session(case["messages"], case["jsonl"], session="s/" + case["id"], budget=budget)
        return o["digest"] + "\n\n" + shown(case["messages"][o["keep"] :])

    size = len(case["claude"]) // 4
    context = {"claude": lambda: case["claude"], "claude_recall": lambda: case["claude"], "plugin": lambda: plugin(40000), "same_size": lambda: plugin(size)}
    row: Dict[str, Any] = {"id": case["id"], "tokens": {}, "questions": qs}
    for arm in arms:
        text = context[arm]()
        row["tokens"][arm] = len(text) // 4
        answers = live.answer(client, model, text, qs) if arm == "claude" else live.answer_with_recall(client, model, text, archive, qs, 8)
        marks = live.judge(client, judge, qs, answers, case["id"]) if answers else None
        if answers is None or marks is None:
            print(f"{case['id']}: a reply could not be read, left out", flush=True)
            return None
        for q, a, ok in zip(qs, answers, marks):
            q[arm] = {"answer": a, "right": ok}
    print(case["id"], {a: f"{sum(q[a]['right'] for q in qs)}/{len(qs)}" for a in arms}, row["tokens"], flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--projects", default=os.path.expanduser("~/.claude/projects"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=35)
    ap.add_argument("--arms", default="claude,plugin")
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--judge", default="sonnet")
    ap.add_argument("--dry-run", action="store_true", help="list the compactions found and send nothing")
    a = ap.parse_args()
    found = cases(Path(a.projects))[: a.limit]
    print(f"{len(found)} compactions from {len({c['id'][:8] for c in found})} sessions", flush=True)
    if a.dry_run:
        return
    arms = a.arms.split(",")
    client = Client(Path(a.out).resolve())
    with ThreadPoolExecutor(4) as pool:
        rows = [r for r in pool.map(lambda c: run(client, c, arms, a.model, a.judge), found) if r]
    (Path(a.out) / "result.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for part in ("recent", "old", "all"):
        qs = [q for r in rows for q in r["questions"] if part in ("all", q["part"])]
        if qs:
            print(part, len(qs), {arm: f"{100 * sum(q[arm]['right'] for q in qs) / len(qs):.1f}%" for arm in arms})


if __name__ == "__main__":
    main()

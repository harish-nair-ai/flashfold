"""What Claude Code's own compaction cost you, read from your transcripts.

    flashfold report                     # every session under ~/.claude/projects
    flashfold report path/to/dir-or.jsonl [--json]
    flashfold report --share             # totals only, to post somewhere

For each time a session was compacted it counts how long the summary took and
how big the conversation was, then looks at what the agent went on to use: the
file paths, file names and code names it had seen before the compaction (and
did not read again in between). It reports how many of those Claude's summary
still held, and how many flashfold's digest of the same history, at the same
size, would have held. Nothing leaves your machine.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .anchors import anchor_keys
from .claude_code import from_claude_code
from .compact import compact
from .mcp import _default_root
from .normalize import text_of


@dataclass
class Compaction:
    file: str
    trigger: str
    seconds: Optional[float]
    tokens_before: Optional[int]
    needed: List[str] = field(default_factory=list)
    kept_by_summary: List[str] = field(default_factory=list)
    kept_by_flashfold: List[str] = field(default_factory=list)
    flashfold_ms: float = 0.0


@dataclass
class Report:
    root: str
    files: int = 0
    sessions_compacted: int = 0
    compactions: List[Compaction] = field(default_factory=list)
    by_plugins: int = 0

    @property
    def seconds(self) -> float:
        return sum(c.seconds for c in self.compactions if c.seconds)

    @property
    def needed(self) -> int:
        return sum(len(c.needed) for c in self.compactions)

    def share(self, kind: str) -> Optional[float]:
        n = self.needed
        if not n:
            return None
        got = sum(len(c.kept_by_summary if kind == "summary" else c.kept_by_flashfold) for c in self.compactions)
        return got / n

    def dropped(self, top: int = 8) -> List[Tuple[str, int]]:
        """Names the summary lost that the agent then needed: files first, then most often first."""
        count: Counter = Counter()
        files: Set[str] = set()
        for c in self.compactions:
            kept = set(c.kept_by_summary)
            lost = [k for k in c.needed if k not in kept]
            # A path already names its file; show the file on its own only when no path does.
            paths = {_show(k).rsplit("/", 1)[-1] for k in lost if k.startswith("p:")}
            for k in lost:
                if k.startswith("f:") and _show(k) in paths:
                    continue
                count[_show(k)] += 1
                if k.startswith(("p:", "f:")):
                    files.add(_show(k))
        return sorted(count.items(), key=lambda x: (x[0] not in files, -x[1]))[:top]


#: What /dev holds on every system. It says nothing about the work.
_DEVICE = re.compile(r"[pf]:(dev/)?(null|zero|full|u?random|tty\w*|std(in|out|err)|fd/\d+)")


def _show(key: str) -> str:
    return key.split(":", 1)[1] if ":" in key else key


def _ts(r: Dict[str, Any]) -> Optional[float]:
    t = r.get("timestamp")
    if not isinstance(t, str):
        return None
    try:
        return datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _values(v: Any, out: List[str]) -> List[str]:
    if isinstance(v, str):
        out.append(v)
    elif isinstance(v, list):
        for x in v:
            _values(x, out)
    elif isinstance(v, dict):
        for x in v.values():
            _values(x, out)
    return out


def _events(r: Dict[str, Any]) -> List[Tuple[str, str]]:
    """("in", text) for what reached the agent, ("out", text) for what it wrote or asked a tool for."""
    if r.get("type") == "attachment":
        return [("in", json.dumps(r.get("attachment"), ensure_ascii=False))]
    m = r.get("message")
    if not isinstance(m, dict):
        return []
    c = m.get("content")
    side = "out" if r.get("type") == "assistant" else "in"
    if isinstance(c, str):
        return [(side, c)]
    ev: List[Tuple[str, str]] = []
    for b in c if isinstance(c, list) else []:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text" and isinstance(b.get("text"), str):
            ev.append((side, b["text"]))
        elif b.get("type") == "tool_use":
            ev.append(("out", "\n".join(_values(b.get("input"), []))))
        elif b.get("type") == "tool_result":
            ev.append(("in", text_of(b.get("content"))))
    return ev


def _text(messages: Iterable[Any]) -> str:
    parts: List[str] = []
    for m in messages:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, str):
            parts.append(c)
        for b in c if isinstance(c, list) else []:
            if not isinstance(b, dict):
                continue
            if isinstance(b.get("text"), str):
                parts.append(b["text"])
            elif b.get("type") == "tool_use":
                parts.append(json.dumps(b.get("input"), ensure_ascii=False))
            elif b.get("type") == "tool_result":
                parts.append(text_of(b.get("content")))
    return "\n".join(parts)


def _records(path: Path) -> List[Dict[str, Any]]:
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("{"):
                continue
            try:
                r = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(r, dict) and r.get("isSidechain") is not True:
                out.append(r)
    return out


def _by_plugin(records: List[Dict[str, Any]], at: int) -> bool:
    """True when a plugin's hook wrote what follows the boundary at ``at``, and Claude Code no summary of its own."""
    first = None
    for r in records[at + 1 :]:
        if r.get("type") == "assistant" or r.get("subtype") == "compact_boundary":
            break
        if r.get("isCompactSummary") is True:
            return False
        if first is None and r.get("type") == "user":
            first = r
    return first is not None and first.get("rowSource") == "hook"


def file_compactions(path: Path) -> List[Compaction]:
    """Every compaction Claude Code wrote in one transcript, with what the agent needed after it."""
    return _read(path)[0]


def _read(path: Path) -> Tuple[List[Compaction], int]:
    """``file_compactions``, and how many compactions plugins answered."""
    records = _records(path)
    by_plugins = 0
    skip_digest = False
    found: List[Compaction] = []
    first_seen: Dict[str, int] = {}
    history: List[Dict[str, Any]] = []
    by_uuid: Dict[str, Dict[str, Any]] = {}
    seq = 0
    last_ts: Optional[float] = None
    # Open compactions: (Compaction, seq at the cut, names read again since, summary text, history at the cut)
    open_: List[Tuple[Compaction, int, Set[str], List[str], List[Dict[str, Any]]]] = []
    done: List[Tuple[Compaction, int, Set[str], List[str], List[Dict[str, Any]]]] = []
    for i, r in enumerate(records):
        if r.get("type") == "system" and r.get("subtype") == "compact_boundary":
            if _by_plugin(records, i):
                by_plugins += 1
                skip_digest = True
                # What goes missing from here on is the plugin's to answer for.
                done.extend(open_)
                open_ = []
                continue
            cm = r.get("compactMetadata") if isinstance(r.get("compactMetadata"), dict) else {}
            dur = cm.get("durationMs")
            secs: Optional[float] = dur / 1000 if isinstance(dur, (int, float)) and not isinstance(dur, bool) and dur > 0 else None
            now = _ts(r)
            if secs is None and now is not None and last_ts is not None and 0 < now - last_ts < 1800:
                secs = now - last_ts
            pre = cm.get("preTokens")
            c = Compaction(str(path), str(cm.get("trigger") or "auto"), secs, pre if isinstance(pre, int) else None)
            kept_uuids = (cm.get("preservedMessages") or {}).get("uuids") if isinstance(cm.get("preservedMessages"), dict) else None
            preserved = [by_uuid[u]["message"] for u in kept_uuids or [] if u in by_uuid and isinstance(by_uuid[u].get("message"), dict)]
            # What the agent needs after this compaction is this one's to answer, not an earlier one's.
            done.extend(open_)
            open_ = [(c, seq, set(), [_text(preserved)], list(history))]
            found.append(c)
            continue
        if r.get("type") == "user" and r.get("isCompactSummary") is True:
            if open_ and isinstance(r.get("message"), dict):
                open_[-1][3].append(text_of(r["message"].get("content")))
            continue
        if r.get("type") not in ("user", "assistant", "attachment"):
            continue
        if "copyOf" in r:  # a message kept by a compaction, written once more
            continue
        if skip_digest and r.get("type") == "user":
            skip_digest = False
            continue
        seq += 1
        t = _ts(r)
        if t is not None:
            last_ts = t
        for kind, text in _events(r):
            keys = [k for k in anchor_keys(text) if not _DEVICE.fullmatch(k)]
            for c, at, reread, _, _ in open_:
                if kind == "in":
                    reread.update(keys)
                else:
                    for k in keys:
                        s = first_seen.get(k)
                        if s is not None and s <= at and k not in reread and k not in c.needed:
                            c.needed.append(k)
            for k in keys:
                first_seen.setdefault(k, seq)
        if isinstance(r.get("uuid"), str):
            by_uuid[r["uuid"]] = r
        if r.get("type") in ("user", "assistant"):
            history.append(r)
    for c, _, _, summary_parts, cut_records in done + open_:
        summary = "\n".join(summary_parts)
        in_summary = set(anchor_keys(summary))
        c.kept_by_summary = [k for k in c.needed if k in in_summary]
        if not c.needed or not summary.strip():
            continue
        messages = from_claude_code(cut_records)
        if not messages:
            continue
        budget = max(1000, math.ceil(len(summary) / 4))
        started = time.perf_counter()
        folded = compact(messages, budget=budget, force=True)
        c.flashfold_ms = (time.perf_counter() - started) * 1000
        in_digest = set(anchor_keys(_text(folded.messages)))
        c.kept_by_flashfold = [k for k in c.needed if k in in_digest]
    return found, by_plugins


def transcripts(root: Path) -> List[Path]:
    if root.is_file():
        return [root]
    return sorted(root.rglob("*.jsonl"))


def build_report(root: Optional[Path] = None) -> Report:
    root = Path(root) if root is not None else _default_root()
    if not root.exists():
        raise FileNotFoundError(f"there is nothing at {root}")
    rep = Report(str(root))
    for p in transcripts(root):
        try:
            data = p.read_bytes()
            rep.files += 1
            if b'"compact_boundary"' not in data:
                continue
            cs, by_plugins = _read(p)
        except OSError:
            continue
        rep.by_plugins += by_plugins
        if cs:
            rep.sessions_compacted += 1
            rep.compactions.extend(cs)
    return rep


def _minutes(s: float) -> str:
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.1f} min"
    return f"{s / 3600:.1f} h"


def render(rep: Report) -> str:
    cs = rep.compactions
    others = f"{rep.by_plugins} compaction(s) by plugins such as flashfold are left out." if rep.by_plugins else ""
    if not cs:
        return " ".join(filter(None, [f"No compactions found in {rep.files} transcript(s) under {rep.root}.", others]))
    timed = [c.seconds for c in cs if c.seconds]
    pre = [c.tokens_before for c in cs if c.tokens_before]
    lines = [f"flashfold report: {len(cs)} compaction(s) in {rep.sessions_compacted} of {rep.files} transcript file(s) under {rep.root}", *([others] if others else []), ""]
    if timed:
        lines.append(f"  Waiting on compaction      {_minutes(sum(timed))} in total, {statistics.median(timed):.0f} s median each")
    if pre:
        lines.append(f"  Context summarized         {sum(pre):,} tokens read again to write the summaries")
    kinds = Counter(c.trigger for c in cs)
    lines.append("  Triggered                  " + ", ".join(f"{n} {k}" for k, n in kinds.most_common()))
    if rep.needed:
        s, f = rep.share("summary"), rep.share("flashfold")
        lines.append(f"  Names needed again after   {rep.needed:,} (paths, file names and code names seen before the compaction)")
        lines.append(f"    kept by Claude's summary {s:.0%}")
        ms = [c.flashfold_ms for c in cs if c.flashfold_ms]
        speed = f", in {statistics.median(ms):.0f} ms median" if ms else ""
        lines.append(f"    kept by flashfold        {f:.0%} at the same size{speed}")
        top = rep.dropped()
        if top:
            lines.append("")
            lines.append("  Dropped by the summary, then needed: " + ", ".join(f"{k} ({n})" if n > 1 else k for k, n in top))
    lines.append("")
    lines.append("Read on your machine only. flashfold keeps the full history too, so `recall` can bring back anything it folds.")
    return "\n".join(lines)


def share(rep: Report) -> str:
    """Totals only: nothing here names a file, a project or a person."""
    install = "/plugin install flashfold --marketplace harish-nair-ai/flashfold"
    n = len(rep.compactions)
    if not n:
        return f"flashfold report: no compactions by Claude Code to report yet.\n{install}"
    lines = [f"Claude Code compacted my sessions {n} time{'s' if n > 1 else ''}."]
    if rep.seconds:
        lines.append(f"I waited {_minutes(rep.seconds)} for it.")
    if rep.needed:
        lines.append(f"Of {rep.needed:,} names it needed again afterwards, its summaries still had {rep.share('summary'):.0%}.")
        lines.append(f"A flashfold digest of the same size would have had {rep.share('flashfold'):.0%}.")
    return "\n".join([*lines, "", "Try it in Claude Code:", install])


def to_json(rep: Report) -> str:
    return json.dumps(
        {
            "root": rep.root,
            "files": rep.files,
            "sessionsCompacted": rep.sessions_compacted,
            "compactions": len(rep.compactions),
            "byPlugins": rep.by_plugins,
            "secondsWaiting": round(rep.seconds, 1),
            "namesNeeded": rep.needed,
            "keptBySummary": rep.share("summary"),
            "keptByFlashfold": rep.share("flashfold"),
            "droppedMostOften": rep.dropped(),
            "details": [{**asdict(c), "needed": len(c.needed), "kept_by_summary": len(c.kept_by_summary), "kept_by_flashfold": len(c.kept_by_flashfold)} for c in rep.compactions],
        },
        indent=2,
    )

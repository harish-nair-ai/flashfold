"""Turn Claude Code session transcripts into benchmark cases, in plain Python.

A Python port of the case extraction in foldback's bench/head-to-head.ts, so the
benchmark can be rerun without Node. It writes the same records:

* recorded cases: every compaction Claude Code made, with the history as it
  stood, the size the model's summary and kept messages had (the budget), what
  the session went on to use, and the words of the model's summary;
* cut cases (``--cuts``): the same, at points where no compaction happened, for
  tuning on more data. They have no model summary to compare with.

"What the session went on to use" (``needed``) is every file path, file name,
code name and web address the assistant wrote after the cut that it had seen
before the cut and that was not shown to it again in between.

    python bench/cases.py ROOT --out cases.jsonl [--cuts cuts.jsonl]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from flashfold.anchors import anchor_keys
from flashfold.claude_code import from_claude_code
from flashfold.normalize import text_of

UUID_RE = re.compile(r'"uuid":"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"')
TOKEN = re.compile(r"[A-Za-z0-9_]{3,40}")


def is_obj(v: Any) -> bool:
    return isinstance(v, dict)


def session_files(root: str) -> List[str]:
    out: List[str] = []

    def walk(d: str) -> None:
        try:
            names = sorted(os.listdir(d), key=lambda s: s.encode("utf-16-be"))
        except OSError:
            return
        for name in names:
            p = os.path.join(d, name)
            if os.path.isdir(p):
                if name != "subagents":
                    walk(p)
            elif name.endswith(".jsonl") and not name.startswith("agent-") and name != "journal.jsonl":
                out.append(p)

    walk(root)
    return out


def fnv(s: str) -> int:
    """FNV-1a over UTF-16 code units, as the original computes it."""
    h = 0x811C9DC5
    for i in range(0, len(b := s.encode("utf-16-le")), 2):
        h ^= b[i] | (b[i + 1] << 8)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


GROUP: "re.Pattern[str] | None" = None


def split_of(file: str) -> str:
    """dev (three in ten) or test, by file name, or by the part of the path --group picks out."""
    key = os.path.basename(file)
    if GROUP is not None and (m := GROUP.search(file)) is not None:
        key = m.group(1)
    return "dev" if fnv(key) % 10 < 3 else "test"


def values_text(v: Any, out: Optional[List[str]] = None) -> List[str]:
    out = [] if out is None else out
    if isinstance(v, str):
        out.append(v)
    elif isinstance(v, list):
        for x in v:
            values_text(x, out)
    elif is_obj(v):
        for k in js_keys(v):
            values_text(v[k], out)
    return out


def js_keys(o: dict) -> List[str]:
    """Object.keys order: integer-like keys first, ascending, then the rest in insertion order."""
    ints = [k for k in o if re.fullmatch(r"0|[1-9][0-9]{0,9}", k) and int(k) < 2**32 - 1]
    ints.sort(key=int)
    return ints + [k for k in o if k not in set(ints)]


def stringify(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def events_of(r: dict) -> List[Tuple[str, str]]:
    ev: List[Tuple[str, str]] = []
    if r.get("type") == "attachment":
        a = r.get("attachment")
        ev.append(("in", stringify("" if a is None else a)))
        return ev
    m = r.get("message")
    if not is_obj(m):
        return ev
    c = m.get("content")
    if r.get("type") == "assistant":
        if isinstance(c, str):
            ev.append(("out", c))
        elif isinstance(c, list):
            for b in c:
                if not is_obj(b):
                    continue
                if b.get("type") == "text" and isinstance(b.get("text"), str):
                    ev.append(("out", b["text"]))
                elif b.get("type") == "tool_use":
                    ev.append(("out", "\n".join(values_text(b.get("input")))))
    elif r.get("type") == "user":
        if isinstance(c, str):
            ev.append(("in", c))
        elif isinstance(c, list):
            for b in c:
                if not is_obj(b):
                    continue
                if b.get("type") == "text" and isinstance(b.get("text"), str):
                    ev.append(("in", b["text"]))
                elif b.get("type") == "tool_result":
                    ev.append(("in", text_of(b.get("content"))))
    return ev


def messages_text(messages: Iterable[Any]) -> str:
    parts: List[str] = []
    for m in messages:
        if not is_obj(m):
            continue
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for b in c:
                if not is_obj(b):
                    continue
                if isinstance(b.get("text"), str):
                    parts.append(b["text"])
                elif b.get("type") == "tool_use":
                    parts.append(stringify(b["input"] if b.get("input") is not None else ""))
                elif b.get("type") == "tool_result":
                    parts.append(text_of(b.get("content")))
    return "\n".join(parts)


def content_tokens(text: str) -> Set[str]:
    return {m.group(0).lower() for m in TOKEN.finditer(text)}


def js_len(s: str) -> int:
    """String length in UTF-16 code units, as the budget is computed in the original."""
    return len(s) + sum(1 for ch in s if ord(ch) > 0xFFFF)


class Chain:
    def __init__(self, cid: int, split: str, file: str = "") -> None:
        self.file = file
        self.records: List[dict] = []
        self.seq_of: List[int] = []
        self.uuid_index: Dict[str, int] = {}
        self.pos_of: Dict[str, Tuple[int, int]] = {}
        self.first_seen: Dict[str, int] = {}
        self.seq = 0
        self.compactions = 0
        self.split = split
        self.id = cid

    def fork(self, count: int, seq: int) -> "Chain":
        c = Chain(self.id, self.split, self.file)
        c.records = self.records[:count]
        c.seq_of = self.seq_of[:count]
        c.uuid_index = {u: i for u, i in self.uuid_index.items() if i < count}
        c.pos_of = {u: at for u, at in self.pos_of.items() if at[0] <= count and at[1] <= seq}
        c.first_seen = {k: s for k, s in self.first_seen.items() if s <= seq}
        c.seq = seq
        c.compactions = self.compactions
        return c


class Extractor:
    def __init__(self, cuts_every: int = 0, cut_after: int = 120) -> None:
        self.cases: List[dict] = []
        self.cuts: List[dict] = []
        self.seen_summaries: Set[str] = set()
        self.last_cut: Dict[int, int] = {}
        self.repeats = 0
        self.skipped = {"noHistory": 0, "noSummary": 0}
        self.cuts_every = cuts_every
        self.cut_after = cut_after

    # ------------------------------------------------------------ recorded cases
    def finish(self, c: dict, chain: Chain) -> None:
        if not c["summary"]:
            self.skipped["noSummary"] += 1
            return
        history = from_claude_code(chain.records[: c["historyCount"]])
        if not history:
            self.skipped["noHistory"] += 1
            return
        same = hashlib.sha256(c["summary"].encode("utf-8", "surrogatepass")).hexdigest()
        if same in self.seen_summaries:
            self.repeats += 1
            return
        self.seen_summaries.add(same)
        preserved = [chain.records[i]["message"] for u in c["preserved"] if (i := chain.uuid_index.get(u)) is not None and i < c["historyCount"] and "message" in chain.records[i]]
        preserved_text = messages_text(preserved)
        llm_text = c["summary"] + "\n" + preserved_text
        budget = math.ceil(js_len(c["summary"]) / 4) + math.ceil(js_len(preserved_text) / 4)
        self.last_cut[chain.id] = c["historyCount"]
        full = messages_text(history)
        window = _js_tail(full, budget * 4)
        needed = c["needed"]
        llm_keys = set(anchor_keys(llm_text))
        win_keys = set(anchor_keys(window))
        self.cases.append(
            {
                "chain": chain.id,
                "file": chain.file,
                "k": chain.compactions,
                "split": chain.split,
                "budget": budget,
                "history": history,
                "needed": list(needed),
                "sum": list(content_tokens(c["summary"])),
                "llmKeys": [a for a in needed if a in llm_keys],
                "winKeys": [a for a in needed if a in win_keys],
                "llmMs": c["llmMs"],
                "summary": c["summary"],
                "llmText": llm_text,
            }
        )

    # ------------------------------------------------------------ one file
    def run_file(self, file: str, cut_uuid: Optional[str], chain: Chain) -> None:
        open_: Optional[dict] = None
        awaiting = False
        first = True
        copies: Set[str] = set()
        cut: Optional[dict] = None
        with open(file, encoding="utf-8", errors="surrogateescape") as fh:
            for line in fh:
                if not line.startswith('{"parentUuid"'):
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if not is_obj(r) or r.get("isSidechain") is True:
                    continue
                is_first, first = first, False
                uuid = r["uuid"] if isinstance(r.get("uuid"), str) else None
                if uuid is not None and uuid in copies and uuid in chain.pos_of:
                    continue
                if r.get("type") == "system":
                    if r.get("subtype") != "compact_boundary":
                        if uuid is not None:
                            chain.pos_of[uuid] = (len(chain.records), chain.seq)
                        continue
                    if open_ is not None:
                        self.finish(open_, chain)
                    if cut is not None:
                        self._end_cut(cut, chain)
                        cut = None
                    cm = r["compactMetadata"] if is_obj(r.get("compactMetadata")) else {}
                    pm = cm["preservedMessages"] if is_obj(cm.get("preservedMessages")) else {}
                    pres = [u for u in pm.get("uuids", []) if isinstance(u, str)] if isinstance(pm.get("uuids"), list) else []
                    count, seq = len(chain.records), chain.seq
                    if is_first and cut_uuid is not None and cut_uuid in chain.pos_of:
                        count, seq = chain.pos_of[cut_uuid]
                    copies = set(pres)
                    open_ = {
                        "seq": seq,
                        "historyCount": count,
                        "preserved": pres,
                        "summary": "",
                        "llmMs": cm["durationMs"] if isinstance(cm.get("durationMs"), (int, float)) and not isinstance(cm.get("durationMs"), bool) else 0,
                        "inputs": set(),
                        "needed": {},
                    }
                    chain.compactions += 1
                    awaiting = True
                    continue
                if r.get("type") not in ("user", "assistant", "attachment"):
                    continue
                if r.get("type") == "user" and r.get("isCompactSummary") is True:
                    if open_ is not None and awaiting:
                        open_["summary"] = text_of(r["message"].get("content")) if is_obj(r.get("message")) else ""
                        awaiting = False
                    continue
                chain.seq += 1
                if cut is not None and chain.seq > cut["seq"] + self.cut_after:
                    self._end_cut(cut, chain)
                    cut = None
                for kind, text in events_of(r):
                    if not text:
                        continue
                    keys = anchor_keys(text)
                    for o in (open_, cut):
                        if o is None:
                            continue
                        if kind == "in":
                            o["inputs"].update(keys)
                        else:
                            for k in keys:
                                s = chain.first_seen.get(k)
                                if s is not None and s <= o["seq"] and k not in o["inputs"]:
                                    o["needed"].setdefault(k, None)
                    for k in keys:
                        chain.first_seen.setdefault(k, chain.seq)
                if r.get("type") != "attachment" or (is_obj(r.get("attachment")) and r["attachment"].get("type") == "queued_command"):
                    if uuid is not None:
                        chain.uuid_index[uuid] = len(chain.records)
                    chain.records.append(r)
                    chain.seq_of.append(chain.seq)
                    if self.cuts_every and cut is None and r.get("type") == "user" and self._due(chain):
                        cut = {"seq": chain.seq, "historyCount": len(chain.records), "inputs": set(), "needed": {}}
                if uuid is not None:
                    chain.pos_of[uuid] = (len(chain.records), chain.seq)
        if open_ is not None:
            self.finish(open_, chain)
        if cut is not None:
            self._end_cut(cut, chain)

    # ------------------------------------------------------------ cut cases
    def _due(self, chain: Chain) -> bool:
        last = getattr(chain, "_cut_at", 0)
        if len(chain.records) - last < self.cuts_every:
            return False
        chain._cut_at = len(chain.records)  # type: ignore[attr-defined]
        return True

    def _end_cut(self, cut: dict, chain: Chain) -> None:
        if not cut["needed"]:
            return
        history = from_claude_code(chain.records[: cut["historyCount"]])
        if len(history) < 20:
            return
        self.cuts.append({"chain": chain.id, "file": chain.file, "at": cut["historyCount"], "split": chain.split, "history": history, "needed": list(cut["needed"])})

    # ------------------------------------------------------------ a whole folder
    def run(self, root: str, split: str = "all") -> None:
        files = session_files(root)
        infos: Dict[str, Optional[str]] = {}
        copies_of: Dict[str, Set[str]] = {}
        wanted: Set[str] = set()
        for f in files:
            r = _first_record(f)
            cut = None
            if r is not None and r.get("type") == "system" and r.get("subtype") == "compact_boundary":
                cm = r["compactMetadata"] if is_obj(r.get("compactMetadata")) else {}
                pm = cm["preservedMessages"] if is_obj(cm.get("preservedMessages")) else {}
                copies_of[f] = {u for u in pm.get("uuids", []) if isinstance(u, str)} if isinstance(pm.get("uuids"), list) else set()
                if isinstance(r.get("logicalParentUuid"), str):
                    cut = r["logicalParentUuid"]
                    wanted.add(cut)
            infos[f] = cut
        where = _locate(files, wanted, copies_of)
        children: Dict[str, List[str]] = {}
        roots: List[str] = []
        for f, cut in infos.items():
            parent = where.get(cut) if cut is not None else None
            if parent is not None and parent != f:
                children.setdefault(parent, []).append(f)
            else:
                roots.append(f)
        if split in ("dev", "test"):
            roots = [r for r in roots if split_of(r) == split]

        def walk(f: str, chain: Chain) -> None:
            self.run_file(f, infos[f], chain)
            kids = [k for k in children.get(f, []) if infos[k] in chain.pos_of]
            kids.sort(key=lambda k: (chain.pos_of[infos[k]][1], k.encode("utf-16-be")))  # type: ignore[index]
            for i, kid in enumerate(kids):
                count, seq = chain.pos_of[infos[kid]]  # type: ignore[index]
                at_end = count == len(chain.records) and i == len(kids) - 1
                walk(kid, chain if at_end else chain.fork(count, seq))

        for i, f in enumerate(roots):
            walk(f, Chain(i, split_of(f), os.path.basename(f)))


def _js_tail(s: str, n: int) -> str:
    """s.slice(max(0, s.length - n)) with JavaScript string lengths."""
    if all(ord(ch) <= 0xFFFF for ch in s):
        return s[max(0, len(s) - n):]
    u = s.encode("utf-16-le", "surrogatepass")
    return u[max(0, len(u) // 2 - n) * 2:].decode("utf-16-le", "surrogatepass")


def _first_record(file: str) -> Optional[dict]:
    with open(file, encoding="utf-8", errors="surrogateescape") as fh:
        for line in fh:
            if not line.startswith('{"parentUuid"'):
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if is_obj(r) and r.get("isSidechain") is not True:
                return r
    return None


def _locate(files: List[str], wanted: Set[str], copies_of: Dict[str, Set[str]]) -> Dict[str, str]:
    where: Dict[str, str] = {}
    if not wanted:
        return where
    for f in files:
        own = copies_of.get(f)
        with open(f, encoding="utf-8", errors="surrogateescape") as fh:
            for line in fh:
                if not line.startswith('{"parentUuid"'):
                    continue
                for m in UUID_RE.finditer(line):
                    u = m.group(1)
                    if u not in wanted or u in where or (own is not None and u in own):
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if is_obj(r) and r.get("uuid") == u and r.get("isSidechain") is not True:
                        where[u] = f
    return where


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="all", choices=("all", "dev", "test"))
    ap.add_argument("--cuts", help="also write cut cases here")
    ap.add_argument("--cuts-every", type=int, default=150, help="records between cut cases")
    ap.add_argument("--group", help="regex whose first group names the project a file belongs to; files of one project share a split")
    a = ap.parse_args(argv)
    global GROUP
    GROUP = re.compile(a.group) if a.group else None
    ex = Extractor(cuts_every=a.cuts_every if a.cuts else 0)
    ex.run(a.root, a.split)
    with open(a.out, "w", encoding="utf-8") as fh:
        for c in ex.cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    if a.cuts:
        with open(a.cuts, "w", encoding="utf-8") as fh:
            for c in ex.cuts:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(ex.cases)} recorded cases, {len(ex.cuts)} cut cases; skipped {ex.skipped}, {ex.repeats} repeats", file=sys.stderr)


if __name__ == "__main__":
    main()

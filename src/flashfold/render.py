"""Laying the digest out inside a character budget."""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Set

from ._find import Finder
from ._js import jre, last_index, trim, trim_end
from .ledger import CommandEntry, DirEntry, ErrorEntry, FileEntry, Ledger, StateEntry, WebEntry, input_paths, op_of, recency, without_heredocs
from .lines import Base, Lines, build_lines, change_gist, one_line, outcome, rel_to, script_body, script_gist, short_tool, strip_cd
from .select import fill, worth
from .turns import Turn
from .weights import LINE_WEIGHTS
from .work import Work, WorkCall

DEFAULT_WEIGHTS: Dict[str, float] = {
    "timeline": 0.74,
    "files": 0.1,
    "commands": 0.02,
    "web": 0.02,
    "errors": 0.03,
    "state": 0.05,
    "names": 0.04,
    "work": 0.05,
}

TUNE = {
    "touchHalfLife": 1.5,
    "saidHalfLife": 8,
    "saidWeight": 0.8,
    "changeWeight": 0.5,
    "runWeight": 0.8,
    "onceWeight": 0.4,
    "orderWeight": 0.4,
    "orderHalfLife": 30,
    "fileNames": 3,
    "workHalf": 0.7,
    "workFloor": 2400,
    "leanBelow": 8000,
    "tailBlockShare": 1,
}

_TRAIL_SP = jre(r"[ \t]+$", "gm")
_NL3 = jre(r"\n{3,}", "g")


def squeeze(text: str) -> str:
    """Tidy whitespace without changing a word."""
    return trim(_NL3.sub("\n\n", _TRAIL_SP.sub("", text)))


def _digits(n: int) -> int:
    return len(str(n))


def clip(text: str, mx: float, ref: Optional[str] = None, head_share: float = 0.7) -> str:
    """Keep the start and the end of a long text and say how much was cut between them. Never longer than ``mx``."""
    n = len(text)
    if n <= mx:
        return text
    if mx <= 0:
        return ""
    if n <= mx + 24 and ref is None:
        return text
    pointer = f", recall {ref}" if ref is not None else ""
    marker_len = 14 + _digits(n) + len(pointer)
    keep = mx - marker_len
    if keep < 16:
        return text[: int(mx - 1)] + "…" if mx > 1 else "…"
    head_len = math.ceil(keep * head_share)
    tail_len = int(keep - head_len)
    hb = max(last_index(text, " ", head_len), last_index(text, "\n", head_len))
    if hb > head_len - 24 and hb > 0:
        head_len = hb
    tail_start = n - tail_len
    ts = text.find(" ", tail_start)
    tn = text.find("\n", tail_start)
    tb = tn if ts == -1 else (ts if tn == -1 else min(ts, tn))
    if tb != -1 and tb < tail_start + 24:
        tail_len = n - tb - 1
    cut = n - head_len - tail_len
    return f"{text[:head_len]} …(+{cut} chars{pointer})… {text[n - tail_len:] if tail_len > 0 else ''}"


def share_out(lengths: Sequence[int], weights: Sequence[float], quota: float, floor: int) -> List[int]:
    """Per-item character caps that share ``quota`` in proportion to ``weights``."""
    n = len(lengths)
    total = sum(lengths)
    if total <= quota:
        return list(lengths)
    if quota <= 0:
        return [0] * n
    floor_sum = sum(min(l, floor) for l in lengths)
    f = math.floor((floor * quota) / floor_sum) if floor_sum > quota else floor

    def used(c: float) -> int:
        u = 0
        for i in range(n):
            u += min(lengths[i], max(f, math.floor(c * weights[i])))
        return u

    hi = 64.0
    while used(hi) <= quota and hi < 1e12:
        hi *= 2
    lo = 0.0
    for _ in range(48):
        mid = (lo + hi) / 2
        if used(mid) <= quota:
            lo = mid
        else:
            hi = mid
    return [min(l, max(f, math.floor(lo * weights[i]))) for i, l in enumerate(lengths)]


def lead(text: str, mx: int, head_share: float = 0.7) -> str:
    """Shorten a text for the timeline, keeping its opening (or opening and end when there is room)."""
    if len(text) <= mx + 24:
        return text
    if mx >= 240:
        return clip(text, mx, None, head_share)
    if mx < 48:
        return ""
    cut = mx - 16 - _digits(len(text))
    sl = text[:cut]
    stop = max(sl.rfind(". "), sl.rfind(".\n"), sl.rfind("! "), sl.rfind("? "), sl.rfind("\n"))
    if stop > cut * 0.5:
        cut = stop + 1
    else:
        sp = sl.rfind(" ")
        if sp > cut * 0.6:
            cut = sp
    kept = trim_end(text[:cut])
    return f"{kept} …(+{len(text) - len(kept)} chars)"


def _file_score(f: FileEntry, last: int, last_order: int) -> float:
    real = f.read + f.edit + f.write
    ops = real + f.search + f.run
    touched = recency(f.last, last, TUNE["touchHalfLife"]) if f.last > 0 else 0
    if real == 0:
        touched *= TUNE["runWeight"] if f.run > 0 else 0.4
    changed = TUNE["changeWeight"] * recency(f.last_change, last, TUNE["touchHalfLife"]) if f.last_change > 0 else 0
    said = TUNE["saidWeight"] * recency(f.said, last, TUNE["saidHalfLife"]) if f.said > 0 else 0
    fresh = TUNE["orderWeight"] / (1 + (last_order - f.order) / TUNE["orderHalfLife"]) if f.order > 0 else 0
    often = TUNE["onceWeight"] + (1 - TUNE["onceWeight"]) * min(1, (ops - 1) / 3)
    return (touched + changed + fresh) * often + said


def rank_files(files: Sequence[FileEntry], last: int) -> List[FileEntry]:
    """Files ordered by how likely they are to matter next."""
    last_order = 0
    for f in files:
        if f.order > last_order:
            last_order = f.order
    scored = [(f, _file_score(f, last, last_order)) for f in files]
    scored.sort(key=lambda x: (-x[1], -x[0].order, x[0].path))
    return [x[0] for x in scored]


def common_root(paths: Sequence[str]) -> str:
    """The folder most of the given paths sit under, with its trailing slash; '' when there is none."""
    absp = [p for p in paths if p.startswith("/") or p.startswith("~/")]
    if len(absp) < 3:
        return ""
    counts: Dict[str, int] = {}
    for p in absp:
        i = p.find("/", 1)
        while i != -1:
            pre = p[: i + 1]
            counts[pre] = counts.get(pre, 0) + 1
            i = p.find("/", i + 1)
    best = ""
    for pre, c in counts.items():
        if c >= len(absp) * 0.6 and len(pre) > len(best) and len(pre.split("/")) >= 4:
            best = pre
    return best


def _file_label(f: FileEntry, root: str) -> str:
    s = f.path[len(root) :] if root and f.path.startswith(root) and len(f.path) > len(root) else f.path
    ops: List[str] = []
    for n, ch in ((f.write, "w"), (f.edit, "e"), (f.read, "r"), (f.search, "s"), (f.run, "x")):
        if n > 0:
            ops.append(f"{ch}{n}" if n > 1 else ch)
    s += f" {' '.join(ops)} @t{f.last}"
    if f.symbols and TUNE["fileNames"] > 0:
        top = [e[0] for e in sorted(f.symbols.items(), key=lambda e: (-e[1], e[0]))[: TUNE["fileNames"]]]
        s += f" ({', '.join(top)})"
    return s


def _files_text(chosen: Sequence[FileEntry], total: int, root: str) -> str:
    out = ["## Files\nw written, e edited, r read, s searched, x used in a command; @ last turn; (names defined)\n"]
    if root:
        out.append(f"root: {root}\n")
    for f in chosen:
        out.append(_file_label(f, root) + "\n")
    if len(chosen) < total:
        out.append(f"(+{total - len(chosen)} more files, not listed)\n")
    return "".join(out)


def render_files(ranked: Sequence[FileEntry], quota: float, root: str) -> str:
    if not ranked or quota < 60:
        return ""
    whole = _files_text(ranked, len(ranked), root)
    if len(whole) <= quota:
        return whole
    lo, hi = 0, len(ranked)
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if len(_files_text(ranked[:mid], len(ranked), root)) <= quota:
            lo = mid
        else:
            hi = mid - 1
    return "" if lo == 0 else _files_text(ranked[:lo], len(ranked), root)


def _take_lines(title: str, lines: Sequence[str], quota: float, more_label: str) -> str:
    if not lines:
        return ""
    used = len(title)
    out = [title]
    n = 0
    for l in lines:
        if used + len(l) + 1 > quota:
            break
        out.append(l + "\n")
        used += len(l) + 1
        n += 1
    if n == 0:
        return ""
    if n < len(lines):
        out.append(f"(+{len(lines) - n} more {more_label})\n")
    return "".join(out)


def render_commands(commands: Sequence[CommandEntry], quota: float, base: Optional[Base] = None, dirs: Sequence[DirEntry] = ()) -> str:
    base = base or Base()
    frm = ", ".join(f"{d.dir}{f' ×{d.count}' if d.count > 1 else ''}" for d in list(dirs)[:3])
    title = f"## Commands\nrun from: {frm}\n" if frm else "## Commands\n"
    lines = []
    for c in commands:
        ex = one_line(strip_cd(c.example, base), 120)
        s = c.head
        if c.count > 1:
            s += f" ×{c.count}"
        if c.failed > 0:
            s += f" ({c.failed} failed)"
        s += f" @t{c.last}"
        if ex != c.head:
            s += f": {ex}"
        lines.append(s)
    return _take_lines(title, lines, quota, "commands")


_QS = jre(r"[?#]")


def _shown_url(url: str) -> str:
    if len(url) <= 150:
        return url
    m = _QS.search(url)
    bare = url if m is None else url[: m.start()]
    return bare + ("" if m is None else "?…") if len(bare) <= 150 else bare[:149] + "…"


def render_web(web: Sequence[WebEntry], quota: float) -> str:
    lines = [f"{_shown_url(w.url)}{f' ×{w.count}' if w.count > 1 else ''} @t{w.last}" for w in web]
    return _take_lines("## Web\n", lines, quota, "addresses")


def render_errors(errors: Sequence[ErrorEntry], quota: float, refs: bool = True) -> str:
    opened = [e for e in errors if not e.resolved]
    picked = opened + [e for e in errors if e.resolved][:3]
    lines = []
    for e in picked:
        s = f"@t{e.turn} {short_tool(e.tool)}"
        if e.target:
            s += " " + ("…" + e.target[-69:] if len(e.target) > 70 else e.target)
        s += f": {e.line}"
        if e.count > 1:
            s += f" ×{e.count}"
        if refs and e.msg >= 0:
            s += f" [m{e.msg}.{e.block}]"
        if e.resolved:
            s += " (later succeeded)"
        lines.append(s)
    return _take_lines("## Errors\n", lines, quota, "errors")


def render_state(state: Sequence[StateEntry], quota: float, refs: bool = True) -> str:
    if not state or quota < 80:
        return ""
    shown = list(state)[:2]
    title = "## State\n"
    each = math.floor((quota - len(title)) / len(shown))
    out = [title]
    for s in shown:
        later = f" (+{s.later} partial update{'' if s.later == 1 else 's'} after it)" if s.later > 0 else ""
        head = f"{short_tool(s.tool)} @t{s.turn}{f' [m{s.msg}.{s.block}]' if refs else ''}{later}:\n"
        out.append(head + clip(squeeze(s.text), max(0, each - len(head) - 1)) + "\n")
    return "".join(out)


def render_names(terms: Sequence[str], quota: float, already: str) -> str:
    """Code names the conversation used that the rest of the digest does not already show."""
    if not terms or quota < 40:
        return ""
    title = "## Names\n"
    used = len(title)
    picked: List[str] = []
    seen = Finder(already)
    for t in terms:
        if t in seen:
            continue
        if used + len(t) + 2 > quota:
            break
        picked.append(t)
        used += len(t) + 2
    return "" if not picked else title + ", ".join(picked) + "\n"


_FC1 = jre(r"[ \t]*\n\s*", "g")
_FC2 = jre(r"[ \t]{2,}", "g")
_FC3 = jre(r"(?:\s*⏎)+\s*$")
_WS = jre(r"\s+", "g")


def _flat_command(cmd: str, base: Base) -> str:
    return trim(_FC3.sub("", _FC2.sub(" ", _FC1.sub(" ⏎ ", strip_cd(cmd, base))), count=1))


def _work_line(w: WorkCall, base: Base, cap: float, with_outcome: bool) -> str:
    end = ""
    if with_outcome or (w.call.error and w.cmd is not None):
        o = outcome(w.call, 170)
        if w.call.error:
            end = f" ✗ {o}"
        elif o:
            end = f" → {o}"
    room = max(40, cap - len(end))
    if w.cmd is not None:
        scripted = [e for e in w.effects if e.code is not None]
        if scripted:
            files = ", ".join(dict.fromkeys(rel_to(e.path, base.root) for e in scripted))
            gist = script_gist(scripted[0].code or "", room - len(files) - 17)
            if gist:
                return f"$ script edits {files}: {gist}{end}"
            body = script_body(scripted[0].code or "")
            if body:
                return f"$ script edits {files}: {clip(body, max(24, room - len(files) - 17), None, 0.3)}{end}"
        return f"$ {clip(_flat_command(without_heredocs(w.cmd), base), room - 2)}{end}"
    op = op_of(w.call.name, w.call.input)
    if op in ("edit", "write"):
        named = ", ".join(rel_to(p, base.root) for p in input_paths(w.call.input)[:2])
        gist = change_gist(w.call.input, max(40, room - len(named) - len(op) - 3))
        return f"{op} {named}{f': {gist}' if gist else ''}{end}"
    return clip(f"{short_tool(w.call.name)} {_WS.sub(' ', w.call.text)}", room) + end


class WorkText:
    __slots__ = ("text", "shown")

    def __init__(self, text: str, shown: Set[str]) -> None:
        self.text = text
        self.shown = shown


CHANGE_FLOOR = 140


def render_work(work: Optional[Work], quota: float, base: Base) -> WorkText:
    """The latest request's work: every change that still stands, then what was run after the last of them."""
    shown: Set[str] = set()
    if work is None or quota < 180:
        return WorkText("", shown)

    def key(w: WorkCall) -> str:
        return f"{w.call.msg}.{w.call.block}"

    head = f"## Latest work\nRequest [t{work.turn}], oldest first.\n"
    room = quota - len(head)
    changed = len(work.changes) > 0
    run_room = math.floor(room * 0.4) if changed else room
    run_lines: List[str] = []
    run_used = 0
    i = len(work.checks) - 1
    while i >= 0 and len(run_lines) < (4 if changed else 6):
        w = work.checks[i]
        left = run_room - 48 - run_used - 3
        if left < 110:
            break
        l = f"  {_work_line(w, base, min(330, left), True)}\n"
        run_lines.insert(0, l)
        run_used += len(l)
        shown.add(key(w))
        i -= 1
    earlier = len(work.checks) - len(run_lines)
    ear = f" (+{earlier} earlier)" if earlier > 0 else ""
    if not changed:
        runs = f"No file was changed. Last runs{ear}:\n{''.join(run_lines)}" if run_lines else ""
    elif not work.checks:
        runs = "Nothing was run after the last change.\n"
    elif not run_lines:
        runs = f"({len(work.checks)} runs after the last change, not shown)\n"
    else:
        runs = f"Run after the last change{ear}:\n{''.join(run_lines)}"

    changes = ""
    if changed:
        undone = (
            f" ({work.undone} earlier change{'' if work.undone == 1 else 's'} put back, left out)" if work.undone > 0 else ""
        )
        label = f"Changed{undone}:\n"
        change_room = room - len(runs) - len(label)
        keep = max(1, min(len(work.changes), math.floor(change_room / CHANGE_FLOOR)))
        kept = work.changes[len(work.changes) - keep :]
        more = len(work.changes) - keep
        note = f"  (+{more} earlier change{'' if more == 1 else 's'})\n" if more > 0 else ""
        change_room -= len(note)
        if change_room >= 60:
            full = [len(_work_line(w, base, 1e9, w.ran)) + 3 for w in kept]
            caps = share_out(full, [1] * len(full), change_room, min(CHANGE_FLOOR, math.floor(change_room / keep)))
            lines = []
            for w, cap in zip(kept, caps):
                shown.add(key(w))
                lines.append(f"  {_work_line(w, base, max(40, cap - 3), w.ran)}\n")
            changes = label + note + "".join(lines)
    text = head + changes + runs
    if len(changes) + len(runs) == 0 or len(text) > quota + 80:
        return WorkText("", set())
    return WorkText(text, shown)


MARKS = {"ask": "  | ", "note": "  ~ ", "call": "  > ", "reply": "  = "}

LEGEND_SHORT = (
    "## Timeline\nOldest first, in the original words: `>` a tool call (→ what came back, ✗ it failed), "
    "`~` a note of the assistant, `=` its closing reply, `|` more from the person.\n"
)
LEGEND = (
    "## Timeline\nOne block per request, oldest first, in the original words. Under a request: `|` more of what "
    "the person wrote, `>` a tool call (→ the telling line of what came back, ✗ it failed), `~` a working note of "
    "the assistant, `=` its closing reply. Lines were picked by rule; what is missing is in the originals.\n"
)


def render_timeline(turns: Sequence[Turn], lines: Lines, chosen: Sequence[int], legend: str = LEGEND) -> str:
    """The chosen lines, grouped under the request each belongs to, in the order they happened."""
    units, heads = lines.units, lines.heads
    out: List[str] = []
    i = 0
    n = len(units)
    while i < n:
        ti = units[i].ti
        j = i
        rest: List[int] = []
        h = heads[ti]
        while j < n and units[j].ti == ti:
            if chosen[j] == 1 and j != h:
                rest.append(j)
            j += 1
        if rest or (h != -1 and chosen[h] == 1):
            tn = turns[ti].n
            out.append(f"[t{tn}] USER: {units[h].text}\n" if h != -1 else f"[t{tn}] (no new request)\n")
            rest.sort(key=lambda k: (units[k].msg, units[k].block, units[k].line))
            for k in rest:
                u = units[k]
                out.append(("  USER: " if u.later else MARKS[u.group]) + u.text + "\n")
        i = j
    return "" if not out else legend + "".join(out)


class Prepared:
    __slots__ = ("ranked", "base", "lines", "value")

    def __init__(self, ranked: List[FileEntry], base: Base, lines: Lines, value: List[float]) -> None:
        self.ranked = ranked
        self.base = base
        self.lines = lines
        self.value = value


_SLASH_END = jre(r"\/?$")


def prepare(turns: Sequence[Turn], ledger: Ledger, line_weights: Optional[Mapping[str, Sequence[float]]] = None, refs: bool = True) -> Prepared:
    ranked = rank_files(ledger.files, ledger.last_turn)
    top = [f.path for f in ranked[:60]]
    root = common_root(top)
    cwd = ledger.dirs[0].dir if ledger.dirs else ""
    at = _SLASH_END.sub("/", cwd, count=1) if len(cwd) > 1 else ""
    if at and root.startswith(at) and any(not p.startswith("/") and not p.startswith("~") for p in top):
        root = at
    base = Base(root, cwd)
    lines = build_lines(turns, base, refs)
    return Prepared(ranked, base, lines, worth(lines, line_weights or LINE_WEIGHTS))


MARK = '<foldback v="1"'
#: The digest's opening for each tag name. ``foldback`` output keeps the original's tag;
#: flashfold writes its own. Both are read back.
MARKS_BY_TAG = {"foldback": MARK, "flashfold": '<flashfold v="1"'}


def is_digest(text: str) -> bool:
    """True when a text starts with a digest that foldback or flashfold wrote."""
    return text.startswith(MARK) or text.startswith(MARKS_BY_TAG["flashfold"])


def render_digest(
    turns: Sequence[Turn],
    ledger: Ledger,
    prepared: Prepared,
    chars: float,
    weights: Mapping[str, float],
    covered: int,
    tail: int,
    recall_tool: "str | bool",
    carried: str,
    work: Optional[Work] = None,
    tag: str = "foldback",
) -> str:
    """Lay the digest out inside ``chars`` characters. Sections that need less pass their room on."""
    refs = recall_tool is not False
    how = (
        f" Refs in brackets point at the originals: [t12] is a whole turn, [m340] a message, [m340.2] one block. "
        f"To read one in full, or to search everything that was cut, call the `{recall_tool}` tool."
        if refs
        else ""
    )
    tail_note = " The most recent messages follow this digest word for word." if tail > 0 else ""
    header = (
        f'{MARKS_BY_TAG[tag]} covered="{covered}" tail="{tail}">\nDigest of the conversation so far, built by rule from the '
        f"original messages (no model wrote it).{how}{tail_note}\n\n"
    )
    footer = f"</{tag}>"
    w = weights
    total = w["timeline"] + w["files"] + w["commands"] + w["web"] + w["errors"] + w["state"] + w["names"] or 1
    room = chars - len(header) - len(footer)
    if room < 200:
        room = 200

    carried_text = ""
    if carried:
        carried_text = f"## Earlier digest\n{clip(carried, math.floor(room * 0.35))}\n\n"
        room -= len(carried_text)

    p = prepared
    work_share = math.floor((room * w["work"]) / (total + w["work"]))
    work_quota = max(work_share, min(math.floor(room * TUNE["workHalf"]), TUNE["workFloor"])) if w["work"] > 0 else 0
    wt = render_work(work, work_quota, p.base)
    if wt.text:
        room -= len(wt.text) + 1
    legend = LEGEND_SHORT if room < TUNE["leanBelow"] else LEGEND

    def base_q(x: float) -> int:
        return math.floor((room * x) / total)

    carry = 0

    def give(x: float) -> int:
        return base_q(x) + carry

    def took(quota: int, text: str) -> str:
        nonlocal carry
        carry = max(0, quota - len(text))
        return text

    q = give(w["state"])
    state = took(q, render_state(ledger.state, q, refs))
    q = give(w["errors"])
    errors = took(q, render_errors(ledger.errors, q, refs))
    q = give(w["commands"])
    commands = took(q, render_commands(ledger.commands, q, p.base, ledger.dirs))
    q = give(w["web"])
    web = took(q, render_web(ledger.web, q))
    q = give(w["files"])
    files = took(q, render_files(p.ranked, q, p.base.root))

    spent = len(state) + len(errors) + len(commands) + len(web) + len(files)
    names_base = base_q(w["names"])
    line_room = room - spent - names_base - len(legend) - 8
    value = p.value
    if wt.shown:
        value = list(p.value)
        for i, u in enumerate(p.lines.units):
            if u.group == "call" and u.line == 0 and f"{u.msg}.{u.block}" in wt.shown:
                value[i] = 0
    timeline = render_timeline(turns, p.lines, fill(p.lines, value, line_room)[0], legend) if line_room > 0 else ""
    names_room = min(room - spent - len(timeline) - 8, max(names_base, math.floor(room * 0.25)))
    names = render_names(ledger.terms, names_room, timeline + files + commands + web + errors + state + wt.text)
    over = room - spent - len(timeline) - len(names) - 8
    if over > 200:
        files = render_files(p.ranked, q + over, p.base.root)
        names = render_names(ledger.terms, names_room, timeline + files + commands + web + errors + state + wt.text)

    parts = [s for s in (timeline, files, commands, web, errors, state, names, wt.text) if s]
    return header + carried_text + "\n".join(parts) + footer

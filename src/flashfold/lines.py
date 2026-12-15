"""The conversation broken into the lines a digest is built from, each with the
plain measurements the scorer reads. Nothing here understands the text; it only
splits, counts and matches patterns."""

from __future__ import annotations

from ._memo import memo

from ._jsmath import js_log2

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ._js import is_obj, jre, last_index, okeys, trim
from .ledger import checklist_of, error_line, input_command, input_paths, op_of
from .normalize import stated_exit, unwrap_result
from .turns import CallInfo, Note, Turn

GROUPS = ("ask", "reply", "note", "call")

FEATURES = (
    "bias",
    "first", "early", "last", "blockShort", "blockLong",
    "short", "long", "num", "path", "code", "hash", "quote", "label", "tag", "question",
    "intro", "table",
    "why", "state", "error", "change", "rule",
    "age", "age2", "far", "turnsBack", "newest", "recent", "oldest",
    "busy",
    "fwd", "fwdUser", "back", "rare",
    "shell", "edit", "look", "failed", "out", "mutates", "described",
    "reread", "rerun", "reedit",
    "said",
)
F: Dict[str, int] = {name: i for i, name in enumerate(FEATURES)}
NF = len(FEATURES)


class Unit:
    __slots__ = ("ti", "turn", "group", "msg", "block", "line", "text", "cost", "x", "words", "head", "later")

    def __init__(self, ti: int, turn: int, group: str, msg: int, block: int, line: int, text: str, cost: int, x: List[float], words: List[int]) -> None:
        self.ti = ti
        self.turn = turn
        self.group = group
        self.msg = msg
        self.block = block
        self.line = line
        self.text = text
        self.cost = cost
        self.x = x
        self.words = words
        self.head = False
        self.later = False


class Lines:
    __slots__ = ("units", "heads", "word_weight")

    def __init__(self, units: List[Unit], heads: List[int], word_weight: List[int]) -> None:
        self.units = units
        self.heads = heads
        self.word_weight = word_weight


class Base:
    """Where paths and commands are shown relative to."""

    __slots__ = ("root", "cwd")

    def __init__(self, root: str = "", cwd: str = "") -> None:
        self.root = root
        self.cwd = cwd


REACH_NEAR = 600_000
REACH_FAR = 3_000_000

STOP = frozenset(
    (
        "the and for was were with that this from not are has have had will would can could should but then than its into out all any "
        "you your our their they them been being which when what where who how why did does done use used using via per also only just "
        "after before there here about over under more most some such each other one two get got make made let now see new"
    ).split(" ")
)
WORD_RE = jre(r"[a-z0-9_]{3,}", "g")


def words_of(text: str, cap: int = 40) -> List[str]:
    """The distinct informative words of a text, lower-cased, in order. Do not change the list returned."""
    return _words_of(text, cap)


@memo
def _words_of(text: str, cap: int) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for m in WORD_RE.finditer(text.lower()):
        w = m.group(0)
        if w in STOP or w in seen:
            continue
        seen.add(w)
        out.append(w)
        if len(out) >= cap:
            break
    return out


def short_tool(name: str) -> str:
    """``mcp__server__do_thing`` reads better as ``do_thing``."""
    i = name.rfind("__")
    return name[i + 2 :] if i != -1 and i + 2 < len(name) else name


_WS = jre(r"\s+", "g")


def one_line(text: str, mx: int) -> str:
    nl = text.find("\n")
    first = trim(_WS.sub(" ", text if nl == -1 else text[:nl]))
    more = nl != -1 and len(trim(text[nl:])) > 0
    if len(first) > mx:
        return first[: mx - 1] + "…"
    return first + " …" if more else first


_CD = jre(r"""^\s*cd\s+(?:"([^"]*)"|'([^']*)'|(\S+))\s*(?:&&|;)\s*""")


def _first_group(m: "re.Match[str]") -> str:
    for g in m.groups():
        if g is not None:
            return g
    return ""


def strip_cd(cmd: str, base: Base) -> str:
    """Drop a leading ``cd <folder> &&`` when the digest already names that folder."""
    if not base.root and not base.cwd:
        return cmd
    m = _CD.search(cmd)
    if m is None:
        return cmd
    d = _first_group(m)
    d = d if d.endswith("/") else d + "/"
    rest = cmd[len(m.group(0)) :]
    if d == base.root or (base.cwd and d == base.cwd + "/"):
        return rest
    if base.root and d.startswith(base.root):
        return f"cd {d[len(base.root):-1]} && {rest}"
    return cmd


def rel_to(path: str, root: str) -> str:
    return path[len(root) :] if root and path.startswith(root) and len(path) > len(root) else path


WRITTEN_KEY = jre(
    r"^(?:new_string|new_str|old_string|old_str|content|contents|file_text|insert_text|new_content|new_source|patch|diff|code|body|replacement)$",
    "i",
)
NEW_KEY = jre(r"^(?:new_string|new_str|content|contents|file_text|insert_text|new_content|new_source|replacement|code)$", "i")
OLD_KEY = jre(r"^(?:old_string|old_str)$", "i")
NOTE_KEY = jre(r"^(?:description|explanation|reason|summary|title)$", "i")


def _arg_gist(input: Any, skip: Sequence[str], mx: int) -> str:
    """The short string arguments of a tool call that are not file paths or text being written."""
    parts: List[str] = []

    def add(x: str) -> None:
        if not x or x in skip:
            return
        parts.append(one_line(x, 90))

    def walk(v: Any, depth: int) -> None:
        if isinstance(v, list):
            for x in v:
                if isinstance(x, str):
                    add(x)
                elif depth < 2:
                    walk(x, depth + 1)
            return
        if not is_obj(v):
            return
        for k in okeys(v):
            x = v[k]
            if isinstance(x, str):
                if not WRITTEN_KEY.search(str(k)):
                    add(x)
            elif depth < 2:
                walk(x, depth + 1)

    if isinstance(input, str):
        add(input)
    else:
        walk(input, 0)
    text = " · ".join(parts)
    return text[: mx - 1] + "…" if len(text) > mx else text


FENCE = jre(r"^\s*(?:```|~~~)")
RULE_LINE = jre(r"^[\s|:+-]*$|^\s*(?:[-=*_]\s*){3,}$")
LEAD_MARK = jre(r"^(?:(?:[-*+•–]|\d{1,3}[.)]|#{1,6}|>)\s+)+")
SENTENCE = jre(r"""(?<=[.!?])\s+(?=[A-Z0-9"'`([*_])""")
_LABEL = jre(r"""^[A-Z][\w /&()'-]{1,40}:(?:\s|$)""")


class Piece:
    __slots__ = ("text", "label", "intro")

    def __init__(self, text: str, label: bool, intro: bool) -> None:
        self.text = text
        self.label = label
        self.intro = intro


LINE_CAP = 300
TEXT_HEAD = 40_000
TEXT_TAIL = 20_000


def pieces_of(text: str) -> List[Piece]:
    """A text as the lines it is made of: list marks and headings stripped, long paragraphs split at sentence ends."""
    src = text[:TEXT_HEAD] + "\n" + text[len(text) - TEXT_TAIL :] if len(text) > TEXT_HEAD + TEXT_TAIL else text
    out: List[Piece] = []
    fence = False
    prev = ""

    def push(t: str, label: bool, heading: bool = False) -> None:
        nonlocal prev
        s = t[: LINE_CAP - 1] + "…" if len(t) > LINE_CAP else t
        if len(s) < 2 or s == prev:
            return
        prev = s
        out.append(Piece(s, label, heading or s.endswith(":")))

    for raw in src.split("\n"):
        if FENCE.search(raw):
            fence = not fence
            continue
        line = trim(_WS.sub(" ", raw))
        if not line or RULE_LINE.search(line):
            continue
        if fence:
            push(line, False)
            continue
        heading = line[0] == "#"
        line = LEAD_MARK.sub("", line, count=1)
        bold = line.startswith("**")
        if "**" in line:
            line = line.replace("**", "")
        label = heading or bold or _LABEL.search(line) is not None
        if len(line) <= LINE_CAP:
            push(line, label, heading)
        else:
            for i, part in enumerate(SENTENCE.split(line)):
                push(trim(part), label and i == 0, heading)
    return out


HAS_NUM = jre(r"\d")
HAS_PATH = jre(
    r"""(?:^|[\s"'`(=:])(?:~|\.{1,2})?\/[\w@.+-]+(?:\/[\w@.+-]+)+|[\w-]+\.(?:tsx?|jsx?|mjs|cjs|py|rb|go|rs|java|kt|swift|php|cs|cpp|cc|hpp|h|c|sql|sh|md|json|jsonl|ya?ml|toml|ini|env|lock|css|scss|html?|vue|svelte|csv|txt|xml|conf|cfg|log)\b"""
)
HAS_CODE = jre(
    r"`[^`\n]{2,}`|\b[a-z]+[A-Z][A-Za-z0-9]*\b|\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b|\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b|--[a-z][\w-]+|\(\)"
)
HAS_HASH = jre(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b")
HAS_QUOTE = jre(r"""\"[^"\n]{3,}"|“[^”\n]{3,}”|(?:^|\s)'[^'\n]{3,}'""")
TAG_LINE = jre(r"^<\/?[A-Za-z][^>]*>$|^<[A-Za-z][\w-]*(?:\s[^>]*)?>\s*$")
CUE_WHY = jre(
    r"\b(?:because|since|so that|therefore|root cause|caused by|turns? out|turned out|the (?:problem|issue|bug|reason|cause|culprit|fix|catch) (?:is|was)|due to|instead of|rather than|decided|chose|chosen|going with|went with|opted|trade-?off|which means|that'?s why|otherwise|so (?:i|we|it))\b",
    "i",
)
CUE_STATE = jre(
    r"\b(?:done|finished|complete[ds]?|remaining|remains|next|todo|to do|pending|still|in progress|not yet|left to|waiting|blocked|ready|so far|status|currently|need(?:s)? (?:to|you)|verified|confirmed|works|working|passes|passing|green)\b",
    "i",
)
CUE_ERROR = jre(
    r"\b(?:errors?|fail(?:s|ed|ing|ure)?|broken|bugs?|crash(?:es|ed)?|exception|wrong|doesn'?t work|not working|rejected|denied|timed? ?out|missing|invalid|regression|conflict|hangs?|stuck)\b",
    "i",
)
CUE_CHANGE = jre(
    r"\b(?:add(?:ed|s)?|remov(?:ed|es)|renam(?:ed|es)|chang(?:ed|es)|updat(?:ed|es)|creat(?:ed|es)|mov(?:ed|es)|replac(?:ed|es)|rewrote|rewritten|fix(?:ed|es)|set to|switched|merged|committed|pushed|deployed|installed|deleted|wired|implemented|refactored|bumped|now (?:uses|is|has|runs|reads|writes))\b",
    "i",
)
CUE_RULE = jre(
    r"\b(?:always|never|don'?t|do not|must|should(?:n'?t)?|only|make sure|ensure|prefer|from now on|no longer|stop|avoid|need(?:s)? to|want(?:s)?|please|important|remember|instead|not allowed|without|keep|let'?s|i'?d like|can you|could you)\b",
    "i",
)
MUTATES = jre(
    r"""\b(?:git\s+(?:commit|push|merge|rebase|reset|revert|cherry-pick|tag|stash|mv|rm|add|pull|clone|init|checkout|switch|restore|worktree)|(?:npm|pnpm|yarn|bun)\s+(?:install|i|add|remove|uninstall|publish|ci|link|version|run\s+(?:build|deploy|migrate))|pip3?\s+(?:install|uninstall)|uv\s+(?:add|pip|sync)|cargo\s+(?:add|build|install|publish)|go\s+(?:build|install|get)|make\b|docker\s+(?:build|run|push|rm|stop|compose)|kubectl\s+(?:apply|delete|create|scale|rollout)|terraform\s+(?:apply|destroy)|systemctl\s+(?:start|stop|restart|enable|disable|reload)|brew\s+(?:install|uninstall|upgrade)|apt(?:-get)?\s+(?:install|remove|upgrade)|pacman\s+-S|gh\s+(?:pr|issue|release|repo)\s+(?:create|merge|close|comment|edit)|vercel|railway\s+up|supabase\s+(?:db|migration|functions)|rm|mv|cp|mkdir|chmod|chown|ln|touch|tee|kill|pkill|killall|sed\s+-i|curl\s+[^|]*-X\s*(?:POST|PUT|PATCH|DELETE)|psql\b[^|]*-c)\b|(?:^|[^>&\d])>{1,2}\s*[\w~./"'$]"""
)


def _shape(x: List[float], text: str, label: bool, intro: bool = False) -> None:
    """Fill in the features that only depend on the line's own text."""
    for i in _shape_of(text, label, intro):
        x[i] = 1


@memo
def _shape_of(text: str, label: bool, intro: bool) -> tuple:
    x = _ShapeSink()
    _shape_into(x, text, label, intro)
    return tuple(x.on)


class _ShapeSink:
    __slots__ = ("on",)

    def __init__(self) -> None:
        self.on: List[int] = []

    def __setitem__(self, i: int, v: float) -> None:
        self.on.append(i)


def _shape_into(x, text: str, label: bool, intro: bool = False) -> None:
    if intro:
        x[F["intro"]] = 1
    if text[:1] == "|":
        x[F["table"]] = 1
    n = len(text)
    if n < 40:
        x[F["short"]] = 1
    elif n > 160:
        x[F["long"]] = 1
    if HAS_NUM.search(text):
        x[F["num"]] = 1
    if HAS_PATH.search(text):
        x[F["path"]] = 1
    if HAS_CODE.search(text):
        x[F["code"]] = 1
    if HAS_HASH.search(text):
        x[F["hash"]] = 1
    if HAS_QUOTE.search(text):
        x[F["quote"]] = 1
    if label:
        x[F["label"]] = 1
    if TAG_LINE.search(text):
        x[F["tag"]] = 1
    if text.endswith("?"):
        x[F["question"]] = 1
    if CUE_WHY.search(text):
        x[F["why"]] = 1
    if CUE_STATE.search(text):
        x[F["state"]] = 1
    if CUE_ERROR.search(text):
        x[F["error"]] = 1
    if CUE_CHANGE.search(text):
        x[F["change"]] = 1
    if CUE_RULE.search(text):
        x[F["rule"]] = 1


def _blank() -> List[float]:
    x: List[float] = [0] * NF
    x[0] = 1
    return x


OUT_HEAD = 60
OUT_TAIL = 40
TELLS = jre(
    r"\b(?:pass(?:ed|es|ing)?|fail(?:ed|s|ure|ures)?|errors?|warnings?|ok|done|success(?:ful|fully)?|total|built|compiled|created|updated|installed|removed|deleted|commit|tests?|files? changed|insertions?|up to date|already|skipped|found|matches?)\b",
    "i",
)
_NL_SLASH = jre(r"\s*\n\s*", "g")


def result_gist(c: CallInfo, after: Set[str], cap: int) -> str:
    """The telling line of what a tool call returned. '' when nothing stands out."""
    if c.r_msg == -1 or not c.r_text:
        return ""
    if c.error:
        l = error_line(c.r_text)
        if l:
            return one_line(l, cap)
        code = stated_exit(c.r_text)
        return f"exit {code}" if code is not None else ""
    text = unwrap_result(c.r_text)
    if not text:
        return ""
    if len(text) <= 140:
        flat = trim(_WS.sub(" ", _NL_SLASH.sub(" / ", text)))
        return flat if 0 < len(flat) <= cap else ""
    lines: List[str] = []
    start = 0
    n = len(text)
    while start < n and len(lines) < OUT_HEAD:
        end = text.find("\n", start)
        if end == -1:
            end = n
        if end > start:
            lines.append(text[start : min(end, start + 400)])
        start = end + 1
    if start < n:
        tail: List[str] = []
        end = n
        while end > start and len(tail) < OUT_TAIL:
            s = last_index(text, "\n", end - 1)
            if s < start:
                s = start - 1
            if end - s > 1:
                tail.append(text[s + 1 : min(end, s + 401)])
            end = s
        lines.extend(reversed(tail))
    best = ""
    best_score = 0.0
    if after:
        for raw in lines:
            l = trim(raw)
            if len(l) < 6:
                continue
            score = 0.0
            for w in words_of(l, 24):
                if w in after:
                    score += 1 if (len(w) >= 6 or HAS_NUM.search(w)) else 0.5
            if score > best_score:
                best_score = score
                best = l
    if best_score >= 2:
        return one_line(best, cap)
    for i in range(len(lines) - 1, max(0, len(lines) - 3) - 1, -1):
        l = trim(lines[i])
        if 4 <= len(l) <= cap and TELLS.search(l) and (HAS_NUM.search(l) or len(l) < 60):
            return _WS.sub(" ", l)
    return ""


DECOR = jre(r"^[=\-*_#~ ]{3,}|[=\-*_#~ ]{3,}$", "g")
_TRACE_LINE = jre(r"""^(?:File "|at \S+ \(|Traceback\b)""")


def outcome(c: CallInfo, cap: int) -> str:
    """How a run ended: the error line of a failure, and the closing lines that report an outcome."""
    if c.r_msg == -1:
        return ""
    whole = trim(unwrap_result(c.r_text))
    failed = ""
    if c.error:
        failed = error_line(whole)
        if not failed:
            code = stated_exit(c.r_text)
            failed = f"exit {code}" if code is not None else "failed"
    if not whole:
        return failed
    flat = _WS.sub(" ", _NL_SLASH.sub(" / ", whole))
    if len(flat) <= cap:
        return flat
    text = whole[len(whole) - 6000 :] if len(whole) > 6000 else whole
    closing: List[str] = []
    for raw in text.split("\n")[-8:]:
        l = trim(_WS.sub(" ", DECOR.sub("", raw)))
        if len(l) < 2 or len(l) > cap or l == failed or _TRACE_LINE.search(l):
            continue
        if TELLS.search(l) and (HAS_NUM.search(l) or len(l) < 12):
            closing.append(l)
    parts = [failed] + closing[-1:] if failed else closing[-2:]
    if not parts:
        last = text.split("\n")[-1]
        return one_line(trim(_WS.sub(" ", last)), cap)
    joined = " / ".join(parts)
    return joined if len(joined) <= cap else one_line(parts[0], cap)


TRIPLE = jre(r"""'''|\"\"\"""")
OPENS = jre(r"""^[A-Za-z_]\w*\s*=\s*[rbfu]?['"]""")
OPEN_QUOTE = jre(r"""^(?:[A-Za-z_]\w*\s*=\s*)?[rbfu]?(?:'''|\"\"\"|'|")\\?""")
CLOSE_QUOTE = jre(r"""(?:'''|\"\"\"|'|")[),;]*$""")
_UNESCAPE_Q = jre(r"""\\(["'])""", "g")
_PUNCT_ONLY = jre(r"^[{}()[\];,]+$")


def _core_of(l: str) -> str:
    return trim(CLOSE_QUOTE.sub("", OPEN_QUOTE.sub("", l, count=1), count=1))


def script_gist(code: str, cap: int) -> str:
    """The lines an edit script puts in. '' when the script has no old-then-new shape."""
    src = code[:30_000] if len(code) > 30_000 else code
    raw: List[str] = []
    for line in src.split("\n"):
        for piece in line.split("\\n"):
            raw.append(trim(piece))
    core = [_core_of(l) for l in raw]
    met: Set[str] = set()
    frm = -1
    to = -1
    for i, l in enumerate(core):
        if len(l) < 6:
            continue
        if l in met:
            if frm == -1:
                frm = i
            to = i
        else:
            met.add(l)
    if frm == -1:
        return ""
    start = frm
    for i in range(frm, max(0, frm - 60) - 1, -1):
        if TRIPLE.search(raw[i]) or OPENS.search(raw[i]):
            start = i
            break
    closes = TRIPLE if TRIPLE.search(raw[start]) else CLOSE_QUOTE
    end = to
    for i in range(max(to, start + 1), min(len(raw), to + 60)):
        if closes.search(raw[i]):
            end = i
            break
    before = set(core[:start])
    picked: List[str] = []
    used = 0
    more = 0
    for i in range(start, end + 1):
        if core[i] in before:
            continue
        shown = OPEN_QUOTE.sub("", raw[i], count=1) if i == start else raw[i]
        l = trim(_UNESCAPE_Q.sub(r"\1", CLOSE_QUOTE.sub("", shown, count=1) if i == end else shown))
        if len(l) < 3 or _PUNCT_ONLY.search(l):
            continue
        cost = len(l) + (3 if picked else 0)
        if used + cost > cap:
            more += 1
            continue
        picked.append(l)
        used += cost
    if not picked:
        return ""
    return " ⏎ ".join(picked) + (f" (+{more} lines)" if more > 0 else "")


PLUMBING = jre(
    r"""^(?:import\s|from\s+\S+\s+import\s|with\s+open\(|[\w.]+\s*=\s*open\(|[\w.]+\s*=\s*[\w.]+\.read(?:lines|_text)?\(\)|[\w.]+\.write(?:lines|_text)?\(|[\w.]+\.close\(\)|print\(|sys\.exit|exit\(|#)"""
)


def script_body(code: str) -> str:
    """An edit script without the lines that only open, read, write and report."""
    out: List[str] = []
    for line in (code[:30_000] if len(code) > 30_000 else code).split("\n"):
        l = trim(_WS.sub(" ", line))
        if l and not PLUMBING.search(l):
            out.append(l)
    return " ⏎ ".join(out)


def change_gist(input: Any, cap: int) -> str:
    """The first lines that an edit puts in and that were not there before."""
    if not is_obj(input):
        return ""
    added = ""
    old = ""
    for k in okeys(input):
        v = input[k]
        if not isinstance(v, str):
            continue
        ks = str(k)
        if not added and NEW_KEY.search(ks):
            added = v
        elif not old and OLD_KEY.search(ks):
            old = v
    if not added:
        return ""
    before = set(trim(l) for l in old[:20_000].split("\n")) if old else set()
    picked: List[str] = []
    used = 0
    more = 0
    first_left = ""
    src = added[:20_000] if len(added) > 20_000 else added
    start = 0
    n = len(src)
    while start < n:
        end = src.find("\n", start)
        if end == -1:
            end = n
        l = trim(src[start:end])
        start = end + 1
        if len(l) < 3 or l in before or _PUNCT_ONLY.search(l):
            continue
        if used + len(l) + 3 > cap:
            if more == 0:
                first_left = l
            more += 1
            continue
        picked.append(l)
        used += len(l) + 3
    if not picked:
        rest = f" (+{more - 1} lines)" if more > 1 else ""
        room = cap - len(rest) - 1
        return "" if not first_left or room < 20 else f"{first_left[:room]}…{rest}"
    return " ⏎ ".join(picked) + (f" (+{more} lines)" if more > 0 else "")


HEREDOC = jre(r"""<<-?\s*['"]?([A-Za-z_][A-Za-z0-9_]*)['"]?[^\n]*\n([\s\S]*?)\n\s*\1\b""", "g")
LONG_QUOTE = jre(r"""(?:-m|--message|--body|--title|--notes|-F\s+\w+=)\s*(?:"((?:[^"\\]|\\.){40,})"|'([^']{40,})')""", "g")
_ESC_NL = jre(r"\\n", "g")
_ESC_CH = jre(r"""\\(["'`$])""", "g")


def _is_prose(l: str) -> bool:
    n = len(l)
    if n < 30:
        return False
    letters = 0
    spaces = 0
    for ch in l:
        c = ord(ch)
        if 97 <= c <= 122 or 65 <= c <= 90:
            letters += 1
        elif c == 32:
            spaces += 1
    return spaces >= 4 and (letters + spaces) / n >= 0.8


def said_in(command: str) -> List[str]:
    """Prose the assistant wrote inside a shell command: a commit message, an issue body, a note."""
    if len(command) < 60:
        return []
    cmd = command[:12_000] if len(command) > 12_000 else command
    texts: List[str] = [m.group(2) for m in HEREDOC.finditer(cmd)]
    for m in LONG_QUOTE.finditer(cmd):
        g = m.group(1) if m.group(1) is not None else (m.group(2) if m.group(2) is not None else "")
        texts.append(_ESC_CH.sub(lambda mm: mm.group(1), _ESC_NL.sub("\n", g)))
    out: List[str] = []
    for t in texts:
        for p in pieces_of(t):
            if _is_prose(p.text):
                out.append(p.text)
    return out[:24]


MARK_LEN = 4


def head_cost(turn: int, text: str) -> int:
    """The opening line of a request is written ``[t12] USER: …``."""
    return len(text) + 10 + len(str(turn))


CMD_CAP = 180
GIST_CAP = 170


class CallLine:
    __slots__ = ("text", "ref", "shell", "edit", "look", "mutates", "described", "out", "said")

    def __init__(self) -> None:
        self.text = ""
        self.ref = ""
        self.shell = False
        self.edit = False
        self.look = False
        self.mutates = False
        self.described = False
        self.out = False
        self.said: List[str] = []


def todo_gist(lst: str) -> str:
    """A todo list as the steps under way and the count done."""
    items = lst.split("\n")
    done = sum(1 for l in items if l.startswith("[x]"))
    doing = [l for l in items if l.startswith("[>]")]
    if doing:
        return f"{' · '.join(doing)} ({done}/{len(items)} done)"
    if done == len(items):
        return f"all {len(items)} done"
    nxt = next((l for l in items if not l.startswith("[x]")), None)
    return f"{done}/{len(items)} done, next: {nxt}"


def call_line(c: CallInfo, base: Base, after: Set[str], with_result: bool) -> CallLine:
    """One tool call as one line: what was run or touched, and the telling part of what came back."""
    name = short_tool(c.name)
    cmd = input_command(c.name, c.input)
    op = op_of(c.name, c.input)
    line = CallLine()
    todo: Optional[str] = None
    if cmd is not None:
        line.shell = True
        line.mutates = MUTATES.search(cmd[:600] if len(cmd) > 600 else cmd) is not None
        s = f"$ {one_line(strip_cd(cmd, base), CMD_CAP)}"
        note = c.input.get("description") if is_obj(c.input) else None
        if isinstance(note, str) and 3 < len(note) <= 90:
            s += f"  # {trim(_WS.sub(' ', note))}"
            line.described = True
        line.said = said_in(cmd)
    else:
        named = input_paths(c.input)
        shown = [rel_to(p, base.root) for p in named[:2]]
        change = change_gist(c.input, GIST_CAP) if op in ("edit", "write") else ""
        todo = checklist_of(c.input) if not named else None
        extra = f" +{len(named) - 2}" if len(named) > 2 else ""
        if op in ("edit", "write") and (named or change):
            line.edit = True
            s = f"{op} {', '.join(shown)}{extra}" if shown else op
            if change:
                s += f": {change}"
        elif todo is not None:
            s = f"{name} {one_line(todo_gist(todo), CMD_CAP)}"
        else:
            line.look = op in ("read", "search")
            rest = _arg_gist(c.input, named, max(0, CMD_CAP - len(", ".join(shown)) - len(name) - 4))
            s = name
            if shown:
                s += f" {', '.join(shown)}{extra}"
            if rest:
                s += f" · {rest}" if shown else f" {rest}"
            if is_obj(c.input):
                for k in okeys(c.input):
                    if NOTE_KEY.search(str(k)):
                        line.described = True
    if c.error:
        s += f" ✗ {result_gist(c, after, GIST_CAP)}"
    elif with_result and not line.edit and todo is None:
        g = result_gist(c, after, GIST_CAP)
        if g:
            s += f" → {g}"
            line.out = True
    if c.r_msg != -1 and len(c.r_text) > 200:
        line.ref = f" [m{c.r_msg}.{c.r_block}]"
    line.text = s
    return line


def target_of(c: CallInfo) -> str:
    """What a call acts on. Two calls with the same target do the same thing."""
    cmd = input_command(c.name, c.input)
    if cmd is not None:
        return "c:" + (cmd[:200] if len(cmd) > 200 else cmd)
    op = op_of(c.name, c.input)
    ps = input_paths(c.input)
    if ps:
        return ("e:" if op in ("edit", "write") else "r:") + ps[0]
    return c.name + ":" + (c.text[:200] if len(c.text) > 200 else c.text)


def _size_of(t: Turn) -> int:
    n = 0
    for a in t.asks:
        n += len(a.text)
    for a in t.notes:
        n += len(a.text)
    for a in t.answer:
        n += len(a.text)
    for c in t.calls:
        n += len(c.text) + len(c.r_text)
    return n


def build_lines(turns: Sequence[Turn], base: Base, refs: bool = True) -> Lines:
    """Every line the digest may show, with its features. Work is bounded by how far back a turn is."""
    units: List[Unit] = []
    heads: List[int] = [-1] * len(turns)
    vocab: Dict[str, int] = {}
    first_prose: List[int] = []
    last_prose: List[int] = []
    last_ask: List[int] = []
    seen_in: List[int] = []
    word_weight: List[int] = []
    T = len(turns)

    def id_of(w: str) -> int:
        i = vocab.get(w)
        if i is None:
            i = len(vocab)
            vocab[w] = i
            first_prose.append(-1)
            last_prose.append(-1)
            last_ask.append(-1)
            seen_in.append(0)
            word_weight.append(2 if (HAS_NUM.search(w) or "_" in w or len(w) >= 10) else 1)
        return i

    dist = [0] * T
    acc = 0
    for i in range(T - 1, -1, -1):
        dist[i] = acc
        acc += _size_of(turns[i])

    def add(ti: int, group: str, msg: int, block: int, line: int, text: str, mark: int, x: List[float], prose: bool, ask: bool) -> Unit:
        words: List[int] = []
        for w in words_of(text):
            i = id_of(w)
            words.append(i)
            seen_in[i] += 1
            if prose:
                if first_prose[i] == -1:
                    first_prose[i] = ti
                last_prose[i] = ti
                if ask:
                    last_ask[i] = ti
        u = Unit(ti, turns[ti].n, group, msg, block, line, text, len(text) + mark + 1, x, words)
        units.append(u)
        return u

    def prose_lines(ti: int, group: str, notes: Sequence[Note], limit: int, said: bool) -> None:
        head_n = math.ceil(limit * 0.6)
        tail_n = math.floor(limit * 0.4)
        for ni, note in enumerate(notes):
            ps = pieces_of(note.text)
            total = len(ps)
            if len(ps) > limit:
                ps = ps[:head_n] + ps[len(ps) - tail_n :]
            np_ = len(ps)
            for k, p in enumerate(ps):
                x = _blank()
                at = k if k < head_n else total - (np_ - k)
                if at == 0:
                    x[F["first"]] = 1
                if at < 3:
                    x[F["early"]] = 1
                if at == total - 1 and total > 1:
                    x[F["last"]] = 1
                if total <= 3:
                    x[F["blockShort"]] = 1
                elif total > 30:
                    x[F["blockLong"]] = 1
                if said:
                    x[F["said"]] = 1
                _shape(x, p.text, p.label, p.intro)
                u = add(ti, group, note.msg, note.block, k, p.text, MARK_LEN, x, True, group == "ask")
                if group == "ask":
                    if ni == 0 and heads[ti] == -1 and (x[F["tag"]] == 0 or k == np_ - 1):
                        u.head = True
                        u.cost = head_cost(u.turn, u.text)
                        heads[ti] = len(units) - 1
                    elif ni > 0 and k == 0:
                        u.later = True
                        u.cost += 6

    last_done: Dict[str, CallInfo] = {}
    for ti in range(T):
        if dist[ti] > REACH_NEAR:
            continue
        for c in turns[ti].calls:
            last_done[target_of(c)] = c

    for ti in range(T):
        turn = turns[ti]
        d = dist[ti]
        near = d <= REACH_NEAR
        if not near and d > REACH_FAR and ti != 0:
            continue
        frm = len(units)
        prose_lines(ti, "ask", turn.asks, 400 if near else 6, False)
        if turn.unfinished:
            if near:
                prose_lines(ti, "note", turn.notes + turn.answer, 400, False)
        else:
            if near:
                prose_lines(ti, "note", turn.notes, 400, False)
            prose_lines(ti, "reply", turn.answer, 400 if near else 6, False)
        if near:
            texts = sorted(turn.notes + turn.answer, key=lambda a: (a.msg, a.block))
            nxt = 0
            after_msg = -2
            after: Set[str] = set()
            for c in turn.calls:
                edge = math.inf if c.r_msg == -1 else c.r_msg
                while nxt < len(texts) and texts[nxt].msg <= edge:
                    nxt += 1
                follow = texts[nxt] if nxt < len(texts) else None
                if follow is None:
                    after = set()
                elif follow.msg != after_msg:
                    after_msg = follow.msg
                    ft = follow.text[:1500] if len(follow.text) > 1500 else follow.text
                    after = set(words_of(ft, 200))
                l = call_line(c, base, after, True)
                x = _blank()
                if l.shell:
                    x[F["shell"]] = 1
                if l.edit:
                    x[F["edit"]] = 1
                if l.look:
                    x[F["look"]] = 1
                if c.error:
                    x[F["failed"]] = 1
                if l.out:
                    x[F["out"]] = 1
                if l.mutates:
                    x[F["mutates"]] = 1
                if l.described:
                    x[F["described"]] = 1
                if last_done.get(target_of(c)) is not c:
                    if l.shell:
                        x[F["rerun"]] = 1
                    elif l.edit:
                        x[F["reedit"]] = 1
                    else:
                        x[F["reread"]] = 1
                _shape(x, l.text + l.ref, False)
                add(ti, "call", c.msg, c.block, 0, l.text + l.ref if refs else l.text, MARK_LEN, x, False, False)
                ns = len(l.said)
                for k, said_text in enumerate(l.said):
                    sx = _blank()
                    sx[F["said"]] = 1
                    if k == 0:
                        sx[F["first"]] = 1
                    if k < 3:
                        sx[F["early"]] = 1
                    if ns <= 3:
                        sx[F["blockShort"]] = 1
                    _shape(sx, said_text, False)
                    add(ti, "note", c.msg, c.block, 1 + k, f"wrote: {said_text}", MARK_LEN, sx, True, False)
        age = min(1, d / REACH_NEAR)
        far = min(1, js_log2(d / REACH_NEAR) / 3) if d > REACH_NEAR else 0
        busy = min(1, len(turn.calls) / 20)
        turns_back = min(1, (T - 1 - ti) / 20)
        for i in range(frm, len(units)):
            x = units[i].x
            x[F["age"]] = age
            x[F["age2"]] = age * age
            x[F["far"]] = far
            x[F["turnsBack"]] = turns_back
            x[F["busy"]] = busy
            if ti == T - 1:
                x[F["newest"]] = 1
            if ti >= T - 3:
                x[F["recent"]] = 1
            if ti == 0:
                x[F["oldest"]] = 1

    i_fwd, i_fu, i_back, i_rare = F["fwd"], F["fwdUser"], F["back"], F["rare"]
    for u in units:
        n = len(u.words)
        if n == 0:
            continue
        fwd = fu = back = rare = 0
        ti = u.ti
        for i in u.words:
            if last_prose[i] > ti:
                fwd += 1
            if last_ask[i] > ti:
                fu += 1
            if first_prose[i] != -1 and first_prose[i] < ti:
                back += 1
            if seen_in[i] <= 1:
                rare += 1
        u.x[i_fwd] = fwd / n
        u.x[i_fu] = fu / n
        u.x[i_back] = back / n
        u.x[i_rare] = rare / n
    return Lines(units, heads, word_weight)

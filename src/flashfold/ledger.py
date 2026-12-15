"""Everything the digest lists besides the timeline: files, commands, web
addresses, errors, state and code names, gathered in one pass over the tool calls."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Pattern, Sequence, Tuple

from ._memo import memo
from ._js import OSet, is_obj, jre, okeys, stringify, trim
from .anchors import bare_files, basename, identifiers, paths as find_paths, raw_urls, url_key
from .normalize import unwrap_result
from .turns import Turn


class FileEntry:
    __slots__ = ("path", "read", "edit", "write", "search", "run", "last", "last_change", "said", "order", "symbols")

    def __init__(self, path: str) -> None:
        self.path = path
        self.read = 0
        self.edit = 0
        self.write = 0
        self.search = 0
        self.run = 0
        #: Turn it was last touched in.
        self.last = 0
        #: Turn it was last written or edited in; 0 when it was only read.
        self.last_change = 0
        #: Turn the person or the assistant last named it in their own words.
        self.said = 0
        #: Position of the last tool call that touched it.
        self.order = 0
        #: Names defined in the text written to it, with counts.
        self.symbols: Dict[str, int] = {}


class CommandEntry:
    __slots__ = ("head", "count", "failed", "last", "example")

    def __init__(self, head: str) -> None:
        self.head = head
        self.count = 0
        self.failed = 0
        self.last = 0
        self.example = ""


class DirEntry:
    __slots__ = ("dir", "count", "last")

    def __init__(self, d: str) -> None:
        self.dir = d
        self.count = 0
        self.last = 0


class WebEntry:
    __slots__ = ("url", "count", "last")

    def __init__(self, url: str) -> None:
        self.url = url
        self.count = 0
        self.last = 0


class ErrorEntry:
    __slots__ = ("turn", "msg", "block", "tool", "target", "line", "count", "resolved")

    def __init__(self, turn: int, msg: int, block: int, tool: str, target: str, line: str, count: int) -> None:
        self.turn = turn
        self.msg = msg
        self.block = block
        self.tool = tool
        self.target = target
        self.line = line
        self.count = count
        self.resolved = False


class StateEntry:
    __slots__ = ("tool", "turn", "msg", "block", "text", "later")

    def __init__(self, tool: str, turn: int, msg: int, block: int, text: str) -> None:
        self.tool = tool
        self.turn = turn
        self.msg = msg
        self.block = block
        self.text = text
        self.later = 0


class Ledger:
    __slots__ = ("files", "commands", "dirs", "web", "errors", "state", "terms", "last_turn")

    def __init__(self, files, commands, dirs, web, errors, state, terms, last_turn) -> None:  # type: ignore[no-untyped-def]
        self.files: List[FileEntry] = files
        self.commands: List[CommandEntry] = commands
        self.dirs: List[DirEntry] = dirs
        self.web: List[WebEntry] = web
        self.errors: List[ErrorEntry] = errors
        self.state: List[StateEntry] = state
        self.terms: List[str] = terms
        self.last_turn: int = last_turn


EDITOR_COMMANDS = {"view": "read", "create": "write", "str_replace": "edit", "insert": "edit", "undo_edit": "edit"}

_OP_EDIT = jre(r"edit|replace|patch|apply|insert|modify")
_OP_WRITE = jre(r"write|create|save")
_OP_READ = jre(r"read|view|open|cat\b|fetch|show|load")
_OP_SEARCH = jre(r"grep|glob|search|find|list|(?:^|_)ls(?:$|_)")
_OP_RUN = jre(r"bash|shell|exec|terminal|run|command|powershell|script|python")


def op_of(name: str, input: Any) -> str:
    """What a tool call does to the files it names, judged from the tool name."""
    if is_obj(input) and isinstance(input.get("command"), str) and isinstance(input.get("path"), str):
        o = EDITOR_COMMANDS.get(input["command"])
        if o is not None:
            return o
    n = name.lower()
    if _OP_EDIT.search(n):
        return "edit"
    if _OP_WRITE.search(n):
        return "write"
    if _OP_READ.search(n):
        return "read"
    if _OP_SEARCH.search(n):
        return "search"
    if _OP_RUN.search(n):
        return "run"
    return "other"


PATH_KEY = jre(
    r"^(?:file_?path|path|paths|file|files|filename|file_?name|notebook_path|target_file|relative_path|absolute_path|old_path|new_path|destination|dest|dir|directory|cwd|folder)$",
    "i",
)
_CTRL_WS = jre(r"[\n\r\t]")
_SCHEMEISH = jre(r"^[a-z]+:\/\/", "i")
_EXT_END = jre(r"\.[A-Za-z0-9]{1,8}$")


def _looks_like_path(s: str) -> bool:
    if len(s) < 2 or len(s) > 400:
        return False
    if _CTRL_WS.search(s) or _SCHEMEISH.search(s):
        return False
    return "/" in s or _EXT_END.search(s) is not None


def input_paths(input: Any) -> List[str]:
    """File paths a tool call names in its input."""
    out: List[str] = []

    def walk(v: Any, depth: int) -> None:
        if not is_obj(v):
            return
        for k in okeys(v):
            x = v[k]
            ks = str(k)
            if isinstance(x, str):
                if PATH_KEY.search(ks) and _looks_like_path(x):
                    out.append(x)
            elif isinstance(x, list):
                for y in x:
                    if isinstance(y, str):
                        if PATH_KEY.search(ks) and _looks_like_path(y):
                            out.append(y)
                    elif depth < 2:
                        walk(y, depth + 1)
            elif depth < 2:
                walk(x, depth + 1)

    walk(input, 0)
    return out


COMMAND_KEY = jre(r"^(?:command|cmd|script|shell_command|bash_command)$", "i")
CD_RE = jre(r"""^\s*cd\s+(?:"([^"]+)"|'([^']+)'|([^\s;&|]+))\s*(?:&&|;)""")
_SHELLY = jre(r"bash|shell|exec|terminal", "i")


def input_command(name: str, input: Any) -> Optional[str]:
    """The shell command a tool call runs, when it runs one."""
    if isinstance(input, str):
        return input if _SHELLY.search(name) else None
    if not is_obj(input):
        return None
    for k in okeys(input):
        v = input[k]
        if not isinstance(v, str) or not COMMAND_KEY.search(str(k)):
            continue
        if isinstance(input.get("path"), str) and v in EDITOR_COMMANDS:
            return None
        return v
    return None


PREFIX = jre(
    r"""^(?:cd\s+(?:"[^"]*"|'[^']*'|\S+)\s*(?:&&|;)\s*|export\s+[A-Za-z_][A-Za-z0-9_]*=(?:"[^"]*"|'[^']*'|[^\s;&]*)\s*(?:&&|;)\s*|source\s+\S+\s*(?:&&|;)\s*|set\s+-[a-z]+\s*(?:&&|;)?\s*|[A-Za-z_][A-Za-z0-9_]*=(?:"[^"]*"|'[^']*'|\S*)\s+|sudo\s+|time\s+|nohup\s+)"""
)
INTERPRETER = jre(
    r"^(?:python[\d.]*|node|bun|deno|ruby|perl|php|bash|sh|zsh|npx|bunx|tsx|ts-node|uv|pipx|go|cargo|make|just)$"
)
_WS_SPLIT = jre(r"\s+")
_SECOND = jre(r"^[A-Za-z][\w:.\-/]*$")
_RUNLIKE = jre(r"^(?:run|exec|x|compose)$")
_THIRD = jre(r"^[A-Za-z][\w:.\-]*$")


def command_head(cmd: str) -> str:
    """The program and subcommand of a shell command: ``git commit``, ``npm run build``, ``python train.py``."""
    s = trim(cmd)
    for _ in range(8):
        m = PREFIX.search(s)
        if m is None:
            break
        s = s[len(m.group(0)) :]
    nl = s.find("\n")
    line = s if nl == -1 else s[:nl]
    toks = [t for t in _WS_SPLIT.split(line) if t]
    if not toks:
        return ""
    out = [basename(toks[0])]
    if len(toks) > 1 and _SECOND.search(toks[1]):
        second = toks[1]
        plain = "/" not in second and "." not in second
        if plain:
            out.append(second)
            if _RUNLIKE.search(second) and len(toks) > 2 and _THIRD.search(toks[2]):
                out.append(toks[2])
        elif INTERPRETER.search(out[0]):
            out.append(basename(second))
    return " ".join(out)[:60]


ERROR_WORD = jre(
    r"error|exception|failed|failure|fatal|denied|not found|no such|cannot|can't|unable|invalid|panic|refused|timed? ?out|unexpected|undefined|traceback",
    "i",
)
BANNER = jre(r"^([=\-_*#~+])\1{2,}\s.*\s\1{3,}$")
_EXIT_LINE = jre(r"^exit code\b", "i")
_TB_LINE = jre(r"^traceback", "i")
_MULTI_WS = jre(r"\s{2,}", "g")


def error_line(raw: str) -> str:
    """The most telling line of a failed tool result."""
    text = unwrap_result(raw)
    head = text[:20000] if len(text) > 20000 else text
    lines = head.split("\n")
    first = ""
    best = ""
    banner = ""
    traceback = "Traceback (most recent call last)" in head
    for raw_l in lines:
        l = trim(raw_l)
        if not l:
            continue
        if not first and not _EXIT_LINE.search(l):
            first = l
        if ERROR_WORD.search(l) and not _EXIT_LINE.search(l) and not _TB_LINE.search(l):
            if BANNER.search(l):
                if not banner:
                    banner = l
                continue
            best = l
            if not traceback:
                break
    pick = _MULTI_WS.sub(" ", best or banner or first or trim(lines[0] if lines else ""))
    return pick[:217] + "..." if len(pick) > 220 else pick


BODY_KEY = jre(
    r"^(?:new_string|new_str|content|contents|file_text|insert_text|new_content|new_source|patch|diff|code|body|replacement)$",
    "i",
)
DEF_RE = jre(
    r"\b(?:function\*?|class|interface|type|enum|def|struct|trait|impl|fn|func|const|let|var|module|namespace)\s+([A-Za-z_$][\w$]{2,})",
    "g",
)
NOT_A_NAME = frozenset(
    "function class return true false null undefined string number boolean this self none async await static "
    "public private default export import new for the and not any void object unknown never from".split()
)


def input_strings(input: Any) -> List[str]:
    """Every string a tool was called with (values only), each capped so one huge input cannot dominate."""
    out: List[str] = []

    def walk(v: Any, depth: int) -> None:
        if isinstance(v, str):
            if v:
                out.append(v[:40000] if len(v) > 40000 else v)
        elif depth < 4:
            if isinstance(v, list):
                for x in v:
                    walk(x, depth + 1)
            elif is_obj(v):
                for k in okeys(v):
                    walk(v[k], depth + 1)

    walk(input, 0)
    return out


QUOTED_PATH = jre(r"""["']((?:~|\.{1,2})?\/[^"'\n]{1,300})["']""", "g")
HAS_EXT = jre(r"\.[A-Za-z0-9]{1,8}$")
CMD_PATH = jre(
    r"(?<![\w$*?{}()[\]@.+\-/~:])(?:(?:~|\.{1,2})?(?:\/[\w@.+\-()[\]]+)+|[\w@.+\-]+(?:\/[\w@.+\-()[\]]+)+)(?![\w$*?{/])",
    "g",
)
_GLOBBY = jre(r"[*?$`{]")
_TRAIL_PUNCT = jre(r"[.,;:]+$")
_AT_FILE = jre(r"^@(?=[\w./~])")
_HAS_LETTER = jre(r"[A-Za-z]")


def command_paths(command: str) -> List[str]:
    """Files a shell command names. Only names with an extension count."""
    cmd = command[:4000] if len(command) > 4000 else command
    out = OSet()
    for m in QUOTED_PATH.finditer(cmd):
        p = m.group(1)
        if HAS_EXT.search(p) and not _GLOBBY.search(p):
            out.add(p)
    rest = QUOTED_PATH.sub(" ", cmd)
    for m in CMD_PATH.finditer(rest):
        p = _AT_FILE.sub("", _TRAIL_PUNCT.sub("", m.group(0), count=1), count=1)
        b = basename(p)
        if HAS_EXT.search(b) and _HAS_LETTER.search(b) and not p.startswith("/dev/"):
            out.add(p)
    for b in bare_files(rest):
        dup = False
        for p in out:
            if p == b or p.endswith("/" + b):
                dup = True
        if not dup:
            out.add(b)
    return list(out)[:8]


SCRATCH = jre(r"^(?:\/tmp\/|\/var\/tmp\/|\/private\/tmp\/|\/private\/var\/folders\/|\/var\/folders\/|\/dev\/)")


def is_scratch(path: str) -> bool:
    """Throwaway places: a change there is not a change to the work."""
    return SCRATCH.search(path) is not None


class ShellChange:
    """One file a shell command changes. ``path`` is ``*`` when it acts on the whole working tree."""

    __slots__ = ("path", "op", "code")

    def __init__(self, path: str, op: str, code: Optional[str] = None) -> None:
        self.path = path
        self.op = op
        self.code = code

    def __repr__(self) -> str:  # pragma: no cover
        return f"ShellChange({self.path!r}, {self.op!r})"


class ShellEffect:
    __slots__ = ("changes", "ran")

    def __init__(self, changes: List[ShellChange], ran: bool) -> None:
        self.changes = changes
        self.ran = ran


REDIR = "\u0001"


def _at(s: str, i: int) -> str:
    return s[i] if 0 <= i < len(s) else ""


def simple_commands(shell: str) -> List[List[str]]:
    """A shell text as its simple commands, each a list of words. Quotes group; nothing is expanded."""
    cmds: List[List[str]] = []
    words: List[str] = []
    cur: List[str] = []
    has = False
    quote = ""
    n = len(shell)
    i = 0

    def end_word() -> None:
        nonlocal has
        if has:
            words.append("".join(cur))
        cur.clear()
        has = False

    def end_cmd() -> None:
        nonlocal words
        end_word()
        if words:
            cmds.append(words)
        words = []

    while i < n:
        ch = shell[i]
        if quote:
            if ch == quote:
                quote = ""
            elif ch == "\\" and quote == '"' and i + 1 < n:
                i += 1
                cur.append(shell[i])
            else:
                cur.append(ch)
            i += 1
            continue
        if ch == '"' or ch == "'":
            quote = ch
            has = True
        elif ch == "\\" and i + 1 < n:
            i += 1
            if shell[i] != "\n":
                cur.append(shell[i])
                has = True
        elif ch == " " or ch == "\t":
            end_word()
        elif ch in "\n;()":
            end_cmd()
        elif ch == "&":
            if _at(shell, i + 1) == ">":
                i += 1
                continue
            if _at(shell, i + 1) == "&":
                i += 1
            end_cmd()
        elif ch == "|":
            if _at(shell, i + 1) in ("|", "&") and i + 1 < n:
                i += 1
            end_cmd()
        elif ch == ">" or ch == "<":
            if has and cur and "".join(cur).isascii() and "".join(cur).isdigit():
                cur.clear()
                has = False
            else:
                end_word()
            op = ch
            if _at(shell, i + 1) == ch:
                op += ch
                i += 1
            if _at(shell, i + 1) == "&":
                i += 1
                while i + 1 < n and shell[i + 1] in "0123456789-":
                    i += 1
            else:
                words.append(REDIR + op)
        else:
            cur.append(ch)
            has = True
        i += 1
    end_cmd()
    return cmds


HEREDOC_ALL = jre(r"""<<-?[ \t]*(['"]?)([A-Za-z_][A-Za-z0-9_]*)\1([^\n]*)\n([\s\S]*?)\n[ \t]*\2(?![A-Za-z0-9_])""", "g")
INLINE_CODE = jre(
    r"""(?:^|[\s;&|(])(?:python[\d.]*|node|bun|deno|ruby|perl|php)\b[^\n;&|]*?\s-(?:c|e)\s+(?:"((?:[^"\\]|\\[\s\S])*)"|'([^']*)')""",
    "g",
)
CODE_WRITE = jre(
    r"""\bopen\(\s*([^,()\n]+?)\s*,\s*(?:mode\s*=\s*)?["'][wax]|((?:Path|PurePath)\(\s*[^()\n]+?\s*\)|[A-Za-z_][\w.]*)\.write_(?:text|bytes)\(|\b(?:writeFileSync|writeFile|appendFileSync)\(\s*([^,()\n]+?)\s*,|\bFile\.write\(\s*([^,()\n]+?)\s*,|\bfile_put_contents\(\s*([^,()\n]+?)\s*,""",
    "g",
)
QUOTED = jre(r"""^[rbfu]?(["'`])([^"'`\n{}]+)\1$""")
_WRAPPED = jre(r"^(?:Path|PurePath)\(\s*(.+?)\s*\)$")
_IDENT = jre(r"^[A-Za-z_]\w*$")


def _literal_path(expr: str, code: str) -> Optional[str]:
    """The file a script expression names: a quoted path, ``Path('…')``, or a variable set to one."""
    e = trim(expr)
    w = _WRAPPED.search(e)
    if w is not None:
        e = w.group(1)
    q = QUOTED.search(e)
    if q is not None:
        return q.group(2)
    if not _IDENT.search(e):
        return None
    st = jre(r"""(?:^|[\n;])\s*""" + e + r"""\s*=\s*(?:(?:Path|PurePath)\(\s*)?[rbfu]?(["'`])([^"'`\n{}]+)\1""").search(code)
    return st.group(2) if st is not None else None


def without_heredocs(command: str) -> str:
    """A command with the text of its heredocs left out: ``cat > a.py << 'EOF' …(12 lines)``."""

    def rep(m: "re.Match[str]") -> str:
        q, tag, rest, body = m.group(1), m.group(2), m.group(3), m.group(4)
        n = len(body.split("\n"))
        return f"<< {q}{tag}{q}{rest} …({n} line{'' if n == 1 else 's'})"

    return HEREDOC_ALL.sub(rep, command)


LOOKS = jre(
    r"^(?:cat|bat|sed|gsed|grep|egrep|fgrep|rg|ag|ack|ls|ll|find|fd|head|tail|nl|wc|awk|gawk|cut|sort|uniq|tr|tree|which|whereis|type|pwd|echo|printf|file|stat|diff|cmp|less|more|true|false|cd|pushd|popd|export|source|\.|set|unset|test|\[|xargs|tee|basename|dirname|realpath|readlink|date|printenv|whoami|hostname|uname|du|df|id|sleep|wait|read|column|jq|yq|xxd|hexdump|strings|md5sum|sha256sum|shasum|man|history|alias|ps|lsof)$"
)
NOT_A_RUN = jre(r"^(?:rm|rmdir|mv|cp|mkdir|touch|chmod|chown|ln|patch|git|gh|kill|pkill|killall|tar|unzip|zip|gzip|gunzip|wget)$")
INSTALLER = jre(r"^(?:pip[\d.]*|npm|pnpm|yarn|bun|uv|poetry|conda|mamba|apt|apt-get|brew|gem|bundle|composer|cargo|go)$")
INSTALLS = jre(
    r"^(?:install|i|add|remove|rm|uninstall|ci|sync|update|upgrade|get|link|unlink|publish|init|login|logout|config|cache|pip|mod)$"
)
WRAPPER = jre(r"^(?:sudo|time|nohup|command|env|exec|timeout|nice|stdbuf)$")
_ASSIGN = jre(r"^[A-Za-z_][A-Za-z0-9_]*=")
_TRAIL_SEMI = jre(r"[,;]+$")
_BAD_PATH = jre(r"[$`*?&<>|]")
_FLAG = jre(r"^-[A-Za-z]")
_FLAG_I = jre(r"^-[A-Za-z]*i")
_FLAG_EF = jre(r"^-[A-Za-z]*[ef]$")
_GIT_APPLY = jre(r"^(?:apply|am|cherry-pick|revert|merge|rebase|pull)$")
_PY = jre(r"^python[\d.]*$")
_PIP = jre(r"^pip[\d.]*$")


@memo
def shell_effect(command: str) -> ShellEffect:
    """What a shell command does besides print: the files it changes, and whether it runs a program."""
    changes: List[ShellChange] = []
    if len(command) < 2:
        return ShellEffect(changes, False)
    cmd = command[:20000] if len(command) > 20000 else command
    seen = set()

    def add(path: str, op: str, code: Optional[str] = None) -> None:
        p = _TRAIL_SEMI.sub("", trim(path), count=1)
        k = "*" + op if p == "*" else p
        if not p or p == "-" or p == "/dev/null" or k in seen:
            return
        if p != "*" and _BAD_PATH.search(p):
            return
        seen.add(k)
        changes.append(ShellChange(p, op, code))

    codes: List[str] = []

    def take(m: "re.Match[str]") -> str:
        codes.append(m.group(4))
        return f" {m.group(3)}\n"

    shell = HEREDOC_ALL.sub(take, cmd)
    for m in INLINE_CODE.finditer(shell):
        g = m.group(1) if m.group(1) is not None else m.group(2)
        codes.append(g if g is not None else "")
    for code in codes:
        if len(code) < 8:
            continue
        for m in CODE_WRITE.finditer(code):
            expr = ""
            for gi in range(1, 6):
                if m.group(gi) is not None:
                    expr = m.group(gi)
                    break
            expr = trim(expr)
            p = _literal_path(expr, code)
            if p is None:
                continue
            twice = code.find(p) != code.rfind(p)
            if not twice and _IDENT.search(expr):
                twice = len(jre(r"\b" + expr + r"\b", "g").findall(code)) >= 3
            add(p, "edit" if twice else "write", code)

    ran = False
    for words in simple_commands(shell):
        redirs: List[Tuple[str, bool]] = []
        plain: List[str] = []
        k = 0
        while k < len(words):
            w = words[k]
            if w[:1] != "\x01":
                plain.append(w)
            else:
                k += 1
                target = words[k] if k < len(words) else None
                if target is not None and w != REDIR + "<" and w != REDIR + "<<":
                    redirs.append((target, w == REDIR + ">>"))
            k += 1
        s = 0
        while s < len(plain) and (_ASSIGN.search(plain[s]) or WRAPPER.search(plain[s])):
            s += 1
        prog = basename(plain[s]) if s < len(plain) else ""
        args = plain[s + 1 :]
        authored = prog in ("cat", "echo", "printf")
        for target, append in redirs:
            add(target, ("edit" if append else "write") if authored else "capture")
        if not prog:
            continue

        if prog in ("sed", "gsed", "perl"):
            in_place = False
            script = prog == "perl"
            files: List[str] = []
            k = 0
            while k < len(args):
                a = args[k]
                if a == "--in-place" or a.startswith("--in-place="):
                    in_place = True
                elif a == "--expression" or a == "--file":
                    script = True
                    k += 1
                elif _FLAG.search(a):
                    if _FLAG_I.search(a):
                        in_place = True
                        if prog != "perl" and k + 1 < len(args) and args[k + 1] == "":
                            k += 1
                    if _FLAG_EF.search(a):
                        script = True
                        k += 1
                elif not a.startswith("--"):
                    files.append(a)
                k += 1
            if in_place:
                if not script and files:
                    files.pop(0)
                for f in files:
                    add(f, "edit")
        elif prog == "git":
            k = 0
            while k < len(args) and args[k].startswith("-"):
                k += 2 if args[k] in ("-C", "-c") else 1
            sub = args[k] if k < len(args) else ""
            rest = args[k + 1 :]
            if sub in ("checkout", "restore"):
                dd = rest.index("--") if "--" in rest else -1
                named = [a for a in (rest[dd + 1 :] if dd != -1 else rest) if not a.startswith("-")]
                for f in named:
                    if f == ".":
                        add("*", "revert")
                    elif dd != -1 or "/" in f or HAS_EXT.search(f):
                        add(f, "revert")
            elif sub == "stash":
                what = rest[0] if rest else None
                if what is None or what in ("push", "save") or what.startswith("-"):
                    add("*", "revert")
                elif what in ("pop", "apply"):
                    add("*", "restore")
            elif sub == "reset" and "--hard" in rest:
                add("*", "revert")
            elif sub == "clean":
                add("*", "remove")
            elif _GIT_APPLY.search(sub):
                add("*", "edit")
            elif sub == "rm":
                for f in rest:
                    if not f.startswith("-"):
                        add(f, "remove")
        elif prog == "patch":
            add("*", "edit")
        elif prog == "rm":
            for f in args:
                if not f.startswith("-"):
                    add(f, "remove")
        elif prog in ("mv", "cp"):
            named = [a for a in args if not a.startswith("-")]
            if len(named) >= 2:
                if prog == "mv":
                    for f in named[:-1]:
                        add(f, "remove")
                add(named[-1], "write")

        if LOOKS.search(prog) or NOT_A_RUN.search(prog):
            continue
        if INSTALLER.search(prog) and INSTALLS.search(args[0] if args else ""):
            continue
        if _PY.search(prog) and args[:1] == ["-m"] and _PIP.search(args[1] if len(args) > 1 else ""):
            continue
        ran = True
    return ShellEffect(changes, ran)


def _defined_names(input: Any, into: Dict[str, int]) -> None:
    if not is_obj(input):
        return
    for k in okeys(input):
        v = input[k]
        if not isinstance(v, str) or not BODY_KEY.search(str(k)):
            continue
        body = v[:60000] if len(v) > 60000 else v
        for m in DEF_RE.finditer(body):
            name = m.group(1)
            if name.lower() not in NOT_A_NAME:
                into[name] = into.get(name, 0) + 1


STATUS_KEY = jre(r"^(?:status|state|done|completed|checked)$", "i")
LABEL_KEY = jre(r"^(?:content|title|text|task|description|subject|name|step|item|label)$", "i")
_DONE = jre(r"^(?:completed|complete|done|finished|closed)$")
_DOING = jre(r"progress|active|doing|started|current")
_WS_RUN = jre(r"\s+", "g")
_NOVAL = object()


def _checklist(items: List[Any]) -> Optional[str]:
    lines: List[str] = []
    for it in items:
        if not is_obj(it):
            return None
        label: Optional[str] = None
        status: Any = _NOVAL
        for k in okeys(it):
            v = it[k]
            if label is None and isinstance(v, str) and LABEL_KEY.search(str(k)):
                label = v
            elif status is _NOVAL and STATUS_KEY.search(str(k)):
                status = v
        if label is None:
            return None
        s = status.lower() if isinstance(status, str) else ("done" if status is True else "")
        box = "[x]" if _DONE.search(s) else ("[>]" if _DOING.search(s) else "[ ]")
        lines.append(f"{box} {trim(_WS_RUN.sub(' ', label))}")
    return "\n".join(lines) if lines else None


def checklist_of(input: Any) -> Optional[str]:
    """The todo list a tool call's input holds, one item a line, when every item has a status."""
    if not is_obj(input):
        return None
    for k in okeys(input):
        v = input[k]
        if not isinstance(v, list) or not v:
            continue
        if not all(is_obj(it) and any(STATUS_KEY.search(str(x)) for x in okeys(it)) for it in v):
            continue
        c = _checklist(v)
        if c is not None:
            return c
    return None


def state_text(input: Any) -> Tuple[str, bool]:
    """Render a state tool's input: a checklist, or the plan text. Returns (text, full)."""
    if isinstance(input, str):
        return input, len(input) >= 80
    if not is_obj(input):
        return "", False
    longest = ""
    for k in okeys(input):
        v = input[k]
        if isinstance(v, list) and v:
            c = _checklist(v)
            if c is not None:
                return c, True
        elif isinstance(v, str) and len(v) > len(longest):
            longest = v
    if len(longest) >= 80:
        return longest, True
    try:
        js = stringify(input) or ""
    except (RecursionError, ValueError, TypeError):
        js = ""
    return js, False


def recency(turn: int, last_turn: int, half_life: float) -> float:
    """Weight that falls from 1 for the newest turn towards 0 for old ones."""
    return 1 / (1 + max(0, last_turn - turn) / half_life)


def _fold(into: FileEntry, f: FileEntry) -> None:
    into.read += f.read
    into.edit += f.edit
    into.write += f.write
    into.search += f.search
    into.run += f.run
    if f.last > into.last:
        into.last = f.last
    if f.last_change > into.last_change:
        into.last_change = f.last_change
    if f.said > into.said:
        into.said = f.said
    if f.order > into.order:
        into.order = f.order
    for k, v in f.symbols.items():
        into.symbols[k] = into.symbols.get(k, 0) + v


_HOME = jre(r"^\/(?:Users|home)\/[^/]+\/")
_DOTS = jre(r"^(?:\.{1,2}\/)+")
_DOT = jre(r"^(?:\.\/)+")


def merge_spellings(files: List[FileEntry]) -> List[FileEntry]:
    """Fold together the spellings of one file (absolute, ``~/``, ``./``, relative)."""
    homes: Dict[str, int] = {}
    for f in files:
        m = _HOME.search(f.path)
        if m is not None:
            homes[m.group(0)] = homes.get(m.group(0), 0) + 1
    home = ""
    most = 0
    for h, c in homes.items():
        if c > most or (c == most and h < home):
            home = h
            most = c

    by_path: Dict[str, FileEntry] = {}
    abs_by_base: Dict[str, List[FileEntry]] = {}
    relative: List[FileEntry] = []
    for f in files:
        p = f.path
        if p.startswith("~/") and home:
            p = home + p[2:]
        if not p.startswith("/") and not p.startswith("~"):
            relative.append(f)
            continue
        known = by_path.get(p)
        if known is not None:
            _fold(known, f)
            continue
        f.path = p
        by_path[p] = f
        abs_by_base.setdefault(basename(p), []).append(f)
    for f in relative:
        rel = _DOTS.sub("", f.path, count=1)
        lst = abs_by_base.get(basename(rel))
        match: Optional[FileEntry] = None
        matches = 0
        if lst is not None:
            for g in lst:
                if g.path.endswith("/" + rel):
                    match = g
                    matches += 1
        if matches == 1 and match is not None:
            _fold(match, f)
            continue
        spelled = _DOT.sub("", f.path, count=1)
        known = by_path.get(spelled)
        if known is not None:
            _fold(known, f)
        else:
            f.path = spelled
            by_path[spelled] = f
    return list(by_path.values())


_DIR_BAD = jre(r"[$*`]")
_DIGITS = jre(r"\d+", "g")


def build_ledger(turns: Sequence[Turn], state_tools: Pattern[str]) -> Ledger:
    """Everything the digest lists besides the timeline, gathered in one pass over the tool calls."""
    files: Dict[str, FileEntry] = {}
    commands: Dict[str, CommandEntry] = {}
    dirs: Dict[str, DirEntry] = {}
    web: Dict[str, WebEntry] = {}
    errors: Dict[str, ErrorEntry] = {}
    error_order: Dict[str, int] = {}
    ok_targets: Dict[str, int] = {}
    state: Dict[str, StateEntry] = {}
    term_score: Dict[str, float] = {}
    last_turn = turns[-1].n if turns else 0
    order = 0
    by_base: Dict[str, List[FileEntry]] = {}

    def same_file(named: str, full: str) -> bool:
        if "/" not in named:
            return True
        rel = _DOT.sub("", named, count=1)
        return full == named or full == rel or full.endswith("/" + rel)

    def touch(path: str) -> FileEntry:
        f = files.get(path)
        if f is None:
            f = FileEntry(path)
            files[path] = f
            by_base.setdefault(basename(path), []).append(f)
        f.order = order
        return f

    def say(named: str, turn: int) -> None:
        lst = by_base.get(basename(named))
        if lst is None:
            return
        pick: Optional[FileEntry] = None
        for f in lst:
            if same_file(named, f.path) and (pick is None or f.order > pick.order):
                pick = f
        if pick is not None:
            pick.said = turn

    def dir_of(d: str, turn: int) -> None:
        if len(d) < 2 or len(d) > 300 or _DIR_BAD.search(d):
            return
        d = d[:-1] if len(d) > 1 and d.endswith("/") else d
        e = dirs.get(d)
        if e is None:
            e = dirs[d] = DirEntry(d)
        e.count += 1
        e.last = turn

    def web_of(raw: str, turn: int, counts: bool) -> None:
        key = url_key(raw)
        if not key:
            return
        w = web.get(key)
        if w is None:
            w = web[key] = WebEntry(raw)
        if counts:
            w.count += 1
        w.last = turn
        if len(raw) < len(w.url):
            w.url = raw

    for turn in turns:
        seen = OSet()
        prose = turn.asks + turn.notes + turn.answer
        for a in prose:
            identifiers(a.text, seen)

        for call in turn.calls:
            order += 1
            op = op_of(call.name, call.input)
            named = input_paths(call.input)
            command = input_command(call.name, call.input)
            todo = checklist_of(call.input)
            if todo is not None:
                identifiers(todo, seen)
            else:
                for v in input_strings(call.input):
                    identifiers(v, seen)

            for p in named:
                f = touch(p)
                if op == "edit":
                    f.edit += 1
                elif op == "write":
                    f.write += 1
                elif op == "search":
                    f.search += 1
                elif op == "run":
                    f.run += 1
                else:
                    f.read += 1
                f.last = turn.n
                if op in ("edit", "write"):
                    f.last_change = turn.n
                    _defined_names(call.input, f.symbols)

            if is_obj(call.input):
                cwd = None
                for key in ("cwd", "workdir", "working_directory"):
                    v = call.input.get(key)
                    if v is not None:
                        cwd = v
                        break
                if isinstance(cwd, str):
                    dir_of(cwd, turn.n)
            if command is not None:
                cd = CD_RE.search(command)
                if cd is not None:
                    dir_of(next((g for g in cd.groups() if g is not None), ""), turn.n)
                head = command_head(command)
                if head:
                    c = commands.get(head)
                    if c is None:
                        c = commands[head] = CommandEntry(head)
                    c.count += 1
                    if call.error:
                        c.failed += 1
                    c.last = turn.n
                    c.example = command
                changed: Dict[str, str] = {}
                for ch in shell_effect(command).changes:
                    if ch.path != "*":
                        changed[ch.path] = ch.op
                for p in command_paths(command):
                    if p in changed:
                        continue
                    f = touch(p)
                    f.run += 1
                    f.last = turn.n
                for p, how in changed.items():
                    f = touch(p)
                    if how == "remove":
                        f.run += 1
                    elif how in ("write", "capture"):
                        f.write += 1
                    else:
                        f.edit += 1
                    f.last = turn.n
                    if how != "remove":
                        f.last_change = turn.n

            if "://" in call.text:
                for v in input_strings(call.input):
                    for u in raw_urls(v):
                        web_of(u, turn.n, True)

            target = named[0] if named else (command_head(command) if command is not None else "")
            key = call.name + "\u0000" + target
            line = error_line(call.r_text) if call.error else ""
            if call.error and line:
                ekey = call.name + "\u0000" + _DIGITS.sub("#", line)
                prev = errors.pop(ekey, None)
                errors[ekey] = ErrorEntry(
                    turn.n, call.r_msg, call.r_block, call.name, target, line, (prev.count if prev else 0) + 1
                )
                error_order[ekey] = order
            elif call.r_msg != -1:
                ok_targets[key] = order

            if state_tools.search(call.name):
                text, full = state_text(call.input)
                prev_s = state.get(call.name)
                if full:
                    state.pop(call.name, None)
                    state[call.name] = StateEntry(call.name, turn.n, call.msg, call.block, text)
                elif prev_s is not None:
                    prev_s.later += 1

        for a in prose:
            t = a.text[:20000] if len(a.text) > 20000 else a.text
            if "." not in t:
                continue
            for p in find_paths(t):
                say(p, turn.n)
            for b in bare_files(t):
                say(b, turn.n)
            for u in raw_urls(t):
                web_of(u, turn.n, False)

        w = recency(turn.n, last_turn, 6)
        for ident in seen:
            term_score[ident] = term_score.get(ident, 0) + w

    error_list: List[ErrorEntry] = []
    for ekey, e in errors.items():
        at = error_order.get(ekey, 0)
        ok = ok_targets.get(e.tool + "\u0000" + e.target)
        e.resolved = ok is not None and ok > at
        error_list.append(e)
    error_list.sort(key=lambda e: (e.resolved, -e.turn, -e.msg))

    term_list = sorted(term_score.items(), key=lambda t: (-t[1], t[0]))
    file_list = merge_spellings(list(files.values()))
    command_list = sorted(commands.values(), key=lambda c: (-c.last, -c.count, c.head))
    web_list = sorted(web.values(), key=lambda w: (-w.last, -w.count, w.url))
    state_list = sorted(state.values(), key=lambda s: (-s.turn, -s.msg))
    dir_list = sorted(dirs.values(), key=lambda d: (-d.count, -d.last, d.dir))

    return Ledger(file_list, command_list, dir_list, web_list, error_list, state_list, [t[0] for t in term_list], last_turn)

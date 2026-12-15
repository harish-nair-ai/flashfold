"""Anchors are the concrete names a conversation hangs on: file paths, code
identifiers, URLs. They are found by pattern, with no model."""

from __future__ import annotations

from typing import Optional

from ._js import OSet, jre
from ._memo import memo

WORD = jre(r"[A-Za-z_$][A-Za-z0-9_$]{3,}", "g")


@memo
def is_code_like(w: str) -> bool:
    """True for tokens that look like code rather than prose: snake_case,
    camelCase, PascalCase with two humps, SCREAMING_SNAKE."""
    n = len(w)
    if n < 5 or n > 64:
        return False
    lower = 0
    upper = 0
    inner = False
    hump = False
    for i in range(n):
        c = ord(w[i])
        if 97 <= c <= 122:
            lower += 1
        elif 65 <= c <= 90:
            upper += 1
            if i > 0:
                p = ord(w[i - 1])
                if 97 <= p <= 122 or 48 <= p <= 57:
                    hump = True
        elif (c == 95 or c == 36) and 0 < i < n - 1:
            inner = True
    if inner:
        return lower + upper >= 3
    return hump and lower >= 2


@memo
def _identifiers(text: str) -> tuple:
    out: dict = {}
    for m in WORD.finditer(text):
        w = m.group(0)
        if w in out:
            continue
        # A word with no capital after a small letter or digit and no inner _ or $
        # is never code-like, so skip the full check for plain prose words.
        if w.islower() and "_" not in w and "$" not in w:
            continue
        if is_code_like(w):
            out[w] = None
    return tuple(out)


def identifiers(text: str, into: Optional[OSet] = None) -> OSet:
    """Code-like identifiers in a text, in order of first appearance, without repeats."""
    if into is None:
        into = OSet()
    for w in _identifiers(text):
        into.add(w)
    return into


URL_RE = jre(r"""https?:\/\/[^\s"'`<>)\]}\\,]+""", "g")
_SCHEME = jre(r"^https?:\/\/")
_QS = jre(r"[?#]")
_URL_TRAIL = jre(r"""[.,;:!?'"/]+$""")
_RAW_TRAIL = jre(r"""[.,;:!?'"]+$""")


def url_key(raw: str) -> str:
    """A URL reduced to host and path: no scheme, no query, no trailing punctuation. '' when it is not a real address."""
    u = _SCHEME.sub("", raw, count=1)
    q = _QS.search(u)
    if q is not None:
        u = u[: q.start()]
    u = _URL_TRAIL.sub("", u, count=1)
    if len(u) < 4 or "." not in u:
        return ""
    return u[:120] if len(u) > 120 else u


def raw_urls(text: str) -> list:
    """URLs as they were written, in order of appearance."""
    if "://" not in text:
        return []
    return [_RAW_TRAIL.sub("", m.group(0), count=1) for m in URL_RE.finditer(text)]


def urls(text: str, into: Optional[OSet] = None) -> OSet:
    """URLs reduced to host and path, in order of first appearance, without repeats."""
    if into is None:
        into = OSet()
    for raw in raw_urls(text):
        k = url_key(raw)
        if k:
            into.add(k)
    return into


PATH_RE = jre(
    r"(?:[A-Za-z]:)?(?:~|\.{1,2})?(?:\/[\w@.+\-()[\]]+)+|[\w@.+\-]+(?:\/[\w@.+\-()[\]]+)+",
    "g",
)
BARE_FILE_RE = jre(
    r"(?<![\w/.\-])[\w\-]+(?:\.[\w\-]+)*\.(?:tsx?|jsx?|mjs|cjs|py|rb|go|rs|java|kt|swift|php|cs|cpp|cc|hpp|h|c|sql|sh|bash|zsh|md|mdx|json|jsonl|ya?ml|toml|ini|env|lock|css|scss|html?|vue|svelte|ipynb|csv|tsv|txt|xml|proto|graphql|tf|gradle|plist)(?![\w])",
    "g",
)
EXT_RE = jre(r"\.[A-Za-z0-9]{1,8}$")
_PATH_TRAIL = jre(r"[.,;:!?)\]]+$")
_COLON_DIGIT = jre(r":\d")
_LETTER = jre(r"[A-Za-z]")


# Every character a path match can hold. A match never crosses a character
# outside this set, so the scan only needs to look inside runs of these
# characters that have a "/". This gives the same matches as scanning the whole text, without
# retrying the pattern at every letter of every prose word.
_PATH_RUN = jre(r"[\w@.+\-()[\]\/~:]+", "g")


def _path_matches(text: str):
    for run in _PATH_RUN.finditer(text):
        a, b = run.span()
        if text.find("/", a, b) != -1:
            yield from PATH_RE.finditer(text, a, b)


def _clean_path(p: str) -> str:
    s = _PATH_TRAIL.sub("", p, count=1)
    m = _COLON_DIGIT.search(s)
    if m is not None and m.start() > 1:
        s = s[: m.start()]
    return s


def _plausible_path(p: str) -> bool:
    """True when a slash-separated token is a file path rather than ``and/or`` or a date."""
    if len(p) < 4 or len(p) > 300:
        return False
    last = p[p.rfind("/") + 1 :]
    if EXT_RE.search(last) and _LETTER.search(last):
        return True
    c = p[0]
    if c in "/~.":
        return p.find("/", 1) != -1 and _LETTER.search(p) is not None
    return False


def paths(text: str, into: Optional[OSet] = None) -> OSet:
    """File paths in a text, in order of first appearance, without repeats."""
    if into is None:
        into = OSet()
    if "/" in text:
        for m in _path_matches(text):
            i = m.start()
            before = text[i - 3 : i] if i >= 3 else ""
            if before.endswith(":/") or before.endswith("://") or (i > 0 and text[i - 1] == ":"):
                continue
            p = _clean_path(m.group(0))
            if _plausible_path(p):
                into.add(p)
    return into


def bare_files(text: str, into: Optional[OSet] = None) -> OSet:
    """File names with a known extension that appear without a directory."""
    if into is None:
        into = OSet()
    if "." not in text:
        return into
    for m in BARE_FILE_RE.finditer(text):
        into.add(m.group(0))
    return into


def basename(p: str) -> str:
    """Last path segment."""
    s = p[:-1] if p.endswith("/") else p
    i = s.rfind("/")
    return s if i == -1 else s[i + 1 :]


def dirname(p: str) -> str:
    """Directory part of a path, with the trailing slash, or '' when there is none."""
    i = p.rfind("/")
    return "" if i == -1 else p[: i + 1]


def anchor_keys(text: str, into: Optional[OSet] = None) -> OSet:
    """Every anchor in a text as a tagged key: ``p:dir/file.ts``, ``f:file.ts``,
    ``i:identifier``, ``u:host/path``."""
    if into is None:
        into = OSet()
    for p in paths(text):
        parts = [s for s in p.split("/") if s and s not in (".", "..", "~")]
        if len(parts) >= 2:
            into.add("p:" + parts[-2] + "/" + parts[-1])
        if parts and EXT_RE.search(parts[-1]):
            into.add("f:" + parts[-1])
    for f in bare_files(text):
        into.add("f:" + f)
    for i in identifiers(text):
        into.add("i:" + i)
    for u in urls(text):
        into.add("u:" + u)
    return into

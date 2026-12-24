"""Small helpers that reproduce the JavaScript semantics the original foldback
(TypeScript) relies on, so the Python port makes the same digest from the same
messages.

- Regular expressions: JS ``\\s`` (which includes non-breaking and other
  Unicode spaces), JS ``$`` (end of input only), JS ``.`` (no line
  terminators) and ASCII-only ``\\w``, ``\\d`` and ``\\b``.
- ``JSON.stringify``: compact separators, the JS key order (integer-like keys
  first) and the JS number format (``1e-7``, ``100`` for ``100.0``).
- ``String.prototype.trim`` and friends, which strip a different set of
  characters than ``str.strip``.

The one deliberate difference: string lengths are counted in code points, not
UTF-16 units, so a text is never cut inside a surrogate pair.
"""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal
from typing import Any, Callable, Iterable, List, Mapping, Optional, Pattern

__all__ = [
    "UNDEF",
    "WS",
    "jre",
    "trim",
    "trim_start",
    "trim_end",
    "okeys",
    "stringify",
    "parse_json",
    "nullish",
    "last_index",
    "js_number",
    "is_obj",
    "to_plain",
    "deep_plain",
]


class _Undefined:
    """JavaScript's ``undefined``: a value that is absent, as opposed to ``None`` (``null``)."""

    _inst: Optional["_Undefined"] = None

    def __new__(cls) -> "_Undefined":
        if cls._inst is None:
            cls._inst = super().__new__(cls)
        return cls._inst

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "UNDEF"

    def __bool__(self) -> bool:
        return False


UNDEF: Any = _Undefined()


def nullish(v: Any) -> bool:
    """True for JS ``null`` and ``undefined``."""
    return v is None or v is UNDEF


# JavaScript's whitespace: what \s matches and what trim() removes.
WS = "\t\n\x0b\x0c\r                  　﻿"
_WS_CLASS = "\\t\\n\\x0b\\x0c\\r \\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000\\ufeff"
_LT = "\\n\\r\\u2028\\u2029"


def trim(s: str) -> str:
    return s.strip(WS)


def trim_start(s: str) -> str:
    return s.lstrip(WS)


def trim_end(s: str) -> str:
    return s.rstrip(WS)


def jre(src: str, flags: str = "") -> Pattern[str]:
    """Compile a JavaScript regular expression (no ``u`` flag) as a Python one with the same meaning."""
    out: List[str] = []
    i = 0
    n = len(src)
    in_class = False
    multiline = "m" in flags
    while i < n:
        c = src[i]
        if c == "\\" and i + 1 < n:
            d = src[i + 1]
            i += 2
            if d == "s":
                out.append(_WS_CLASS if in_class else "[" + _WS_CLASS + "]")
            elif d == "S":
                if in_class:
                    raise ValueError("\\S inside a character class is only supported as [\\s\\S]")
                out.append("[^" + _WS_CLASS + "]")
            elif d == "/":
                out.append("/")
            else:
                out.append("\\" + d)
            continue
        if in_class:
            if c == "]":
                in_class = False
                out.append("]")
            elif c in "[&~|":
                out.append("\\" + c)
            else:
                out.append(c)
            i += 1
            continue
        if c == "[":
            if src.startswith("[\\s\\S]", i):
                out.append("[\\s\\S]")
                i += 6
                continue
            in_class = True
            out.append("[")
            i += 1
            if i < n and src[i] == "^":
                out.append("^")
                i += 1
            # a ] right after [ or [^ is a literal in Python but an empty class in JS; not used here
            continue
        if c == ".":
            out.append("[^" + _LT + "]")
        elif c == "$":
            out.append("(?=[" + _LT + "]|\\Z)" if multiline else "\\Z")
        elif c == "^" and multiline:
            out.append("(?:(?<=[" + _LT + "])|\\A)")
        else:
            out.append(c)
        i += 1
    pf = re.ASCII
    if "i" in flags:
        pf |= re.IGNORECASE
    return re.compile("".join(out), pf)


def last_index(s: str, sub: str, frm: Optional[int] = None) -> int:
    """``String.prototype.lastIndexOf``."""
    if frm is None:
        return s.rfind(sub)
    if frm < 0:
        frm = 0
    return s.rfind(sub, 0, frm + len(sub))


def _is_index_key(k: str) -> bool:
    if not k or not k.isascii() or not k.isdigit():
        return False
    if len(k) > 1 and k[0] == "0":
        return False
    return int(k) < 4294967295


def okeys(d: Mapping[Any, Any]) -> List[Any]:
    """``Object.keys`` order: integer-like keys first, ascending, then the rest in insertion order."""
    ks = list(d.keys())
    has_index = False
    for k in ks:
        if isinstance(k, str) and k[:1].isdigit():
            has_index = True
            break
    if not has_index:
        return ks
    idx = [k for k in ks if isinstance(k, str) and _is_index_key(k)]
    if not idx:
        return ks
    rest = [k for k in ks if not (isinstance(k, str) and _is_index_key(k))]
    idx.sort(key=int)
    return idx + rest


def js_number(x: float) -> Optional[str]:
    """``Number.prototype.toString`` for a double; None for NaN and the infinities (JSON writes null)."""
    if math.isnan(x) or math.isinf(x):
        return None
    if x == 0:
        return "0"
    if x == int(x) and abs(x) < 1e21:
        return str(int(x))
    d = Decimal(repr(x)).normalize()
    sign, digits_t, exp = d.as_tuple()
    digits = "".join(str(t) for t in digits_t)
    k = len(digits)
    n = int(exp) + k
    neg = "-" if sign else ""
    if k <= n <= 21:
        return neg + digits + "0" * (n - k)
    if 0 < n <= 21:
        return neg + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return neg + "0." + "0" * (-n) + digits
    e = n - 1
    es = ("+" if e >= 0 else "-") + str(abs(e))
    if k == 1:
        return neg + digits + "e" + es
    return neg + digits[0] + "." + digits[1:] + "e" + es


_SURROGATE = re.compile("[\ud800-\udfff]")


def _str(s: str) -> str:
    out = json.dumps(s, ensure_ascii=False)
    if _SURROGATE.search(out):
        out = _SURROGATE.sub(lambda m: "\\u%04x" % ord(m.group(0)), out)
    return out


def to_plain(v: Any, depth: int = 0) -> Any:
    """A JSON-shaped copy of SDK objects (pydantic models, dataclasses, objects with ``to_dict``).

    Plain values come back as they are. Used so that messages built with the
    Anthropic or OpenAI Python SDKs can be passed in as they are.
    """
    if v is None or isinstance(v, (str, int, float, bool, dict, list)):
        return v
    if depth > 40:
        return str(v)
    dump = getattr(v, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json", exclude_none=True)
        except TypeError:  # pragma: no cover - pydantic v1 style
            return dump()
    if isinstance(v, tuple):
        return list(v)
    if isinstance(v, Mapping):
        return dict(v)
    import dataclasses

    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return dataclasses.asdict(v)
    for attr in ("to_dict", "dict"):
        fn = getattr(v, attr, None)
        if callable(fn):
            try:
                r = fn()
            except TypeError:
                continue
            if isinstance(r, Mapping):
                return dict(r)
    return v


def deep_plain(v: Any, depth: int = 0) -> Any:
    """``v`` with SDK objects at any depth turned into dicts. What is plain already comes back as it is, not copied."""
    if depth > 200 or v is None or isinstance(v, (str, int, float, bytes)):
        return v
    if isinstance(v, dict):
        new = {k: deep_plain(x, depth + 1) for k, x in v.items()}
        return v if all(new[k] is x for k, x in v.items()) else new
    if isinstance(v, list):
        out = [deep_plain(x, depth + 1) for x in v]
        return v if all(a is b for a, b in zip(out, v)) else out
    p = to_plain(v)
    return v if p is v else deep_plain(p, depth + 1)


def stringify(v: Any) -> Optional[str]:
    """``JSON.stringify(v)``: None where JS gives ``undefined``.

    Values JSON cannot hold are written the way JS would come close to them:
    bytes as a short marker, other objects through ``to_plain`` or ``str``.
    """
    if v is UNDEF:
        return None
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, str):
        return _str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        s = js_number(v)
        return "null" if s is None else s
    if isinstance(v, (list, tuple)):
        parts = []
        for x in v:
            s = stringify(x)
            parts.append("null" if s is None else s)
        return "[" + ",".join(parts) + "]"
    if isinstance(v, Mapping):
        parts = []
        for k in okeys(v):
            s = stringify(v[k])
            if s is None:
                continue
            parts.append(_str(str(k)) + ":" + s)
        return "{" + ",".join(parts) + "}"
    if isinstance(v, (bytes, bytearray, memoryview)):
        return _str("[%d bytes]" % len(bytes(v)))
    p = to_plain(v)
    if p is not v:
        return stringify(p)
    return _str(str(v))


def _no_constants(name: str) -> Any:
    raise ValueError(name)


def parse_json(s: str) -> Any:
    """``JSON.parse``: raises ValueError on anything JS would refuse (NaN, Infinity)."""
    return json.loads(s, parse_constant=_no_constants)


def is_obj(v: Any) -> bool:
    """A JSON object: a mapping (not a list, not null)."""
    return isinstance(v, dict) or (isinstance(v, Mapping) and not isinstance(v, (str, bytes)))


def sub(pattern: Pattern[str], repl: "str | Callable[[re.Match[str]], str]", s: str, count: int = 0) -> str:
    return pattern.sub(repl, s, count=count)


def uniq(items: Iterable[Any]) -> List[Any]:
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


class OSet(dict):  # type: ignore[type-arg]
    """An insertion-ordered set, like a JS ``Set``."""

    def add(self, k: Any) -> None:
        self[k] = None

    def delete(self, k: Any) -> bool:
        if k in self:
            del self[k]
            return True
        return False

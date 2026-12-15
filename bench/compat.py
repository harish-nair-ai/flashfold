"""Run the library the way the original JavaScript counts text, for exact comparisons.

JavaScript strings count UTF-16 units: an emoji is two. This library counts
characters, so an emoji is one, and on text with emoji the two can pick
different lines. To compare outputs exactly, the input is first rewritten with
each emoji as its two UTF-16 halves, and the output is put back together.
"""
from __future__ import annotations


def _split(s: str) -> str:
    if s.isascii():
        return s
    out = []
    for ch in s:
        o = ord(ch)
        if o < 0x10000:
            out.append(ch)
        else:
            o -= 0x10000
            out.append(chr(0xD800 + (o >> 10)))
            out.append(chr(0xDC00 + (o & 0x3FF)))
    return "".join(out)


def to16(v):
    if isinstance(v, str):
        return _split(v)
    if isinstance(v, list):
        return [to16(x) for x in v]
    if isinstance(v, dict):
        return {to16(k): to16(x) for k, x in v.items()}
    return v


def from16(s: str) -> str:
    return s.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")

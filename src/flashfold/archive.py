"""Saving the archive between requests, for code that keeps only the compacted messages.

The string is the same JSON the TypeScript package's ``saveArchive`` writes:
bytes (an image or a file) are kept as ``{"$foldback": "bytes", "base64": ...}``
so they come back as bytes, not as a list of numbers. ``gzip=True`` gives a
compressed form that ``load_archive`` also reads.
"""

from __future__ import annotations

import base64
import gzip as _gzip
import json
from typing import Any, Union

from ._js import is_obj, okeys, stringify, to_plain
from .types import FORMATS, Archive

TAG = "$foldback"


def _tag(v: Any, depth: int = 0) -> Any:
    if depth > 200:
        raise ValueError("flashfold: archive nests too deeply to save")
    if isinstance(v, bytes):
        return {TAG: "bytes", "base64": base64.b64encode(v).decode("ascii")}
    if isinstance(v, (bytearray, memoryview)):
        return {TAG: "buffer", "base64": base64.b64encode(bytes(v)).decode("ascii")}
    if isinstance(v, (list, tuple)):
        return [_tag(x, depth + 1) for x in v]
    if is_obj(v) and TAG in v:  # the caller's own data, which would read as one of ours
        return {TAG: "object", "entries": [[k, _tag(v[k], depth + 1)] for k in okeys(v)]}
    if is_obj(v):
        return {k: _tag(v[k], depth + 1) for k in okeys(v)}
    p = to_plain(v)
    if p is not v:
        return _tag(p, depth + 1)
    return v


def save_archive(archive: Archive, *, gzip: bool = False) -> Union[str, bytes]:
    """The archive as a string to store anywhere (or gzip-compressed bytes with ``gzip=True``)."""
    if not isinstance(archive, Archive):
        raise TypeError("flashfold: save_archive() takes the Archive a compact or fold call returned")
    text = stringify(_tag({"v": 1, "format": archive.format, "messages": archive.messages})) or ""
    return _gzip.compress(text.encode("utf-8"), mtime=0) if gzip else text


def _untag(v: Any) -> Any:
    kind = v.get(TAG) if isinstance(v, dict) and len(v) == 2 else None
    if kind == "object" and isinstance(v.get("entries"), list):
        return {k: x for k, x in v["entries"]}
    if kind in ("bytes", "buffer") and isinstance(v.get("base64"), str):
        try:
            raw = base64.b64decode(v["base64"], validate=True)
        except ValueError:
            return v
        return bytearray(raw) if kind == "buffer" else raw
    return v


def load_archive(data: Union[str, bytes, bytearray]) -> Archive:
    """An archive back from what ``save_archive`` made (plain or gzip), or from the TypeScript package's ``saveArchive``."""
    if isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
        if raw[:2] == b"\x1f\x8b":
            raw = _gzip.decompress(raw)
        text = raw.decode("utf-8")
    elif isinstance(data, str):
        text = data
    else:
        raise TypeError("flashfold: load_archive() takes the string or bytes save_archive made")
    try:
        parsed = json.loads(text, object_hook=_untag)
    except ValueError as e:
        raise ValueError("flashfold: not a saved archive") from e
    if (
        not isinstance(parsed, dict)
        or parsed.get("v") != 1
        or isinstance(parsed.get("v"), bool)
        or not isinstance(parsed.get("messages"), list)
        or parsed.get("format") not in FORMATS
    ):
        raise ValueError("flashfold: not a saved archive")
    return Archive(format=parsed["format"], messages=parsed["messages"])

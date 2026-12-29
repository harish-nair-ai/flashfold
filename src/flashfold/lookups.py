"""Telling flashfold's own lookups in a history from everything else, so a search can rank the originals first."""

from __future__ import annotations

import re
from typing import Any

from .types import Block

_TOOL = r"(?:search_sessions|list_sessions|session_digest|recall)"
#: As Claude Code, Codex, Gemini CLI, Pi and OpenCode name the tools.
_NAMED = re.compile(rf"(?:mcp__(?:plugin_flashfold_)?flashfold__|(?:mcp_)?flashfold_){_TOOL}")
_BARE = re.compile(_TOOL)
# Codex can call tools from JavaScript. What stands in a string or a comment there is not a call, but a template can hold one.
_QUOTED = re.compile(r""""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|\$(?!\{)|[^`\\$])*`|//[^\n]*|/\*.*?\*/""", re.S)
_JS_CALL = re.compile(r"\btools\b(?:\.(\w+)\s*\()?")
_FIELDS = frozenset(("ref", "query", "offset", "max_chars", "maxChars", "session", "limit", "project"))


def is_lookup(call: Block, namespace: Any = None) -> bool:
    """Whether a call is to flashfold's tools, by its name."""
    name = call.name or ""
    if _NAMED.fullmatch(name):
        return True
    if namespace is not None:
        return namespace == "mcp__flashfold" and _BARE.fullmatch(name) is not None
    if name == "exec" and isinstance(call.input, str) and "flashfold" in call.input:
        used = _JS_CALL.findall(_QUOTED.sub('""', call.input))
        # A tool reached in any other way, such as tools["name"], gives "" here, and the call counts as an original.
        return bool(used) and all(_NAMED.fullmatch(t) for t in used)
    return False


def answers_lookup(call: Block, reply: str) -> bool:
    """Whether a call under any other name was a lookup: it asks as one does, and the reply is flashfold's to that request."""
    asked = call.input
    if not isinstance(asked, dict) or not asked or not _FIELDS.issuperset(asked):
        return False
    ref, query = asked.get("ref"), asked.get("query")
    form = None
    if isinstance(ref, str) and ref.strip():
        r = re.escape(ref.strip().strip("[]").strip().lower())
        form = rf"\[{r}\] (?:messages \d+-\d+$|(?:user|assistant|system|tool)$|.+, \d+ chars(?:,|$))"
    elif isinstance(query, str) and query.strip():
        q, stripped = re.escape(query), re.escape(query.strip())
        form = (
            rf'\d+ blocks? match "{q}"\. Best \d+:$|Nothing in the archive matches "{q}"\.$'
            rf'|\d+ results? for "{stripped}":$|No past session matches "{stripped}"\.$'
        )
    return form is not None and re.search(rf"^(?:{form})", reply, re.M) is not None

"""Public result types and the internal message shape."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from ._js import UNDEF

Format = Literal["anthropic", "openai", "responses", "ai-sdk"]
FORMATS = ("anthropic", "openai", "responses", "ai-sdk")
Role = Literal["system", "user", "assistant", "tool"]

SECTION_NAMES = ("timeline", "files", "commands", "web", "errors", "state", "names", "work")


class Block:
    """One piece of a message, normalised across wire formats."""

    __slots__ = ("kind", "text", "name", "input", "id", "error", "lookup")

    def __init__(
        self,
        kind: str,
        text: str,
        name: Optional[str] = None,
        input: Any = UNDEF,
        id: Optional[str] = None,
        error: Optional[bool] = None,
    ) -> None:
        self.kind = kind
        self.text = text
        self.name = name
        self.input = input
        self.id = id
        self.error = error
        #: A call of flashfold's own tools or its reply, which repeats what stands elsewhere.
        self.lookup = False

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Block({self.kind!r}, {self.text[:40]!r}, name={self.name!r})"


class Msg:
    __slots__ = ("role", "blocks", "index")

    def __init__(self, role: str, blocks: List[Block], index: int) -> None:
        self.role = role
        self.blocks = blocks
        self.index = index


@dataclass(eq=False)
class Archive:
    """Everything the digest was built from.

    Keep it next to the conversation: ``recall`` reads from it, and the next
    ``compact`` call rebuilds the digest from it rather than from the old
    digest. ``save_archive`` / ``load_archive`` turn it into a string and back,
    in the same JSON the TypeScript package writes.
    """

    format: str
    messages: List[Any]
    v: int = 1
    # caches, rebuilt whenever the number of messages changes
    _view: Any = field(default=None, repr=False, compare=False)
    _index: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> Dict[str, Any]:
        return {"v": 1, "format": self.format, "messages": self.messages}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Archive":
        if not isinstance(d, dict) or d.get("v") != 1 or d.get("format") not in FORMATS or not isinstance(d.get("messages"), list):
            raise ValueError("flashfold: not an archive")
        return cls(format=d["format"], messages=d["messages"])

    def __len__(self) -> int:
        return len(self.messages)


@dataclass
class CompactStats:
    #: False when the conversation already fitted and was returned as it was.
    compacted: bool
    #: Messages in the full history.
    messages: int
    #: Messages kept word for word after the digest.
    tail_messages: int
    #: Turns folded into the digest.
    turns: int
    #: Characters of text in the full history.
    input_chars: int
    #: Estimated tokens in the full history (characters / 4).
    input_tokens: int
    #: Tokens in the digest plus the kept messages, by ``count_tokens``.
    output_tokens: int
    #: Tokens in the digest alone.
    digest_tokens: int

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class CompactResult:
    #: Ready to send: system messages, then the digest as one user message, then the recent messages.
    messages: List[Any]
    #: The digest text. Empty when nothing was compacted.
    digest: str
    #: Keep this. ``recall`` and the next ``compact`` call need it.
    archive: Archive
    stats: CompactStats
    #: For each message returned, the index of the history message it stands for: -1 for the digest.
    sources: List[int] = field(default_factory=list)


@dataclass
class FoldResult:
    #: The messages to send the model.
    messages: List[Any]
    #: For each message sent, the index of the history message it stands for: -1 for the digest and a brief of its own.
    sources: List[int]
    #: True when older messages were folded into a digest.
    compacted: bool
    #: The whole history, for ``recall``.
    archive: Archive
    #: Estimated tokens of ``messages``.
    tokens: int

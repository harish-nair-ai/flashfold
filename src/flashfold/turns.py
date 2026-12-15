"""Messages grouped into turns: one request from the person and everything the
assistant did until the next request."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

from ._js import UNDEF, trim
from .types import Msg


class CallInfo:
    """One tool call and, when it has arrived, its result."""

    __slots__ = ("turn", "msg", "block", "name", "input", "text", "r_msg", "r_block", "r_text", "error")

    def __init__(self, turn: int, msg: int, block: int, name: str, input: Any, text: str) -> None:
        self.turn = turn
        self.msg = msg
        self.block = block
        self.name = name
        self.input = input
        self.text = text
        self.r_msg = -1
        self.r_block = -1
        self.r_text = ""
        self.error = False


class Note:
    """A piece of text and where it came from."""

    __slots__ = ("msg", "block", "text")

    def __init__(self, msg: int, block: int, text: str) -> None:
        self.msg = msg
        self.block = block
        self.text = text


class Turn:
    __slots__ = ("n", "start", "end", "asks", "answer", "unfinished", "notes", "calls", "media")

    def __init__(self, n: int, start: int) -> None:
        self.n = n
        self.start = start
        self.end = start
        self.asks: List[Note] = []
        self.answer: List[Note] = []
        self.unfinished = False
        self.notes: List[Note] = []
        self.calls: List[CallInfo] = []
        self.media = 0


def build_turns(msgs: Sequence[Msg], frm: int, to: int, human_text: Callable[[str], str]) -> List[Turn]:
    """Split messages ``frm`` (inclusive) to ``to`` (exclusive) into turns."""
    turns: List[Turn] = []
    st: Dict[str, Any] = {"cur": None, "texts": [], "last_call": -1}
    pending: Dict[str, CallInfo] = {}
    unpaired: List[CallInfo] = []

    def close(end: int) -> None:
        cur: Optional[Turn] = st["cur"]
        if cur is None:
            return
        cur.end = end
        texts: List[Note] = st["texts"]
        lc = st["last_call"]
        closing = [t for t in texts if t.msg > lc]
        if closing:
            cur.answer = closing
            cur.notes = [t for t in texts if t.msg <= lc]
        elif texts:
            cur.answer = [texts[-1]]
            cur.notes = texts[:-1]
            cur.unfinished = True
        turns.append(cur)
        st["cur"] = None
        st["texts"] = []
        st["last_call"] = -1

    def attach(i: int, bi: int, id_: Optional[str], text: str, error: bool) -> None:
        call: Optional[CallInfo] = None
        if id_ is not None:
            call = pending.pop(id_, None)
        elif unpaired:
            call = unpaired.pop(0)
        if call is None:
            return
        call.r_msg = i
        call.r_block = bi
        call.r_text = text
        call.error = error

    for i in range(frm, to):
        m = msgs[i]
        if m.role == "system":
            continue
        if m.role == "user":
            typed: List[str] = []
            first_text = -1
            has_result = False
            for bi, b in enumerate(m.blocks):
                if b.kind == "text":
                    h = human_text(b.text)
                    if h:
                        typed.append(h)
                        if first_text == -1:
                            first_text = bi
                elif b.kind == "result":
                    has_result = True
            if typed:
                if not has_result:
                    close(i)
                    st["cur"] = Turn(len(turns) + 1, i)
                elif st["cur"] is None:
                    st["cur"] = Turn(len(turns) + 1, i)
                st["cur"].asks.append(Note(i, first_text, "\n".join(typed)))
            for bi, b in enumerate(m.blocks):
                if b.kind == "result":
                    attach(i, bi, b.id, b.text, b.error is True)
                elif b.kind == "media" and st["cur"] is not None:
                    st["cur"].media += 1
        elif m.role == "tool":
            for bi, b in enumerate(m.blocks):
                if b.kind == "result":
                    attach(i, bi, b.id, b.text, b.error is True)
        else:
            if st["cur"] is None:
                st["cur"] = Turn(len(turns) + 1, i)
            cur = st["cur"]
            for bi, b in enumerate(m.blocks):
                if b.kind == "text":
                    if trim(b.text):
                        st["texts"].append(Note(i, bi, b.text))
                elif b.kind == "call":
                    call = CallInfo(cur.n, i, bi, b.name if b.name is not None else "tool", b.input, b.text)
                    cur.calls.append(call)
                    if b.id is not None:
                        pending[b.id] = call
                    else:
                        unpaired.append(call)
                    st["last_call"] = i
                elif b.kind == "media":
                    cur.media += 1
    close(to)
    return turns


__all__ = ["CallInfo", "Note", "Turn", "build_turns", "UNDEF"]

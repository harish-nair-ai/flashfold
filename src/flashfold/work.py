"""Where the latest request stands: the files it changed, and what was run
after the last change. Found by rule from the tool calls."""

from __future__ import annotations

from typing import List, Optional, Sequence

from ._js import jre
from .ledger import ShellChange, input_command, input_paths, is_scratch, op_of, shell_effect
from .turns import CallInfo, Turn


class WorkCall:
    __slots__ = ("call", "cmd", "changed", "effects", "ran")

    def __init__(self, call: CallInfo, cmd: Optional[str]) -> None:
        self.call = call
        self.cmd = cmd
        self.changed: List[str] = []
        self.effects: List[ShellChange] = []
        self.ran = False


class Work:
    __slots__ = ("turn", "changes", "undone", "checks")

    def __init__(self, turn: int, changes: List[WorkCall], undone: int, checks: List[WorkCall]) -> None:
        self.turn = turn
        self.changes = changes
        self.undone = undone
        self.checks = checks


_DOT = jre(r"^(?:\.\/)+")


def _tidy(p: str) -> str:
    return _DOT.sub("", p, count=1)


def _same_path(a: str, b: str) -> bool:
    x = _tidy(a)
    y = _tidy(b)
    return x == y or x.endswith("/" + y) or y.endswith("/" + x)


def build_work(turns: Sequence[Turn]) -> Optional[Work]:
    """The state of the latest request, or None when it changed nothing and ran nothing."""
    if not turns:
        return None
    t = turns[-1]
    if not t.calls:
        return None
    standing: List[WorkCall] = []
    stashed: List[List[WorkCall]] = []
    runs: List[tuple] = []
    made = 0
    last_change = -1

    for at, call in enumerate(t.calls):
        cmd = input_command(call.name, call.input)
        w = WorkCall(call, cmd)
        reverted: List[str] = []
        restores = False
        if cmd is not None:
            eff = shell_effect(cmd)
            w.ran = eff.ran
            for ch in eff.changes:
                if ch.op == "capture" or (ch.path != "*" and is_scratch(ch.path)):
                    continue
                w.changed.append(ch.path)
                w.effects.append(ch)
                if ch.op == "revert":
                    reverted.append(ch.path)
                elif ch.op == "restore":
                    restores = True
        else:
            op = op_of(call.name, call.input)
            if op in ("edit", "write") and not call.error:
                w.changed = [p for p in input_paths(call.input) if not is_scratch(p)]
            elif op == "run":
                w.ran = True
        if restores and "*" in reverted:
            w.changed = []
            w.effects = []
        if w.ran:
            runs.append((at, w))
        if not w.changed:
            continue
        last_change = at
        made += 1
        if restores:
            if stashed:
                standing = stashed.pop()
                made -= 2
            else:
                standing.append(w)
        elif "*" in reverted:
            stashed.append(standing)
            standing = [w]
        elif reverted:
            standing = [
                s for s in standing if not all(p != "*" and any(_same_path(r, p) for r in reverted) for p in s.changed)
            ]
            standing.append(w)
        else:
            standing.append(w)

    checks = [w for at, w in runs if at > last_change]
    if not standing and not checks:
        return None
    return Work(t.n, standing, max(0, made - len(standing)), checks)

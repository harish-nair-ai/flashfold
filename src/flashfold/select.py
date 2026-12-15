"""Choosing which lines go into the digest. Every line has a cost (its length)
and a worth (how likely it is to be needed, from its measurements). The room is
filled with the lines worth most per character, counting a line for less when
the lines already chosen say the same words."""

from __future__ import annotations

from ._jsmath import js_exp, js_pow_half

import math
from typing import List, Mapping, Sequence, Tuple

from .lines import Lines

#: Settings of the fill, fixed in a release.
FILL = {"gamma": 0.5, "floor": 0.15, "bare_head": 24}


def _sigmoid(z: float) -> float:
    return 1 / (1 + js_exp(-z))


def worth(lines: Lines, w: Mapping[str, Sequence[float]]) -> List[float]:
    """How much each line is worth before looking at what else is chosen."""
    gamma = FILL["gamma"]
    out: List[float] = []
    for u in lines.units:
        ws = w[u.group]
        z = 0.0
        x = u.x
        for k in range(len(ws)):
            z += ws[k] * x[k]
        out.append(_sigmoid(z) * (js_pow_half(max(24, len(u.text))) if gamma == 0.5 else math.pow(max(24, len(u.text)), gamma)))
    return out


def fill(lines: Lines, value: Sequence[float], room: float) -> Tuple[List[int], int]:
    """Fill ``room`` characters with the lines worth most per character. Returns (chosen flags, used)."""
    units, heads, word_weight = lines.units, lines.heads, lines.word_weight
    floor = FILL["floor"]
    bare_head = FILL["bare_head"]
    n = len(units)
    chosen = [0] * n
    covered = [0] * len(word_weight)
    stamp = [0] * n
    first = [-1] * len(heads)
    end = [0] * len(heads)
    for i in range(n):
        ti = units[i].ti
        if first[ti] == -1:
            first[ti] = i
        end[ti] = i + 1
    opened = [0] * len(heads)

    def gain(i: int) -> float:
        ws = units[i].words
        if not ws:
            return value[i] * floor
        allw = 0
        fresh = 0
        for wid in ws:
            x = word_weight[wid]
            allw += x
            if covered[wid] == 0:
                fresh += x
        return value[i] * (floor + (1 - floor) * (fresh / allw))

    def cost_of(i: int) -> int:
        u = units[i]
        if u.head or opened[u.ti] == 1:
            return u.cost
        h = heads[u.ti]
        return u.cost + (bare_head if h == -1 else units[h].cost)

    def key(i: int) -> float:
        u = units[i]
        g = gain(i)
        if not u.head and opened[u.ti] == 0:
            h = heads[u.ti]
            if h != -1:
                g += gain(h)
        return g / cost_of(i)

    # a max-heap of (key, line, stamp), with the same sift order as the original
    hk: List[float] = []
    hi: List[int] = []
    hs: List[int] = []

    def push(k: float, i: int) -> None:
        at = len(hk)
        hk.append(k)
        hi.append(i)
        hs.append(stamp[i])
        while at > 0:
            up = (at - 1) >> 1
            if hk[up] >= hk[at]:
                break
            hk[up], hk[at] = hk[at], hk[up]
            hi[up], hi[at] = hi[at], hi[up]
            hs[up], hs[at] = hs[at], hs[up]
            at = up

    def pop() -> None:
        last = len(hk) - 1
        hk[0] = hk[last]
        hi[0] = hi[last]
        hs[0] = hs[last]
        hk.pop()
        hi.pop()
        hs.pop()
        at = 0
        m = len(hk)
        while True:
            l = 2 * at + 1
            r = l + 1
            big = at
            if l < m and hk[l] > hk[big]:
                big = l
            if r < m and hk[r] > hk[big]:
                big = r
            if big == at:
                break
            hk[big], hk[at] = hk[at], hk[big]
            hi[big], hi[at] = hi[at], hi[big]
            hs[big], hs[at] = hs[at], hs[big]
            at = big

    for i in range(n):
        push(key(i), i)
    used = 0

    def take(i: int) -> None:
        nonlocal used
        chosen[i] = 1
        used += units[i].cost
        for wid in units[i].words:
            covered[wid] = 1

    while hk:
        k = hk[0]
        i = hi[0]
        s = hs[0]
        pop()
        if chosen[i] == 1 or s != stamp[i]:
            continue
        if value[i] <= 0:
            continue
        now = key(i)
        if now < k * (1 - 1e-9):
            stamp[i] += 1
            push(now, i)
            continue
        cost = cost_of(i)
        if used + cost > room:
            continue
        u = units[i]
        if not u.head and opened[u.ti] == 0:
            h = heads[u.ti]
            if h == -1:
                used += bare_head
            elif chosen[h] == 0:
                take(h)
        take(i)
        if opened[u.ti] == 0:
            opened[u.ti] = 1
            for j in range(first[u.ti], end[u.ti]):
                if chosen[j] == 1:
                    continue
                stamp[j] += 1
                push(key(j), j)
    return chosen, used

"""The budget as a ceiling that is also used, long recent results, plain English recall, and what must not change."""
import copy
import hashlib
import json
import math
import random
import re

import pytest

from flashfold import Archive, FoldCache, compact, fold, recall

FORMATS = ("anthropic", "openai", "responses")
REF = re.compile(r"\bm(\d+)\.(\d+)\b")
WORDS = (
    "server client retry parser config table index branch commit deploy cache token upload worker schema handler socket "
    "buffer invoice ledger payload cursor thread shard replica gateway metric budget filter column vector render widget"
).split()


# ------------------------------------------------------------ histories
# A history is written once as steps, then turned into each API's shape.
#   ("user", parts)  ("say", text)  ("think", text)  ("call", [(id, name, input)])  ("results", [(id, parts)])
# parts is a string or a list of strings and media tuples: ("image", n), ("document", n), ("audio", n).


def pick(rng, seq):
    return seq[int(rng.random() * len(seq))]  # only random() is promised to be stable across Python versions


def prose(seed, chars):
    rng = random.Random(seed)
    out, size, i = [], 0, 0
    while size < chars:
        i += 1
        line = f"{i:4d}  {pick(rng, WORDS)}_{pick(rng, WORDS)}_{int(rng.random() * 9999)} = {pick(rng, WORDS)}({pick(rng, WORDS)}, {int(rng.random() * 999)})"
        out.append(line)
        size += len(line) + 1
    return "\n".join(out)[:chars]


def b64(n):
    return f"iVBORw0KGgo{n:06d}" + "QUJD" * 5000


def media(part, fmt):
    kind, n = part
    data = b64(n)
    if fmt == "anthropic":
        mime = "image/png" if kind == "image" else "application/pdf"
        return {"type": kind, "source": {"type": "base64", "media_type": mime, "data": data}}
    if fmt == "openai":
        if kind == "image":
            return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}
        if kind == "audio":
            return {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}
        return {"type": "file", "file": {"filename": f"{n}.pdf", "file_data": data}}
    if kind == "image":
        return {"type": "input_image", "image_url": "data:image/png;base64," + data}
    return {"type": "input_file", "filename": f"{n}.pdf", "file_data": data}


def content(parts, fmt):
    if isinstance(parts, str):
        return parts
    t = "input_text" if fmt == "responses" else "text"
    return [{"type": t, "text": p} if isinstance(p, str) else media(p, fmt) for p in parts]


def build(steps, fmt):
    out = [{"role": "system", "content": "You are a coding agent. " + "Follow the house rules. " * 20}]
    for kind, v in steps:
        if kind == "user":
            out.append({"role": "user", "content": content(v, fmt)})
        elif kind == "say":
            out.append({"role": "assistant", "content": v})
        elif kind == "think":
            if fmt == "anthropic":
                out.append({"role": "assistant", "content": [{"type": "thinking", "thinking": v, "signature": "sig" + v[:8]}]})
            elif fmt == "responses":
                out.append({"type": "reasoning", "id": "rs_" + v[:8], "summary": [{"type": "summary_text", "text": v}]})
        elif kind == "call":
            if fmt == "anthropic":
                blocks = [{"type": "tool_use", "id": i, "name": n, "input": a} for i, n, a in v]
                if out[-1]["role"] == "assistant" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].extend(blocks)  # after its thinking block
                else:
                    out.append({"role": "assistant", "content": [{"type": "text", "text": "On it."}] + blocks})
            elif fmt == "openai":
                calls = [{"id": i, "type": "function", "function": {"name": n, "arguments": a if isinstance(a, str) else json.dumps(a)}} for i, n, a in v]
                out.append({"role": "assistant", "content": None, "tool_calls": calls})
            else:
                out += [{"type": "function_call", "call_id": i, "name": n, "arguments": a if isinstance(a, str) else json.dumps(a)} for i, n, a in v]
        elif kind == "results":
            if fmt == "anthropic":
                out.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": content(p, fmt)} for i, p in v]})
            elif fmt == "openai":
                shots = []
                for i, p in v:
                    text = p if isinstance(p, str) else "\n".join(x for x in p if isinstance(x, str)) or "screenshot follows"
                    shots += [] if isinstance(p, str) else [x for x in p if not isinstance(x, str)]
                    out.append({"role": "tool", "tool_call_id": i, "content": text})
                if shots:  # Chat Completions takes images in user messages only
                    out.append({"role": "user", "content": content(shots, fmt)})
            else:
                out += [{"type": "function_call_output", "call_id": i, "output": content(p, fmt)} for i, p in v]
    return out


def session(turns, seed=0, sizes=(300, 900, 2500, 6000), images=False):
    """A varied coding session: every turn is an ask, one or two tool calls, their results and an answer."""
    rng = random.Random(seed)
    steps = []
    for t in range(turns):
        f = f"src/{pick(rng, WORDS)}/{pick(rng, WORDS)}_{t % 17}.py"
        steps.append(("user", f"Turn {t}: {pick(rng, WORDS)} breaks {pick(rng, WORDS)} in {f}. {prose(seed * 7919 + t, 60 + t % 5 * 80)}"))
        calls = [(f"c{seed}_{t}_0", "Read", {"file_path": "/repo/" + f})]
        if t % 3 == 0:
            calls.append((f"c{seed}_{t}_1", "Bash", {"command": f"pytest -q {f} -k {pick(rng, WORDS)}"}))
        steps.append(("call", calls))
        results = []
        for k, (i, _, _) in enumerate(calls):
            body = prose(seed * 104729 + t * 10 + k, pick(rng, sizes))
            results.append((i, [body, ("image", t)] if images and t % 4 == 1 and k == 0 else body))
        steps.append(("results", results))
        steps.append(("say", f"Changed {f}: {prose(seed * 31 + t, 100 + t % 4 * 150)}"))
    return steps


# ------------------------------------------------- independent measure

MEDIA = {"image", "image_url", "input_image", "document", "input_file", "file", "input_audio", "audio"}


def content_cost(c):
    """(characters of text, number of media parts) of a content value, going into tool results."""
    if c is None:
        return 0, 0
    if isinstance(c, str):
        return len(c), 0
    assert isinstance(c, list), c
    chars = parts = 0
    for b in c:
        t = b["type"]
        if t in MEDIA:
            a = (0, 1)
        elif t in ("text", "input_text", "output_text"):
            a = (len(b["text"]), 0)
        elif t == "tool_use":
            a = (len(json.dumps(b["input"], separators=(",", ":"), ensure_ascii=False)), 0)
        elif t == "tool_result":
            a = content_cost(b.get("content"))
        else:
            assert t in ("thinking", "redacted_thinking"), t
            a = (0, 0)
        chars, parts = chars + a[0], parts + a[1]
    return chars, parts


def cost(messages):
    chars = parts = 0
    for m in messages:
        if m.get("role") in ("system", "developer"):
            continue
        t = m.get("type", "message")
        if t == "reasoning":
            continue
        if t == "function_call":
            a = (len(m["arguments"]), 0)
        elif t == "function_call_output":
            a = content_cost(m["output"])
        else:
            a = content_cost(m.get("content"))
            chars += sum(len(tc["function"]["arguments"]) for tc in m.get("tool_calls", ()))
        chars, parts = chars + a[0], parts + a[1]
    return math.ceil(chars / 4) + 1000 * parts


def test_the_measure_itself():
    img = media(("image", 1), "anthropic")
    m = [
        {"role": "system", "content": "x" * 999},
        {"role": "user", "content": "a" * 40},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "t" * 500}, {"type": "tool_use", "id": "a", "name": "R", "input": {"p": "b" * 32}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": [{"type": "text", "text": "c" * 80}, img]}, img]},
    ]
    assert cost(m) == 40 / 4 + 40 / 4 + 80 / 4 + 2000
    assert cost([{"type": "function_call", "arguments": "a" * 8}, {"type": "function_call_output", "output": "b" * 12}]) == 5
    assert cost([{"role": "assistant", "content": None, "tool_calls": [{"function": {"arguments": "a" * 8}}]}]) == 2


# ------------------------------------------------------------- validity


def links(messages):
    """(call ids, answered ids, position of each call, position of each answer)."""
    calls, results = {}, {}
    for i, m in enumerate(messages):
        for tc in m.get("tool_calls", ()):
            calls[tc["id"]] = i
        if m.get("role") == "tool":
            results[m["tool_call_id"]] = i
        if m.get("type") == "function_call":
            calls[m["call_id"]] = i
        if m.get("type") == "function_call_output":
            results[m["call_id"]] = i
        for b in m["content"] if isinstance(m.get("content"), list) else ():
            if b["type"] == "tool_use":
                calls[b["id"]] = i
            if b["type"] == "tool_result":
                results[b["tool_use_id"]] = i
    return calls, results


def check_parts(c, allowed):
    if isinstance(c, str):
        return
    assert isinstance(c, list) and c, "empty content"
    for b in c:
        assert b["type"] in allowed, b["type"]
        if "text" in b:
            assert b["text"], "empty text part"
        if b["type"] == "tool_use":
            assert isinstance(b["input"], dict)
        if b["type"] == "tool_result":
            check_parts(b["content"], {"text", "image", "document"})


def check_valid(out, history, fmt):
    calls, results = links(out)
    _, answered = links(history)
    for i, at in results.items():
        assert i in calls and calls[i] < at, f"result {i} without its call"
        if fmt == "anthropic":
            assert calls[i] == at - 1
    for i in calls:
        assert i in results or i not in answered, f"call {i} lost its result"
    allowed = {
        "anthropic": {"text", "image", "document", "tool_use", "tool_result", "thinking"},
        "openai": {"text", "image_url", "input_audio", "file"},
        "responses": {"input_text", "input_image", "input_file"},
    }[fmt]
    for k, m in enumerate(out):
        if m.get("type") == "function_call":
            assert isinstance(m["arguments"], str)
        elif m.get("type") == "function_call_output":
            check_parts(m["output"], allowed)
        elif m.get("type") == "reasoning":
            assert m in history and k + 1 < len(out)
        elif not (m.get("content") is None and m.get("tool_calls")):
            check_parts(m["content"], allowed)
        if m.get("role") == "tool":
            assert isinstance(m["content"], str)


def run(history, fmt, budget, **kw):
    """compact, with everything that must hold for every history checked."""
    before = copy.deepcopy(history)
    r = compact(history, budget=budget, force=True, **kw)
    assert history == before, "the input was changed"
    assert r.messages[0] == history[0]
    check_valid(r.messages, history, fmt)
    c = cost(r.messages)
    assert c <= budget, f"{c} tokens for a budget of {budget}"
    return r


def dump(m):
    return json.dumps(m, ensure_ascii=False)


# ------------------------------------------------------ R1 + R2: ceiling

READ = {"file_path": "/repo/src/big.py"}


def parallel(n, chars, name="p"):
    ids = [f"{name}{k}" for k in range(n)]
    return [("call", [(i, "Read", {"file_path": f"/repo/{i}.py"}) for i in ids]), ("results", [(i, prose(k, chars)) for k, i in enumerate(ids)])]


HARD = {
    "parallel_results": [("user", "Read all four logs.")] + parallel(4, 120_000),
    "thirty_parallel_results": [("user", "Read every module.")] + parallel(30, 6000),
    "screenshots_in_results": [
        ("user", "Check both pages."),
        ("call", [("s0", "Screenshot", {"url": "/a"}), ("s1", "Screenshot", {"url": "/b"})]),
        ("results", [("s0", [("image", 1), ("image", 2)]), ("s1", ["page b loaded", ("image", 3), ("image", 4)])]),
    ],
    "screenshots_and_long_results": [
        ("user", "Check the page and its log."),
        ("call", [("s0", "Screenshot", {"url": "/a"}), ("s1", "Read", READ)]),
        ("results", [("s0", ["accessibility tree\n" + prose(3, 100_000), ("image", 1)]), ("s1", prose(4, 150_000))]),
    ],
    "last_message_with_images": [("user", ["Which of these is right?"] + [("image", k) for k in range(12)])],
    "last_message_with_documents": [("user", ["Compare the contracts."] + [("document", k) for k in range(6)] + [("image", 9)])],
    "giant_tool_input": [("user", "Write the fixture."), ("call", [("w", "Write", {"file_path": "/repo/f.json", "content": prose(5, 400_000)})]), ("results", [("w", "ok")])],
    "tool_input_of_many_small_strings": [
        ("user", "Rename them."),
        ("call", [("w", "MultiEdit", {"file_path": "/repo/f.py", "edits": [{"old": f"name_{k}", "new": f"title_{k}"} for k in range(4000)]})]),
        ("results", [("w", "4000 edits made")]),
    ],
    "tool_input_of_many_numbers": [("user", "Plot it."), ("call", [("w", "Plot", {"points": list(range(30_000))})]), ("results", [("w", "drawn")])],
    "giant_unanswered_call": [("user", "Write it."), ("call", [("w", "Write", {"content": prose(6, 300_000)})])],
    "long_ask": [("user", prose(7, 500_000))],
    "long_ask_in_parts": [("user", [prose(k, 60_000) for k in range(6)])],
    "long_answer": [("user", "Explain."), ("say", prose(8, 300_000)), ("user", "Shorter please.")],
}


@pytest.mark.parametrize("budget", [1000, 3000, 8000, 30_000])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("case", HARD)
def test_budget_is_a_ceiling_for_hard_endings(case, fmt, budget):
    h = build(session(12, seed=1) + HARD[case], fmt)
    r = run(h, fmt, budget)
    c = cost(r.messages)
    assert abs(r.stats.output_tokens - c) <= max(20, 0.05 * c), (r.stats.output_tokens, c)


@pytest.mark.parametrize("budget", [1000, 1500, 4000, 16_000])
@pytest.mark.parametrize("fmt", FORMATS)
def test_budget_is_a_ceiling_wherever_the_history_ends(fmt, budget):
    h = build(session(16, seed=2, images=True), fmt)
    for n in range(len(h) - 12, len(h) + 1):
        if fmt != "anthropic" and n < len(h) and (h[n].get("role") == "tool" or h[n].get("type") == "function_call_output"):
            continue  # never sent to a model: a parallel result is still missing
        run(h[:n], fmt, budget)


def test_arguments_that_are_not_json_are_within_the_ceiling():
    steps = session(12, seed=1) + [("user", "Patch it."), ("call", [("w", "apply_patch", "*** Begin Patch\n" + prose(9, 200_000))]), ("results", [("w", "done")])]
    for fmt in ("openai", "responses"):
        run(build(steps, fmt), fmt, 4000)


@pytest.mark.parametrize("fmt", FORMATS)
def test_clipped_json_arguments_are_still_json(fmt):
    for case in ("giant_tool_input", "tool_input_of_many_small_strings", "tool_input_of_many_numbers"):
        out = run(build(session(12, seed=1) + HARD[case], fmt), fmt, 3000).messages
        args = [m["arguments"] for m in out if m.get("type") == "function_call"]
        args += [tc["function"]["arguments"] for m in out for tc in m.get("tool_calls", ())]
        for a in args:
            assert isinstance(json.loads(a), dict)


@pytest.mark.parametrize("fmt", ["anthropic", "responses"])
@pytest.mark.parametrize("budget", [1000, 8000])
def test_thinking_is_never_altered(fmt, budget):
    steps = session(12, seed=3)
    for k in range(3):
        steps += [("user", f"Step {k}"), ("think", f"{k} plan: " + prose(k, 1500))] + parallel(2, 50_000, f"t{k}_")
    h = build(steps, fmt)
    out = run(h, fmt, budget).messages

    def thinking(ms):
        items = [m for m in ms if m.get("type") == "reasoning"]
        return items + [b for m in ms if isinstance(m.get("content"), list) for b in m["content"] if b["type"] == "thinking"]

    kept, original = thinking(out), thinking(h)
    assert kept and kept == original[-len(kept) :]


# --------------------------------------------------------- R1: images


def find_media(v):
    if isinstance(v, dict):
        if v.get("type") in MEDIA:
            return [v]
        return [x for y in v.values() for x in find_media(y)]
    return [x for y in v for x in find_media(y)] if isinstance(v, list) else []


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_dropped_image_leaves_its_ref(fmt):
    h = build(session(12, seed=1) + [("user", ["Which of these is right?"] + [("image", k) for k in range(12)])], fmt)
    r = run(h, fmt, 3000)
    mi, last = len(h) - 1, r.messages[-1]["content"]
    assert len(last) == 13 and last[0] == h[-1]["content"][0]
    dropped = 0
    for bi in range(1, 13):
        if last[bi] == h[-1]["content"][bi]:
            continue
        dropped += 1
        text = last[bi]["text"]
        assert f"m{mi}.{bi}" in text and len(text) < 200
        assert recall(r.archive, {"ref": f"m{mi}.{bi}"}).startswith(f"[m{mi}.{bi}]")
    assert dropped >= 10


@pytest.mark.parametrize("fmt", ["anthropic", "responses"])
def test_a_dropped_image_in_a_tool_result_leaves_its_ref(fmt):
    steps = [("user", "Look."), ("call", [("s", "Screenshot", {"url": "/a"})]), ("results", [("s", [("image", k) for k in range(5)])])]
    h = build(session(12, seed=1) + steps, fmt)
    r = run(h, fmt, 1000)
    last = r.messages[-1]
    assert find_media(last) == []
    assert f"m{len(h) - 1}.0" in dump(last)
    assert recall(r.archive, {"ref": f"m{len(h) - 1}.0"}).startswith(f"[m{len(h) - 1}.0]")


@pytest.mark.parametrize("fmt", FORMATS)
def test_an_image_that_fits_is_kept(fmt):
    ask = build(session(12, seed=1) + [("user", ["What is wrong here?", ("image", 77)])], fmt)
    assert run(ask, fmt, 8000).messages[-1] == ask[-1]
    steps = [("user", "Look."), ("call", [("s", "Screenshot", {"url": "/a"})]), ("results", [("s", ["loaded", ("image", 78)])])]
    shot = build(session(12, seed=1) + steps, fmt)
    assert run(shot, fmt, 8000).messages[-1] == shot[-1]


@pytest.mark.parametrize("fmt", ["anthropic", "responses"])
def test_clipping_the_text_of_a_result_keeps_its_image(fmt):
    steps = [("user", "Look."), ("call", [("s", "Screenshot", {"url": "/a"})]), ("results", [("s", [prose(1, 200_000), ("image", 78)])])]
    h = build(session(12, seed=1) + steps, fmt)
    last = run(h, fmt, 20_000).messages[-1]
    assert find_media(last) == find_media(h[-1])
    assert f"recall m{len(h) - 1}.0" in dump(last)


# ------------------------------------------------- R3: the budget is used


@pytest.fixture(scope="module")
def long_steps():
    return session(420, seed=4)


@pytest.mark.parametrize("fmt", FORMATS)
def test_the_budget_is_used(fmt, long_steps):
    h = build(long_steps, fmt)
    assert cost(h) > 300_000
    tails = []
    for budget in (4000, 20_000, 80_000):
        r = run(h, fmt, budget)
        assert cost(r.messages) >= 0.85 * budget, (budget, cost(r.messages))
        tails.append(r.stats.tail_messages)
        assert len(r.messages) == 2 + tails[-1]
    assert tails[0] < tails[1] < tails[2], tails


@pytest.mark.parametrize("cut", [1, 2, 3, 5, 9])
def test_the_budget_is_used_wherever_the_history_ends(cut, long_steps):
    h = build(long_steps[:-cut], "anthropic")
    for budget in (4000, 20_000, 50_000):
        c = cost(run(h, "anthropic", budget).messages)
        assert c >= 0.85 * budget, (budget, c)


@pytest.mark.parametrize("sizes", [(100, 200), (9000, 30_000)])
def test_the_budget_is_used_for_short_and_for_long_results(sizes):
    h = build(session(1500 if sizes[0] == 100 else 100, seed=5, sizes=sizes), "anthropic")
    for budget in (4000, 20_000, 50_000):
        assert cost(h) > 3 * budget
        c = cost(run(h, "anthropic", budget).messages)
        assert c >= 0.85 * budget, (budget, c)


# --------------------------------------------- R4: long recent results


def recent_reads(fmt):
    steps = session(170, seed=6, sizes=(1500, 4000, 7000))
    bodies = [prose(900 + k, n) for k, n in enumerate((6000, 9000, 12_000))]
    for k, body in enumerate(bodies):
        steps += [("call", [(f"r{k}", "Read", {"file_path": f"/repo/recent_{k}.py"})]), ("results", [(f"r{k}", body)])]
    return build(steps + [("say", "Read all three."), ("user", "Now fix the second one.")], fmt), bodies


def result_texts(messages):
    out = []
    for m in messages:
        if m.get("role") == "tool":
            out.append(m["content"])
        elif m.get("type") == "function_call_output":
            out.append(m["output"])
        elif isinstance(m.get("content"), list):
            out += [b["content"] for b in m["content"] if b["type"] == "tool_result"]
    return out


@pytest.mark.parametrize("fmt", FORMATS)
def test_fold_keeps_long_recent_results_whole(fmt):
    h, bodies = recent_reads(fmt)
    size = fold(h, window=10_000_000).tokens
    assert 70_000 < size * 0.7  # far over the budget of 80,000 when it folds
    # The trigger sits just under the size, so the fold falls on the newest message.
    r = fold(h, window=200_000, trigger=size - 2, budget=80_000, brief_tokens=0)
    assert r.compacted and r.sources[-1] == len(h) - 1
    kept = result_texts(r.messages)
    assert [b in kept for b in bodies] == [True] * 3


def test_fold_with_only_a_window_keeps_the_newest_long_results_whole():
    h = build(session(300, seed=7, sizes=(6000, 9000, 12_000)), "anthropic")
    lo, hi = 1, len(h)  # the shortest history that folds: its fold falls on its own last message
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if fold(h[:mid], window=200_000).compacted else (mid + 1, hi)
    r = fold(h[:lo], window=200_000, brief_tokens=0)
    assert r.compacted
    newest = result_texts(h[:lo])[-3:]
    kept = result_texts(r.messages)
    assert [b in kept for b in newest] == [True] * 3


@pytest.mark.parametrize("fmt", FORMATS)
def test_compact_keeps_or_clips_long_results_by_budget(fmt):
    h, bodies = recent_reads(fmt)
    big = result_texts(run(h, fmt, 80_000).messages)
    assert [b in big for b in bodies] == [True] * 3
    # At a small budget the newest result, still waiting for an answer, is kept clipped.
    h = h[:-2]
    small = result_texts(run(h, fmt, 4000).messages)
    assert small and bodies[-1] not in small
    assert len(small[-1]) < 12_000 and f"recall m{len(h) - 1}.0" in small[-1]


# ---------------------------------- R5: tail_block_chars and tail_share


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("cap,budget", [(500, 8000), (500, 60_000), (3000, 60_000), (20_000, 60_000)])
def test_tail_block_chars_is_obeyed(fmt, cap, budget):
    steps = session(120, seed=8, sizes=(300, 2500, 6000))
    bodies = [prose(70, 450), prose(71, 2900), prose(72, 19_000), prose(73, 40_000)]
    for k, body in enumerate(bodies):
        steps += [("call", [(f"r{k}", "Read", READ)]), ("results", [(f"r{k}", body)])]
    r = run(build(steps, fmt), fmt, budget, tail_block_chars=cap)
    originals = set(result_texts(r.archive.messages))
    kept = result_texts(r.messages)
    assert kept
    for text in kept:
        assert len(text) <= cap
        assert text in originals or (len(text) > 0.85 * cap and "recall m" in text)
    if budget == 60_000:
        assert len(kept) >= 4
        for text, body in zip(kept[-4:], bodies):
            assert (text == body) == (len(body) <= cap)


@pytest.mark.parametrize("fmt", FORMATS)
def test_tail_share_zero_is_valid_and_within_budget(fmt):
    h = build(session(60, seed=9), fmt)
    for n in (len(h), len(h) - 1, len(h) - 4):
        for budget in (1000, 8000, 30_000):
            run(h[:n], fmt, budget, tail_share=0)


# ------------------------------------------------ R6: plain English recall

NOISE = [
    "What is this for and how did it get here? The thing is what it was, and which of the ones did it is for the others to say.",
    "Is the file the one which was in the list of the files? It is, and that is what the rest of it was for.",
    "How the output of the step was made is not what the note is for; which is why the note was of the short kind.",
    "Did you see what the log was for? The log is of the run, and the run was the one for which it did what it does.",
    "The worker and the server and the upload are in the list, which is what the list is for. What did the list have?",
]


def noisy_archive(answers, fmt="anthropic", blocks=240, chatter=1):
    """Distractors full of filler words, with each answer at a known message.

    With ``chatter=40`` only every 40th block is chatter and the rest is code, so filler words are rare too.
    """
    msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Note {i}. {NOISE[i % len(NOISE)]} {NOISE[(i // 5) % len(NOISE)]}"} for i in range(blocks)]
    for i in range(blocks):
        if i % chatter:
            # Without the words the answers share with code, so that only one block really answers.
            msgs[i]["content"] = re.sub("server|upload|worker|retry|deploy", "item", prose(5000 + i, 700))
    at = {}
    for k, a in enumerate(answers):
        at[a] = 20 + 31 * k
        msgs[at[a]]["content"] = a
    return Archive(format=fmt, messages=msgs), at


def top_ref(text):
    m = REF.search(text.split("\n", 1)[1]) if "\n" in text else None
    assert m, text[:200]
    return int(m.group(1))


QUESTIONS = [
    ("What was the port that the dev server is listening on?", "The dev server listens on 8417."),
    ("How many retries did the upload worker get?", "upload worker: retry limit 7"),
    ("Which region did we choose for the backup bucket?", "Backup bucket goes to eu-north-1, region agreed with legal."),
    ("How is the session timeout configured?", "configure(session_timeout=1830)"),
    ("What is the name of the person who approved the migration?", "Migration approval: Priya, Tuesday."),
    ("Why did the deployment fail?", "Deploy failed: disk quota exceeded on node 4."),
]


@pytest.mark.parametrize("chatter", [1, 40])
@pytest.mark.parametrize("question,answer", QUESTIONS)
def test_a_plain_question_finds_its_answer(question, answer, chatter):
    archive, at = noisy_archive([a for _, a in QUESTIONS], chatter=chatter)
    out = recall(archive, {"query": question})
    assert top_ref(out) == at[answer], out[:600]
    assert answer in out


@pytest.mark.parametrize(
    "query,text",
    [
        ("retries", "Set a retry limit of 7."),
        ("retry", "It allows 7 retries."),
        ("configured", "Please configure 1830 seconds."),
        ("configure", "Configured to 1830 seconds."),
        ("listening", "It listens on 8417."),
        ("listens", "Listening on 8417."),
        ("caching", "We cached 12 pages."),
        ("stopped", "It stops at midnight."),
        ("policies", "One policy covers it."),
    ],
)
def test_other_forms_of_a_word_match(query, text):
    archive, at = noisy_archive([text])
    out = recall(archive, {"query": query})
    assert out.startswith("1 block match") and top_ref(out) == at[text], out[:300]


def test_exact_identifiers_beat_longer_and_related_names():
    texts = ["calls apply_rule_7 once", "calls apply_rule_79 once", "MAX_RETRIES = 5", "MAX_RETRY = 9", "getUser(id)", "getUsers(ids)"]
    archive, at = noisy_archive(texts)
    for query, text in (("apply_rule_7", texts[0]), ("apply_rule_79", texts[1]), ("MAX_RETRIES", texts[2]), ("MAX_RETRY", texts[3]), ("getUser", texts[4]), ("getUsers", texts[5])):
        assert top_ref(recall(archive, {"query": query})) == at[text], query
    assert top_ref(recall(archive, {"query": "where is apply_rule_7 used and what is it for?"})) == at[texts[0]]


def test_phrases_still_win():
    texts = ["connection reset by peer", "peer said: reset the connection, reset it by hand"]
    archive, at = noisy_archive(texts)
    assert top_ref(recall(archive, {"query": "connection reset by peer"})) == at[texts[0]]


@pytest.mark.parametrize("query", ["what is the", "how", "which of the", "What was it for?", "is"])
def test_a_query_of_only_filler_words_still_matches(query):
    archive, _ = noisy_archive([])
    assert re.match(r"\d+ blocks? match", recall(archive, {"query": query}))


@pytest.mark.parametrize(
    "query,text",
    [
        ("délai configuré passerelle", "Le délai de la passerelle est configuré à 45 s."),
        ("Zeitüberschreitung Größe", "Die Zeitüberschreitung hängt von der Größe ab: 45 s."),
        ("порт сервера", "Для сервера выбран порт 8417."),
        ("デプロイ ポート", "デプロイ先のポートは8417です。"),
        ("端口 服务器", "服务器的端口是8417。"),
        ("मंजूरी किसने", "मंजूरी किसने दी: प्रिया"),
    ],
)
def test_other_languages_still_work(query, text):
    archive, at = noisy_archive([text])
    out = recall(archive, {"query": query})
    assert top_ref(out) == at[text] and text in out


def test_plain_questions_work_on_a_compacted_session():
    steps = session(60, seed=10)
    steps[80:80] = [("user", "Note for later: the staging gateway listens on 8417.")]
    for fmt in FORMATS:
        r = compact(build(steps, fmt), budget=4000, force=True)
        assert "8417" in recall(r.archive, {"query": "Which port is the staging gateway listening on?"}), fmt


# --------------------------------------------- R7: foldback is frozen

FROZEN = {
    "anthropic-compact": "8d57737ce732aadaabdfe410",
    "anthropic-fold": "3a1a8364bf628424b4d00a27",
    "anthropic-recall": "ec93df256a41eed6c31b3e5c",
    "openai-compact": "472245ee55a7a00db3c9b620",
    "openai-fold": "663a6ef474d38f33e900b27f",
    "openai-recall": "f4ad0fb860320e4959c1189a",
    "responses-compact": "e8171ba938ba39729a42515d",
    "responses-fold": "d94f6dfb4989561dfe3b53ca",
    "responses-recall": "d34f64e728bd936122539778",
}


def sha(v):
    return hashlib.sha256(json.dumps(v, ensure_ascii=True).encode()).hexdigest()[:24]


def frozen_history(fmt):
    steps = session(30, seed=11, images=True)
    for case in ("screenshots_and_long_results", "giant_tool_input"):
        steps += HARD[case]
    return build(steps + [("say", "Both done."), ("user", ["And this?", ("image", 5), ("image", 6)])], fmt)


def frozen_output(fmt, part):
    h = frozen_history(fmt)
    if part == "compact":
        out = []
        for n in (len(h), len(h) - 1, len(h) - 2, len(h) - 5, 40):
            for kw in ({"budget": 1000}, {"budget": 8000}, {"budget": 30_000}, {"budget": 8000, "tail_block_chars": 500}, {"budget": 8000, "tail_share": 0}):
                r = compact(h[:n], force=True, profile="foldback", **kw)
                out.append([r.messages, r.digest, r.stats.to_dict()])
        return out
    if part == "fold":
        cache = FoldCache()
        out = []
        for n in range(20, len(h) + 1, 7):
            r = fold(h[:n], window=20_000, profile="foldback", cache=cache)
            out.append([r.messages, r.sources, r.tokens])
        return out
    a = Archive(format=fmt, messages=h)
    asks = [{"query": q} for q in ("what is the retry_parser for", "config", "retries", "which upload was it", "deploy_cache", "is", "zzz")]
    asks += [{"ref": f"m{len(h) - 1}"}, {"ref": "t3"}, {"ref": "m12.0", "offset": 50}]
    return [recall(a, q, profile="foldback") for q in asks]


@pytest.mark.parametrize("part", ["compact", "fold", "recall"])
@pytest.mark.parametrize("fmt", FORMATS)
def test_foldback_output_is_frozen(fmt, part):
    assert sha(frozen_output(fmt, part)) == FROZEN[f"{fmt}-{part}"]


# ------------------------------------------------- R8: stable output


@pytest.mark.parametrize("fmt", FORMATS)
def test_same_input_same_output_with_images(fmt):
    h = frozen_history(fmt)
    for budget in (1000, 8000, 40_000):
        a = compact(h, budget=budget, force=True)
        b = compact(copy.deepcopy(h), budget=budget, force=True)
        assert a.messages == b.messages and a.stats == b.stats
    one, two = fold(h, window=20_000, cache=FoldCache()), fold(copy.deepcopy(h), window=20_000, cache=FoldCache())
    assert one.compacted and one.messages == two.messages


@pytest.mark.parametrize("fmt", FORMATS)
def test_compacting_again_with_the_archive_gives_the_same_messages(fmt):
    h = frozen_history(fmt)
    first = compact(h[:60], budget=6000, force=True)
    again = compact(first.messages + h[60:], archive=first.archive, budget=6000, force=True)
    assert again.messages == compact(h, budget=6000, force=True).messages


@pytest.mark.parametrize("fmt", FORMATS)
def test_fold_only_appends_between_two_folds(fmt):
    h = build(session(60, seed=12, images=True), fmt)
    cache, prev, folds, same = FoldCache(), None, 0, 0
    for n in range(4, len(h) + 1):
        r = fold(h[:n], window=40_000, brief_tokens=0, cache=cache)
        if r.compacted:
            if prev is not None and prev.messages[1] == r.messages[1]:
                assert r.messages == prev.messages + [h[n - 1]]
                same += 1
            else:
                folds += 1
            prev = r
    assert folds >= 2 and same > 5 * folds, (folds, same)

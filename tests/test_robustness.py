"""Inputs real clients send that are easy to get wrong: SDK objects, media in tool results, broken Unicode,
reused call ids, parallel calls, system messages in the middle, hostile text and hostile recall requests."""
import copy
import dataclasses
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading

import pytest

from conftest import ROOT, agent_history
from flashfold import Archive, FoldCache, Store, compact, fold, load_archive, recall, save_archive
from test_budget_and_recall import FORMATS, HARD, REF, build, media, prose, session, top_ref

LONE = "\ud83d"  # half of an emoji, as left behind by a client that cuts text at 16-bit units
ALL_FORMATS = FORMATS + ("ai-sdk",)
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "tests")])}


# ------------------------------------------------------------- helpers


def to_ai_sdk(history):
    """An Anthropic history in the AI SDK's shape."""
    names, out = {}, []

    def output(c):
        if isinstance(c, str):
            return {"type": "text", "value": c}
        return {"type": "content", "value": [b if b["type"] == "text" else {"type": "media", "data": b["source"]["data"], "mediaType": "image/png"} for b in c]}

    for m in history:
        if isinstance(m["content"], str):
            out.append(m)
            continue
        parts = []
        for b in m["content"]:
            if b["type"] == "tool_use":
                names[b["id"]] = b["name"]
                parts.append({"type": "tool-call", "toolCallId": b["id"], "toolName": b["name"], "input": b["input"]})
            elif b["type"] == "tool_result":
                i = b["tool_use_id"]
                parts.append({"type": "tool-result", "toolCallId": i, "toolName": names[i], "output": output(b["content"])})
            else:
                parts.append(b)
        out.append({"role": "tool" if parts[0]["type"] == "tool-result" else m["role"], "content": parts})
    return out


def make(steps, fmt):
    return to_ai_sdk(build(steps, "anthropic")) if fmt == "ai-sdk" else build(steps, fmt)


BINARY = {"image", "image_url", "input_image", "document", "input_file", "file", "media", "computer_screenshot"}


def pieces(v):
    """Every text a model would read in a message, and None for each image or binary document."""
    if isinstance(v, str):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from pieces(x)
    elif isinstance(v, dict):
        t, source = v.get("type"), v.get("source")
        if t == "document" and source["type"] == "text":
            yield source["data"]
        elif t in BINARY:
            yield None
        elif t in ("tool_use", "tool-call"):
            yield json.dumps(v["input"], separators=(",", ":"), ensure_ascii=False)
        else:
            calls = [v] + [c["function"] for c in v.get("tool_calls") or ()]
            yield from (c["arguments"] for c in calls if "arguments" in c)
            for k in ("text", "content", "output", "value"):
                yield from pieces(v.get(k))


def body(messages):
    """The pieces of everything but the system messages, which are kept on top of the budget."""
    return [p for m in messages if m.get("role") not in ("system", "developer") for p in pieces(m)]


def size(messages, count=None):
    ps = body(messages)
    texts = [p for p in ps if p is not None]
    return (sum(map(count, texts)) if count else math.ceil(sum(map(len, texts)) / 4)) + 1000 * ps.count(None)


def holds(messages, text):
    return any(text in p for m in messages for p in pieces(m) if p)


def cpu_seconds(setup, statement, timeout=3):
    """CPU time of one statement in a process of its own, so that a slow regex can be stopped."""
    code = f"import time\n{setup}\nt = time.process_time()\n{statement}\nprint(time.process_time() - t)"
    try:
        r = subprocess.run([sys.executable, "-c", code], env=ENV, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f"not finished after {timeout} s")
    assert r.returncode == 0, r.stderr
    return float(r.stdout)


def test_the_measure_itself():
    h = make([("user", "a" * 40), ("call", [("c", "R", {"p": "b" * 32})]), ("results", [("c", ["c" * 80, ("image", 1)])])], "ai-sdk")
    assert size(h) == math.ceil((40 + len("On it.") + 40 + 80) / 4) + 1000
    assert size([{"role": "user", "content": [{"type": "document", "source": {"type": "text", "data": "d" * 400}}]}]) == 100
    assert size([{"role": "assistant", "content": None, "tool_calls": [{"function": {"arguments": "a" * 8}}]}], len) == 8


# ------------------------------------------------------ 1. SDK objects


class Model:
    """Shaped like a pydantic model."""

    def __init__(self, data):
        self.data = data

    def model_dump(self, mode="python", exclude_none=False):
        return copy.deepcopy(self.data)


class HasToDict:
    def __init__(self, data):
        self.data = data

    def to_dict(self):
        return copy.deepcopy(self.data)


def as_dataclass(data):
    return dataclasses.make_dataclass("Item", list(data))(**data)


KINDS = {"model_dump": Model, "to_dict": HasToDict, "dataclass": as_dataclass}


def plain(v):
    if isinstance(v, (Model, HasToDict)):
        return plain(v.data)
    if dataclasses.is_dataclass(v):
        return plain(dataclasses.asdict(v))
    if isinstance(v, list):
        return [plain(x) for x in v]
    return {k: plain(x) for k, x in v.items()} if isinstance(v, dict) else v


def objects(history, kind, where):
    """The history with whole messages as objects, or with dict messages that hold objects."""
    wrap, history = KINDS[kind], copy.deepcopy(history)
    if where == "messages":
        return [wrap(m) for m in history]
    for m in history:
        for key in ("content", "tool_calls", "output"):
            if isinstance(m.get(key), list):
                m[key] = [wrap(b) for b in m[key]]
    return history


@pytest.mark.parametrize("where", ["messages", "parts"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("fmt", FORMATS)
def test_objects_compact_like_dicts(fmt, kind, where):
    for case in ("screenshots_and_long_results", "giant_tool_input", "long_ask_in_parts"):
        h = build(session(12, seed=1, images=True) + HARD[case], fmt)
        objs = objects(h, kind, where)
        for budget in (1500, 8000):
            want = compact(h, budget=budget)
            got = compact(objs, budget=budget)
            assert size(plain(got.messages)) <= budget, case
            assert got.digest == want.digest, case
            assert plain(got.messages) == want.messages, case
            assert got.stats == want.stats
            for ref in ("t3", f"m{len(h) - 1}"):
                assert recall(got.archive, ref) == recall(want.archive, ref)
        assert plain(objs) == h, "the input was changed"


@pytest.mark.parametrize("where", ["messages", "parts"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("fmt", FORMATS)
def test_objects_fold_like_dicts_call_after_call(fmt, kind, where):
    h = build(session(24, seed=2, images=True), fmt)
    objs = objects(h, kind, where)
    a, b, folded = FoldCache(), FoldCache(), 0
    for n in range(6, len(h) + 1, 3):
        want = fold(h[:n], window=16_000, cache=a)
        got = fold(objs[:n], window=16_000, cache=b)
        assert (got.compacted, got.sources, got.tokens) == (want.compacted, want.sources, want.tokens)
        assert plain(got.messages) == want.messages
        folded += got.compacted
    assert folded > 5
    assert plain(objs) == h


# --------------------------------------- 2. media and documents in results


def text_document(text):
    return {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": text}, "title": "notes"}


def search_result(text):
    return {"type": "search_result", "source": "https://example.com/a", "title": "A page", "content": [{"type": "text", "text": text}]}


def looks(n, fmt, kind="image"):
    """n steps that each look at one image or document through a tool."""
    out = [{"role": "user", "content": "Check every page."}]
    for k in range(n):
        i, args, said = f"look{k}", {"url": f"/page/{k}"}, f"page {k} loaded"
        if fmt == "anthropic":
            out.append({"role": "assistant", "content": [{"type": "tool_use", "id": i, "name": "Look", "input": args}]})
            out.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": [{"type": "text", "text": said}, media((kind, k), fmt)]}]})
        elif fmt == "openai":
            out.append({"role": "assistant", "content": None, "tool_calls": [{"id": i, "type": "function", "function": {"name": "Look", "arguments": json.dumps(args)}}]})
            out.append({"role": "tool", "tool_call_id": i, "content": [{"type": "text", "text": said}, media((kind, k), fmt)]})
        elif fmt == "responses":
            out.append({"type": "function_call", "call_id": i, "name": "Look", "arguments": json.dumps(args)})
            out.append({"type": "function_call_output", "call_id": i, "output": [{"type": "input_text", "text": said}, media((kind, k), fmt)]})
        elif fmt == "computer":
            out.append({"type": "computer_call", "id": "cu_" + i, "call_id": i, "action": {"type": "click", "x": k, "y": 2}, "pending_safety_checks": [], "status": "completed"})
            out.append({"type": "computer_call_output", "call_id": i, "output": {"type": "computer_screenshot", "image_url": "data:image/png;base64," + "QUJD" * 5000}})
        else:
            mime = "image/png" if kind == "image" else "application/pdf"
            value = [{"type": "text", "text": said}, {"type": "media", "data": "QUJD" * 5000, "mediaType": mime}]
            out.append({"role": "assistant", "content": [{"type": "tool-call", "toolCallId": i, "toolName": "Look", "input": args}]})
            out.append({"role": "tool", "content": [{"type": "tool-result", "toolCallId": i, "toolName": "Look", "output": {"type": "content", "value": value}}]})
    return out


LOOKS = [(f, k) for f in ALL_FORMATS for k in ("image", "document")] + [("computer", "image")]


@pytest.mark.parametrize("fmt,kind", LOOKS)
def test_media_in_tool_results_count_towards_the_limit(fmt, kind):
    few, many = looks(6, fmt, kind), looks(12, fmt, kind)
    r = compact(few, budget=8000)
    assert not r.stats.compacted and r.messages == few
    r = compact(many, budget=8000)
    assert r.stats.compacted and size(r.messages) <= 8000
    options = {"window": 20_000, "trigger": 8000, "budget": 5000}
    r = fold(few, cache=FoldCache(), **options)
    assert not r.compacted and r.messages == few and 6000 <= r.tokens < 7000
    r = fold(many, cache=FoldCache(), **options)
    assert r.compacted and size(r.messages) <= 9000


@pytest.mark.parametrize("budget", [2000, 4000, 8000])
def test_a_computer_screenshot_is_kept_as_it_is_or_folded_with_its_call(budget):
    h = looks(12, "computer")
    for n in range(3, len(h) + 1, 2):
        out = compact(h[:n], budget=budget, force=True).messages
        assert size(out) <= budget
        kept = [m for m in out if m.get("type") == "computer_call_output"]
        assert all(m in h for m in kept)
        assert {m["call_id"] for m in kept} == {m["call_id"] for m in out if m.get("type") == "computer_call"}


IMAGE_PARTS = {
    "image_url": {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "QUJD" * 3000}},
    "image": {"type": "image", "base64": "QUJD" * 3000, "mime_type": "image/png"},
}


@pytest.mark.parametrize("part", IMAGE_PARTS)
@pytest.mark.parametrize("said", ["short", "long"])
def test_langchain_tool_messages_keep_their_images(part, said):
    pytest.importorskip("langchain")
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from flashfold.langchain import FoldMiddleware
    from test_langchain import Scripted, run_shell

    image, text = IMAGE_PARTS[part], "page loaded" if said == "short" else prose(1, 60_000)
    history = [HumanMessage("Check every page.")]
    for k in range(30):
        history.append(AIMessage(content="", tool_calls=[{"id": f"c{k}", "name": "run_shell", "args": {"command": f"shot {k}"}, "type": "tool_call"}]))
        history.append(ToolMessage(content=[{"type": "text", "text": text if k == 29 else "page loaded"}, image], tool_call_id=f"c{k}"))
    model = Scripted(replies=[AIMessage("done")], seen=[])
    create_agent(model, tools=[run_shell], middleware=[FoldMiddleware(window=20_000)]).invoke({"messages": history})
    sent = model.seen[0]
    assert len(sent) < len(history)  # 30 images do not fit 20,000 tokens
    results = [m for m in sent if isinstance(m, ToolMessage)]
    assert image in results[-1].content
    assert all(image in m.content or REF.search(str(m.content)) for m in results), "an image is gone without a word"
    assert sum(len(str(m.content)) - 12_000 for m in results) / 3 + 1000 * len(results) < 20_000


TEXT_BLOCKS = {"document": text_document, "search_result": search_result}


@pytest.mark.parametrize("inside", ["message", "tool_result"])
@pytest.mark.parametrize("block", TEXT_BLOCKS)
def test_text_documents_and_search_results_count_by_length_and_are_found(block, inside):
    def history(texts):
        h = [{"role": "system", "content": "You are a librarian."}]
        for k, text in enumerate(texts):
            part = TEXT_BLOCKS[block](text)
            if inside == "message":
                h += [{"role": "user", "content": [{"type": "text", "text": f"Read part {k}."}, part]}, {"role": "assistant", "content": f"Read part {k} now."}]
            else:
                h.append({"role": "user", "content": f"Read part {k}."})
                h.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"d{k}", "name": "Fetch", "input": {"part": k}}]})
                h.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"d{k}", "content": [part]}]})
        return h

    small = history(["A short note."] * 12)
    assert not compact(small, budget=2000).stats.compacted
    assert fold(small, window=1_000_000).tokens < 1500
    texts = [prose(k, 9000) for k in range(8)]
    texts[2] += "\nThe zanzibar gateway listens on 8417."
    h = history(texts)
    assert abs(fold(h, window=1_000_000).tokens - 24_000) < 1200
    r = compact(h, budget=6000)
    assert r.stats.compacted and size(r.messages) <= 6000
    assert "listens on 8417" in recall(r.archive, {"query": "zanzibar gateway"})
    for one in (history([prose(9, 100_000)]), history([prose(9, 100_000)])[: 2 if inside == "message" else None]):
        assert size(compact(one, budget=6000).messages) <= 6000


def middle_system(fmt):
    h = make(session(30, seed=13), fmt)
    for k, at in enumerate((25, 60, 100)):
        h.insert(at, {"role": "system" if k % 2 else "developer", "content": f"Mode change {k}: answer briefly."})
    return h


TAGGED = (
    "<system-reminder>Today is Monday.</system-reminder>\nFix the <b>parser</b> please. "
    '<task-notification id="7">job <a-b>nested</a-b> done</task-notification> Then run the tests.<ide_selection/>'
    "\n<user-note>one</user-note> and <user-note>two</user-note>. Keep a < b as it is."
)
FROZEN_INPUTS = {
    "looks-anthropic": lambda: looks(30, "anthropic", "document"),
    "looks-openai": lambda: looks(30, "openai"),
    "looks-responses": lambda: looks(30, "responses"),
    "looks-computer": lambda: looks(30, "computer"),
    "looks-ai-sdk": lambda: looks(30, "ai-sdk"),
    "texts": lambda: agent_history(20)
    + [m for k in range(6) for m in ({"role": "user", "content": [text_document(prose(k, 3000)), search_result(prose(k + 9, 3000))]}, {"role": "assistant", "content": f"Read {k}."})],
    "middle-system": lambda: middle_system("openai"),
    "tags": lambda: [m for k in range(12) for m in ({"role": "user", "content": f"{k}: {TAGGED}"}, {"role": "assistant", "content": prose(k, 2000)})],
}
# Taken from flashfold 0.1.3, whose foldback profile is byte for byte what foldback writes.
FROZEN = {
    "looks-anthropic": "bbcabef8cf4d51db207134d5",
    "looks-openai": "a4bd840618000f7a4905ae7a",
    "looks-responses": "4ab04b349451e5ffb160c867",
    "looks-computer": "f41a9570e8c91d5691493901",
    "looks-ai-sdk": "c1122126142ea9567d29cae2",
    "texts": "813d0c6fa25387aa6c6f6355",
    "middle-system": "9576a3e8dc4e4271c28fff9c",
    "tags": "dc42ae1e3bbb3a3214eca0f0",
}


@pytest.mark.parametrize("name", FROZEN_INPUTS)
def test_the_foldback_profile_is_unchanged(name):
    h, out = FROZEN_INPUTS[name](), []
    for n in (len(h), len(h) - 1, len(h) * 2 // 3):
        for budget in (1000, 6000):
            r = compact(h[:n], budget=budget, profile="foldback")
            out.append([r.messages, r.digest, r.stats.to_dict()])
        r = fold(h[:n], window=6000, profile="foldback", cache=FoldCache())
        out.append([r.messages, r.sources, r.tokens])
    archive = Archive(format=r.archive.format, messages=h)
    out += [recall(archive, q, profile="foldback") for q in ("parser tests", "page loaded", "t2", "m7", "m7.0")]
    assert hashlib.sha256(json.dumps(out).encode()).hexdigest()[:24] == FROZEN[name]


# ------------------------------------------------------ 3. broken Unicode


def broken_history(fmt):
    steps = [("user", f"Fix the parser {LONE} today."), ("call", [("x", "Bash", {"command": f"echo {LONE} marker_in_call"})])]
    steps += [("results", [("x", f"marker_in_result {LONE}\nerror: bad {LONE} byte")]), ("say", f"marker_in_answer {LONE}")]
    h = make(session(14, seed=3) + steps + session(14, seed=4), fmt)
    h = [m for i, m in enumerate(h) if i == 0 or m.get("role") != "system"]
    h[0] = {"role": "system", "content": f"Be brief {LONE}"}
    return h


@pytest.mark.parametrize("fmt", ALL_FORMATS)
def test_half_an_emoji_anywhere_does_no_harm(fmt):
    h = broken_history(fmt)
    r = compact(h, budget=3000)
    assert r.stats.compacted and size(r.messages) <= 3000
    f = fold(h, window=8000, cache=FoldCache())
    assert f.compacted
    for archive in (r.archive, f.archive, load_archive(save_archive(r.archive)), load_archive(save_archive(r.archive, gzip=True))):
        assert archive.messages == h
        for word in ("marker_in_call", "marker_in_result", "marker_in_answer"):
            assert word in recall(archive, {"query": f"{word} {LONE}"})
    with Store() as s:
        s.save("a", h)
        assert s.archive("a").messages == h
        assert {hit.session for hit in s.search("marker_in_result")} == {"a"}
        assert s.search(f"marker_in_answer {LONE}")
        assert "marker_in_call" in s.recall("a", {"query": "marker_in_call"})


# ------------------------------------------------------ 4. reused call ids


def reused(v):
    """The same messages from a client that numbers its calls from 0 in every step."""
    return json.loads(re.sub(r'"c\d+_\d+_(\d)"', r'"call_\1"', json.dumps(v)))


@pytest.mark.parametrize("fmt", ALL_FORMATS)
def test_call_ids_reused_in_every_step(fmt):
    h = make(session(40, seed=5), fmt)
    again = reused(h)
    assert again != h
    for n in (len(h), len(h) - 1, len(h) - 4):
        for options in ({"budget": 2000}, {"budget": 8000}, {"budget": 8000, "tail_share": 0}):
            want = compact(h[:n], **options)
            got = compact(again[:n], **options)
            assert size(got.messages) <= options["budget"]
            assert got.stats.turns == want.stats.turns > 20  # the older steps are in the digest
            assert got.digest == want.digest
            assert got.messages == reused(want.messages)
    want, got = (fold(x, window=12_000, cache=FoldCache()) for x in (h, again))
    assert got.sources == want.sources and got.messages == reused(want.messages)
    for i in range(0, len(h), 7):
        assert recall(got.archive, f"m{i}") == recall(want.archive, f"m{i}")


# ------------------------------------------------- 5. parallel calls, Responses


def parallel_session(turns, think, long_input):
    steps = []
    for t in range(turns):
        steps.append(("user", f"Turn {t}: compare the three modules."))
        for r in range(2):
            ids = [f"p{t}_{r}_{k}" for k in range(3)]
            steps += [("think", f"{t}.{r} plan")] if think else []
            steps.append(("call", [(i, "Edit", {"file_path": f"/repo/{i}.py", "text": prose(k, long_input * ((t + k) % 3))}) for k, i in enumerate(ids)]))
            steps.append(("results", [(i, prose(t * 10 + k, 200 + 450 * ((t + k + r) % 4))) for k, i in enumerate(ids)]))
        steps.append(("say", f"Turn {t} is done."))
    return build(steps, "responses")


def check_pairs(out, history):
    calls = [m["call_id"] for m in out if m.get("type") == "function_call"]
    answers = [m["call_id"] for m in out if m.get("type") == "function_call_output"]
    answered = {m["call_id"] for m in history if m.get("type") == "function_call_output"}
    assert set(answers) <= set(calls), "an output without its call"
    assert set(calls) & answered <= set(answers), "a call lost its output"
    assert len(set(calls)) == len(calls) and len(set(answers)) == len(answers)
    where = {(m["type"], m["call_id"]): i for i, m in enumerate(out) if "call_id" in m}
    assert all(where["function_call", c] < where["function_call_output", c] for c in answers)


@pytest.mark.parametrize("think", [False, True])
@pytest.mark.parametrize("long_input", [0, 1500])
@pytest.mark.parametrize("share", [{}, {"tail_share": 0}])
def test_parallel_calls_and_their_outputs_stay_together(share, long_input, think):
    h = parallel_session(9, think, long_input)
    cache, waiting, folded = FoldCache(), set(), 0
    for n, m in enumerate(h, 1):
        if m.get("type") == "function_call":
            waiting.add(m["call_id"])
        waiting.discard(m["call_id"] if m.get("type") == "function_call_output" else None)
        if n < 4 or waiting or m.get("type") == "reasoning":
            continue  # a client sends nothing yet
        for budget in (1000, 4000):
            check_pairs(compact(h[:n], budget=budget, force=True, **share).messages, h[:n])
        for window in (4000, 9000):
            r = fold(h[:n], window=window, cache=cache, **share)
            check_pairs(r.messages, h[:n])
            folded += r.compacted
    assert folded > 20


# --------------------------------------------------- 8. hostile text


def bash(command):
    return [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "z", "name": "Bash", "input": {"command": command}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "z", "content": "ok"}]},
    ]


def said(text):
    return [{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}]


HOSTILE = {
    "unclosed_tags": lambda: said("<a-b> " * 34_000),
    "unclosed_tags_of_many_names": lambda: said("".join(f"<a-{i}>" for i in range(24_000))),
    "tags_without_an_end": lambda: said("<a-b " * 40_000),
    "brief_openers": lambda: said("<flashfold-brief>" * 12_000),
    "foldback_brief_openers": lambda: said("<foldback-brief>" * 12_500),
    "heredocs": lambda: bash("cat <<EOF\n" * 20_000),
    "heredocs_of_many_names": lambda: bash("".join(f"cat <<'E{i}'\n" for i in range(14_000))),
}


@pytest.mark.parametrize("case", HOSTILE)
def test_hostile_text_is_fast(case):
    setup = (
        "from flashfold import FoldCache, compact, fold, recall\nfrom conftest import agent_history\nfrom test_robustness import HOSTILE\n"
        f"h = agent_history(10) + HOSTILE[{case!r}]() + agent_history(5)[1:]"
    )
    assert cpu_seconds(setup, "r = compact(h, budget=2000)") < 1
    assert cpu_seconds(setup, "fold(h, window=8000, cache=FoldCache())") < 1
    assert cpu_seconds(setup + "\nr = compact(h, budget=10**9)", "recall(r.archive, 't2')") < 1


def test_what_a_person_typed_around_tags_is_still_read():
    h = said("<system-reminder>hidden_reminder</system-reminder> Rename visible_name. <a-b> left_open too") + agent_history(20)[1:]
    digest = compact(h, budget=3000).digest
    assert "visible_name" in digest and "left_open" in digest
    assert "hidden_reminder" not in digest


# ------------------------------------------- 9. a large system message


@pytest.mark.parametrize("fmt", ["anthropic", "openai"])
def test_folding_with_a_large_system_message_keeps_the_prefix(fmt):
    h = build(session(45, seed=6, sizes=(900, 1500, 2100)), fmt)
    h[0] = {"role": "system", "content": prose(1, 36_000)}  # 12,000 tokens of a 32,000 window
    cache, prev, calls, kept, digests = FoldCache(), None, 0, 0, set()
    for n in range(4, len(h) + 1):
        r = fold(h[:n], window=32_000, cache=cache)
        assert r.messages[0] == h[0]
        assert r.tokens <= 32_000 and (size(r.messages) * 4 + 36_000) / 3 <= 32_000
        if r.compacted:
            digests.add(r.messages[1]["content"])
            if prev is not None:
                calls += 1
                kept += r.messages[: len(prev)] == prev
            prev = r.messages
    assert calls > 40
    assert kept > 0.7 * calls, f"{kept} of {calls} calls kept the prefix"
    assert len(digests) < 0.2 * calls, f"compacted {len(digests)} times in {calls} calls"


# ------------------------------------- 10. system messages in the middle

MIDDLE = [
    ("system", "From now on, answer in French.\nNever touch the quokka_ledger table."),
    ("developer", "Deploy freeze until Friday: numbat_release is off limits. " + prose(77, 3000)),
    ("system", "The wombat_flag feature is on for this user."),
]


@pytest.mark.parametrize("fmt", ALL_FORMATS)
def test_system_messages_in_the_middle_are_kept_word_for_word(fmt):
    h = make(session(40, seed=7), fmt)
    asks = [i for i, m in enumerate(h) if m.get("role") == "user" and "Turn" in str(m["content"])[:9]]
    at = [asks[4], asks[20] + 1, asks[38] + 2]  # each is the index in the new history
    for i, (role, text) in zip(at, MIDDLE):
        h.insert(i, {"role": role, "content": text})
    whole = compact(h, budget=5000, format=fmt)
    first = compact(h[: at[2] - 3], budget=5000, format=fmt)
    assert whole.stats.compacted and first.stats.compacted
    folded = fold(h, window=12_000, cache=FoldCache(), format=fmt)
    again = compact(first.messages + h[at[2] - 3 :], archive=first.archive, budget=5000, format=fmt)
    for out in (whole, folded, again):
        for i, (_, text) in zip(at, MIDDLE):
            assert holds(out.messages, text), text[:40]
            found = recall(out.archive, {"query": re.search(r"\w+_\w+", text).group()})
            assert top_ref(found) == i and text[:40] in found
    assert again.messages == whole.messages


# ------------------------------------------------ 11. compacting again


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_changed_system_prompt_is_the_one_sent(fmt):
    h = build(session(30, seed=8), fmt)
    first = compact(h[:60], budget=4000)
    new = {"role": "system", "content": "You are a reviewer now. Do not edit files."}
    extra = {"role": "developer" if fmt != "anthropic" else "system", "content": "Answer in one line."}
    for head in ([new], [new, extra]):
        second = compact(head + first.messages[1:] + h[60:80], archive=first.archive, budget=4000)
        assert second.messages[: len(head)] == head and not holds(second.messages, h[0]["content"])
        third = compact(second.messages + h[80:], archive=second.archive, budget=4000)
        assert third.messages[: len(head)] == head and not holds(third.messages, h[0]["content"])
        if len(head) == 1:
            assert third.messages == compact(head + h[1:], budget=4000).messages


def test_an_archive_of_another_conversation_is_refused():
    h, other = agent_history(40, seed=1), agent_history(40, seed=2)
    first = compact(h[:100], budget=1500)
    more = first.messages + h[100:]
    wrong = {"longer": other, "same length": other[:100], "older": h[:60], "empty": []}
    accepted = []
    for name, messages in wrong.items():
        try:
            compact(more, archive=Archive(format="anthropic", messages=messages), budget=1500)
            accepted.append(name)
        except ValueError:
            pass
    assert not accepted
    compact(more, archive=first.archive, budget=1500)  # its own is fine


@pytest.mark.parametrize("share", [{}, {"tail_share": 0}])
@pytest.mark.parametrize("fmt", FORMATS)
def test_compacting_again_and_again_equals_compacting_once(fmt, share):
    h = build(session(40, seed=9, images=True), fmt)
    archive, messages, was = None, [], 0
    # The first round fits its budget, so its archive comes with messages that hold no digest.
    for n in (5, 50, 51, 90, len(h)):
        r = compact(messages + h[was:n], archive=archive, budget=5000, **share)
        assert r.messages == compact(h[:n], budget=5000, **share).messages
        assert r.archive.messages == h[:n]
        messages, archive, was = json.loads(json.dumps(r.messages)), load_archive(save_archive(r.archive)), n


# ------------------------------------------------------------ 14. recall


def archive_of(*texts):
    return Archive(format="anthropic", messages=[{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(texts)])


@pytest.mark.parametrize(
    "query,text",
    [
        ("Look in config.yaml.", "The port is set in config.yaml on line 3."),
        ("Is it config.yaml?", "The port is set in config.yaml: line 3."),
        ("see src/app/main.py, please.", "Edited src/app/main.py today."),
        ("config.yaml", "Look in config.yaml."),
        ("retry-limit", "The retry limit is 7."),
        ("retry limit", "Set retry-limit to 7."),
        ("Retry-Limit.", "The retry limit is 7."),
    ],
)
def test_punctuation_does_not_hide_a_match(query, text):
    a = archive_of("Nothing here.", "Nor here, look elsewhere.", text, "Look at the other things.", "The end.")
    out = recall(a, {"query": query})
    assert re.match(r"\d+ blocks? match", out) and top_ref(out) == 2, out


def test_retry_is_not_retrieve():
    assert recall(archive_of("We retrieve the rows.", "It retrieves and retrieved."), "retry").startswith("Nothing")
    a = archive_of("We retrieve the rows.", "It retries twice.", "Retrying now.", "It retried.", "Retry!")
    assert recall(a, "retry").startswith("4 blocks match")


HUGE = "9" * 5000
HOSTILE_REQUESTS = [{"ref": r} for r in (f"m{HUGE}", f"t{HUGE}", f"m1.{HUGE}", "m-1", "t0", "m1.-1", "m٣", "m1.2.3", LONE, "\0", 5, 1.5, ["m1"], {"m": 1}, b"m1", True)]
HOSTILE_REQUESTS += [
    {**base, key: value}
    for base in ({"ref": "m1.0"}, {"query": "parser"})
    for key in ("offset", "maxChars", "max_chars")
    for value in (10**400, -(10**400), -5, float("nan"), float("inf"), -float("inf"), HUGE, "abc", "", [], {}, None, True, b"1", object())
]
HOSTILE_REQUESTS += [{"query": q} for q in (5, ["parser"], {"a": 1}, b"parser", HUGE, LONE, "\0", "((((", "*" * 3000)]
HOSTILE_REQUESTS += [5, 1.5, [], ["m1"], object(), b"m1", f"m{HUGE}", "", {}, {1: 2}, {"ref": None, "query": None}]


@pytest.mark.parametrize("profile", ["flashfold", "foldback"])
def test_hostile_requests_get_an_answer(profile):
    a = archive_of("Fix the parser.", "The parser is fixed. " * 40)
    for request in HOSTILE_REQUESTS:
        try:
            out = recall(a, request, profile=profile)
        except Exception as e:
            pytest.fail(f"{str(request)[:60]} raised {type(e).__name__}: {str(e)[:80]}")
        assert isinstance(out, str) and out
    for key in ("offset", "max_chars"):
        assert isinstance(recall(a, ref="m1.0", profile=profile, **{key: 10**400}), str)
    assert recall(a, {"ref": "m1.0", "offset": -5}) == recall(a, {"ref": "m1.0"})


def test_a_very_long_query_is_fast():
    setup = (
        "from flashfold import Archive, recall\nfrom test_budget_and_recall import prose\n"
        "a = Archive(format='anthropic', messages=[{'role': 'user' if i % 2 == 0 else 'assistant', 'content': prose(i, 400)} for i in range(4000)])\n"
        "q = ' '.join(f'term{i}' if i % 5 else f'{i * 2}' for i in range(5000)) + ' retry_parser'"
    )
    assert cpu_seconds(setup, "out = recall(a, {'query': q})\nassert 'match' in out", timeout=4) < 2


# --------------------------------------------------------- 15. FoldCache


def test_a_cache_shared_by_threads():
    histories = [agent_history(6, seed=k) for k in range(3)]
    windows = [100_000] * 9 + [1500]  # mostly plain size lookups, now and then a fold
    want = {(i, w): fold(h, window=w, cache=FoldCache()).messages for i, h in enumerate(histories) for w in set(windows)}
    cache, errors = FoldCache(max_messages=30, max_folds=1), []

    def work(k):
        try:
            for r in range(300):
                i, w = (k + r // 5) % 3, windows[r % 10]
                assert fold(histories[i], window=w, cache=cache).messages == want[i, w]
        except Exception as e:
            errors.append(repr(e))

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        threads = [threading.Thread(target=work, args=(k,)) for k in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    finally:
        sys.setswitchinterval(interval)
    assert not errors, errors[:3]


def test_counters_that_share_a_cache_never_mix():
    h, cache = agent_history(12), FoldCache()

    def counter(per):
        return lambda text: len(text) // per  # a new function each time, often at the address of the last one

    want = {per: fold(h, window=3000, count_tokens=counter(per), cache=FoldCache()) for per in (1, 2, 5, 50)}
    assert len({w.tokens for w in want.values()}) == 4
    for _ in range(5):
        for per, w in want.items():
            got = fold(h, window=3000, count_tokens=counter(per), cache=cache)
            assert (got.tokens, got.compacted, got.messages) == (w.tokens, w.compacted, w.messages), per
            gc.collect()


# ------------------------------------- 16. own counters, and odd user data

COUNTERS = {
    "half": lambda t: len(t) // 2,
    "characters": len,
    "code_is_dear": lambda t: sum(1 if not c.isalpha() else 0.25 for c in t).__ceil__(),
}


@pytest.mark.parametrize("budget", [500, 1000, 3000, 12_000])
@pytest.mark.parametrize("counter", COUNTERS)
@pytest.mark.parametrize("fmt", FORMATS)
def test_an_own_counter_holds_the_budget(fmt, counter, budget):
    count = COUNTERS[counter]
    for ending in ([], HARD["giant_tool_input"], HARD["long_answer"], [("user", "Next: fix the parser.")]):
        r = compact(build(session(25, seed=10) + ending, fmt), budget=budget, count_tokens=count)
        assert r.stats.compacted and r.digest
        assert size(r.messages, count) <= budget


ODD = [
    {"$foldback": "bytes", "base64": "QUJD"},
    {"$foldback": "buffer", "base64": "QUJD", "more": 1},
    {"$foldback": "bytes", "base64": "not base64!"},
    {"$foldback": "note"},
    {"$foldback": {"$foldback": "bytes", "base64": "QUJD"}},
    {"$flashfold": "bytes", "$$foldback": 1},
]


@pytest.mark.parametrize("odd", ODD, ids=range(len(ODD)))
def test_user_data_that_looks_like_the_archive_format_comes_back(odd):
    h = agent_history(3) + bash("ls")
    h[-2]["content"][0]["input"] = {"payload": odd, "list": [odd]}
    h.append({"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b"\x89PNG"}}]})
    a = Archive(format="anthropic", messages=copy.deepcopy(h))
    assert load_archive(save_archive(a)).messages == h
    assert load_archive(save_archive(a, gzip=True)).messages == h
    with Store() as s:
        s.save("a", a)
        assert s.archive("a").messages == h


def test_bytes_in_archives_already_saved_still_load():
    text = '{"v":1,"format":"anthropic","messages":[{"role":"user","content":[{"type":"image","source":{"data":{"$foldback":"bytes","base64":"QUJD"}}}]}]}'
    a = load_archive(text)
    assert a.messages[0]["content"][0]["source"]["data"] == b"ABC"
    assert json.loads(save_archive(a)) == json.loads(text)

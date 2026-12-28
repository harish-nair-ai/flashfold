"""The Pi extension: the `pi-compact` and `pi-recall` commands, the extension that calls them, and the Pi package.

As for the Claude Code plugin, every test runs the real thing as a process on a session shaped like the ones Pi keeps:
the command line, and the extension in node with a stand-in for Pi that starts real processes."""
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch

import pytest
from conftest import ROOT
from test_claude_plugin import env_of as env_without_places
from test_claude_plugin import (  # noqa: F401  (home, path and plugin are fixtures)
    REQUEST,
    SRC,
    home,
    loaded,
    needs_node,
    numbered_refs,
    numbers,
    path,
    plugin,
    posix,
    refused,
    run,
    tools,
)

#: A home folder that is not there, so that nothing reads the real one or writes to it.
NOWHERE = ROOT / "no-such-home"

HARNESS = ROOT / "tests" / "pi_harness.mjs"
PACKAGE = ROOT / "package.json"
TOOL = "flashfold_recall"
BASE64 = "iVBORw0KGgoAAAANSUhEUgAA" * 40


# ------------------------------------------------------------- a session, as Pi keeps it


class Session:
    """The entries of one session branch, in the shapes of Pi's session-manager.ts, messages.ts and ai/types.ts."""

    def __init__(self, system="You are an expert coding assistant."):
        self.entries, self.n = [], 0
        self.message("system", "", sections={"preamble": f"{system} SYSTEMPROMPT", "cwd": "/home/me/shop"},
                     toolsAdded=[{"name": "read", "description": "TOOLSCHEMA reads a file", "parameters": {"type": "object"}}])
        self.add("model_change", provider="anthropic", modelId="claude-sonnet-4-5")
        self.add("thinking_level_change", thinkingLevel="high")

    def add(self, type_, /, **fields):
        self.n += 1
        last = self.entries[-1]["id"] if self.entries else None
        self.entries.append({"type": type_, "id": f"{self.n * 2654435761 % 2**32:08x}", "parentId": last, "timestamp": "2026-12-28T15:28:15.000Z", **fields})
        return self.entries[-1]["id"]

    def message(self, role, content=None, **extra):
        body = {} if content is None else {"content": content}
        return self.add("message", message={"role": role, **body, **extra, "timestamp": 1798471695000})

    def user(self, text):
        return self.message("user", text if self.n % 2 else [{"type": "text", "text": text}])  # Pi writes both

    def reply(self, text="", calls=(), think=False, stop=None, **extra):
        content = [{"type": "thinking", "thinking": "SECRETTHOUGHT about it", "thinkingSignature": "THOUGHTSIGNATURE"}] if think else []
        content += [{"type": "text", "text": text, "textSignature": "TEXTSIGNATURE"}] if text else []
        content += [{"type": "toolCall", "id": i, "name": name, "arguments": given, "thoughtSignature": "CALLSIGNATURE"} for i, name, given in calls]
        usage = {"input": 9, "output": 9, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 18, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}}
        return self.message("assistant", content, api="anthropic-messages", provider="anthropic", model="claude-sonnet-4-5", usage=usage,
                            stopReason=stop or ("toolUse" if calls else "stop"), **extra)

    def result(self, i, name, text, error=False, more=()):
        return self.message("toolResult", [{"type": "text", "text": text}, *more], toolCallId=i, toolName=name, isError=error, details={"diff": "TOOLDETAILS"})

    def bash(self, command, output, **extra):
        return self.message("bashExecution", command=command, output=output, exitCode=0, cancelled=False, truncated=False, **extra)

    def compacted(self, summary, first_kept=None):
        """What Pi appends when a compaction stands. Without `first_kept` nothing before it was kept."""
        i = self.add("compaction", summary=summary, tokensBefore=90000, details={"by": "COMPACTIONDETAILS"}, fromHook=True,
                     systemMessage={"role": "system", "content": "", "sections": {"preamble": "SYSTEMPROMPT"}, "timestamp": 1798471695000})
        self.entries[-1]["firstKeptEntryId"] = first_kept or i
        return i

    def edit(self, target, content=None):
        """A later change to what the model sees of an entry. None leaves the entry out."""
        return self.add("context_edit", targetId=target, replacement=None if content is None else {"content": content})

    def work(self, first, turns, lines=12):
        """Turns that each hold their own number in what was asked, run, read and answered."""
        for t in range(first, first + turns):
            k = f"{t:04d}"
            self.user(f"TASK{k}: please fix handler_{k} in src/mod_{k}.py and keep the tests green.")
            self.reply(f"Reading the module for step {t}.", [(f"call_r{k}", "read", {"path": f"src/mod_{k}.py"})], think=True)
            self.result(f"call_r{k}", "read", "\n".join(f"{i:4d}  def handler_{k}_{i}(x): return x  # {'pad ' * 6}" for i in range(lines)))
            if t % 5 == 2:  # what Pi writes between messages
                self.add("model_change", provider="openai", modelId="gpt-5")
                self.add("usage", kind="cache_warm", provider="openai", model="gpt-5", usage={"input": 0, "output": 0})
                self.add("custom", customType="other-extension", data={"note": "CUSTOMSTATE"})
            self.reply("", [(f"call_a{k}", "bash", {"command": f"pytest tests/test_{k}.py"}), (f"call_b{k}", "grep", {"pattern": f"handler_{k}"})])
            self.result(f"call_a{k}", "bash", f"FAILED tests/test_{k}.py: ValueError: bad value {k}", error=t % 4 == 0)
            self.result(f"call_b{k}", "grep", f"src/mod_{k}.py:1:def handler_{k}")
            self.reply(f"DONE{k}: handler_{k} is fixed, 12 passed.", think=True)
        return self

    def at(self, turns):
        """The id Pi would keep from: the request that opens the last `turns` turns."""
        asked = [e["id"] for e in self.entries if e.get("type") == "message" and (e.get("message") or {}).get("role") == "user"]
        return asked[-turns]

    def until(self, first_kept):
        return self.entries[: next(i for i, e in enumerate(self.entries) if e["id"] == first_kept)]


def session(turns=40, **kw):
    return Session().work(0, turns, **kw)


# ------------------------------------------------------------- running the commands


def env_of(home=NOWHERE, **more):
    env = env_without_places(home, **more)
    return {k: v for k, v in env.items() if k in more or not k.startswith(("FLASHFOLD_", "PI_", "NODE_", "npm_"))}


def cli(command, ask, *args, env=None, **kw):
    stdin = ask if isinstance(ask, bytes) else json.dumps(ask).encode()
    return run([sys.executable, "-m", "flashfold", command, *args], stdin, env=env or env_of(PYTHONPATH=SRC), **kw)


def compact(s, first_kept, budget=None, instructions=None, **kw):
    ask = {"entries": s.entries, "firstKeptEntryId": first_kept, **({} if instructions is None else {"instructions": instructions})}
    r = cli("pi-compact", ask, *(() if budget is None else ("--budget", budget)), **kw)
    assert r.returncode == 0, r.err[-800:]
    out = json.loads(r.out)
    assert set(out) == {"digest", "tokens_before", "tokens_after"}
    assert isinstance(out["digest"], str) and out["digest"].strip()
    assert type(out["tokens_before"]) is int and type(out["tokens_after"]) is int and min(out["tokens_before"], out["tokens_after"]) > 0
    assert len(out["digest"]) <= (12000 if budget is None else budget) * 4 * 1.1
    return out


def recall(entries, env=None, **ask):
    r = cli("pi-recall", {"entries": entries, **ask}, env=env)
    assert r.returncode == 0, r.err[-800:]
    out = json.loads(r.out)
    assert set(out) == {"text"} and isinstance(out["text"], str) and out["text"].strip()
    return out["text"]


def some_refs(digest, least=8, most=8):
    """Refs of a digest that each speak of one numbered turn, from all over it: {ref: number}."""
    refs = numbered_refs(digest)
    assert len(refs) >= least and {r[0] for r in refs} == {"t", "m"}, refs
    out = {}
    for kind in "tm":
        these = [r for r in refs if r[0] == kind]
        out.update((r, refs[r]) for r in these[:: max(1, -(-len(these) * 2 // most))] + these[-1:])
    return out


def assert_refs_read_back(entries, *digests):
    asked = {(ref, number) for d in digests for ref, number in some_refs(d).items()}
    with ThreadPoolExecutor(8) as pool:
        for (ref, number), text in zip(asked, pool.map(lambda a: recall(entries, ref=a[0], maxChars=100000), asked)):
            assert numbers(text) == {number}, f"{ref} should read back turn {number}: {text[:200]}"


# ============================================================= 1. pi-compact


@pytest.mark.parametrize("budget, turns", [(1000, 40), (4000, 40), (12000, 150), (None, 150)])
def test_a_long_session_fits_the_budget(budget, turns):
    s = session(turns)
    out = compact(s, s.at(2), budget)
    assert out["tokens_after"] < out["tokens_before"] / 2
    assert len(out["digest"]) > (budget or 12000)  # and makes some use of it


def test_the_digest_covers_what_comes_before_the_cut_and_nothing_after():
    s = session(30)
    out = compact(s, s.at(5), 8000)
    assert numbers(out["digest"]) == {f"{t:04d}" for t in range(25)}


def test_a_larger_budget_says_more():
    s = session(60)
    sizes = [len(compact(s, s.at(3), b)["digest"]) for b in (1000, 4000, 10000)]
    assert sizes == sorted(sizes) and sizes[0] * 2 < sizes[-1]


def test_a_cut_in_the_middle_of_a_long_turn_keeps_the_request():
    """Pi cuts at an answer when one turn is larger than what it keeps. The request is then only in the digest."""
    s = session(8)
    s.user(REQUEST)
    cut = None
    for i in range(60):
        answer = s.reply(f"Step {i}.", [(f"call_w{i}", "bash", {"command": f"step {i}"})])
        s.result(f"call_w{i}", "bash", f"output {i} " + "w" * 1200)
        cut = answer if i == 50 else cut
    digest = compact(s, cut, 5000)["digest"]
    for part in ("BEGINQ", "MIDDLEQ", "ENDQ"):
        assert part in digest


def test_a_cut_at_an_entry_that_is_not_a_message():
    """Pi moves the cut back over entries the model does not see, so the first one kept can be of any type."""
    s = Session().work(0, 12)
    for add in (lambda: s.add("model_change", provider="openai", modelId="gpt-5"), lambda: s.add("label", targetId=s.entries[3]["id"], label="here"),
                lambda: s.edit(s.entries[-2]["id"], "edited"), lambda: s.add("session_info", name="shop")):
        cut = add()
        assert numbers(compact(s, cut, 8000)["digest"]) == {f"{t:04d}" for t in range(12)}
    s.work(12, 3)
    assert numbers(compact(s, cut, 8000)["digest"]) == {f"{t:04d}" for t in range(12)}


# ------------------------------------------------------ one compaction after another


def test_a_second_digest_is_built_from_the_originals():
    s = session(20)
    kept = s.at(3)
    one = compact(s, kept, 6000)
    s.compacted(one["digest"] + "\nONLY-IN-THE-OLD-DIGEST quokka", kept)
    s.work(20, 10)
    two = compact(s, s.at(3), 8000)["digest"]
    assert "ONLY-IN-THE-OLD-DIGEST" not in two and "COMPACTIONDETAILS" not in two
    assert numbers(two) == {f"{t:04d}" for t in range(27)}
    for t in range(26):  # what an earlier compaction kept is still said only once; the newest request may be quoted on top
        assert two.count(f"TASK{t:04d}: please fix") <= 1


def test_a_second_digest_when_pi_wrote_the_first_summary_itself_and_kept_nothing():
    s = session(10)
    s.compacted("## Goal\nONLY-IN-THE-SUMMARY wombat")
    del s.entries[-1]["fromHook"]
    s.work(10, 6)
    digest = compact(s, s.at(2), 8000)["digest"]
    assert "ONLY-IN-THE-SUMMARY" not in digest
    assert numbers(digest) == {f"{t:04d}" for t in range(14)}


def test_a_cut_that_lies_before_the_last_compaction():
    """Little was said since, so part of what that one kept is kept again."""
    s = session(20)
    s.compacted("ONLY-IN-THE-OLD-DIGEST", s.at(8))
    s.work(20, 1)
    digest = compact(s, s.at(4), 8000)["digest"]
    assert numbers(digest) == {f"{t:04d}" for t in range(17)} and "ONLY-IN-THE-OLD-DIGEST" not in digest


def test_every_ref_holds_as_the_session_grows():
    s = session(30)
    digests = []
    for first in (30, 45):
        kept = s.at(3)
        digests.append(compact(s, kept, 6000)["digest"])
        assert_refs_read_back(s.entries, digests[-1])
        s.compacted(digests[-1], kept)
        s.work(first, 15)
    digests.append(compact(s, s.at(3), 6000)["digest"])
    s.work(60, 2)
    assert_refs_read_back(s.entries, *digests)


def test_refs_hold_when_an_earlier_message_is_edited_afterwards():
    """An edit is written at the end of the branch and changes how an entry far above it is seen, a request too."""
    s = session(30)
    first, sixth = s.at(30), s.at(25)
    one = compact(s, s.at(3), 6000)["digest"]
    s.edit(first)
    s.edit(sixth)
    s.edit(s.until(sixth)[-1]["id"], "shortened")  # the answer of the turn before
    s.work(30, 3)
    two = compact(s, s.at(3), 6000)["digest"]
    # Of the edited turns nothing is asked; every other line still leads where it says.
    asked = ["\n".join(line for line in d.splitlines() if not numbers(line) & {"0000", "0004", "0005"}) for d in (one, two)]
    assert_refs_read_back(s.entries, *asked)


# ------------------------------------------------------ every type of entry


def everything():
    """A short session with each type of entry and role Pi has."""
    s = Session()
    s.user("ASKED: look at the shop")
    s.message("user", [{"type": "text", "text": "PICTURED: this is the error"}, {"type": "image", "data": BASE64, "mimeType": "image/png"}])
    s.reply("ANSWERED: reading", [("call_1", "read", {"path": "src/till.py"}), ("call_2", "bash", {"command": "make receipts"})], think=True)
    s.result("call_1", "read", "def open_till(): RESULTED", more=[{"type": "image", "data": BASE64, "mimeType": "image/png"}])
    s.result("call_2", "bash", "the quokka said no", error=True)
    s.reply("", stop="error", errorMessage="overloaded")
    s.message("assistant", [{"type": "thinking", "thinking": "", "thinkingSignature": "THOUGHTSIGNATURE", "redacted": True}, {"type": "text", "text": "SPOKEN after thinking"}])
    s.message("system", "", sections={"skills": "SYSTEMPROMPT skills"}, toolsRemoved=[{"name": "write"}])
    s.bash("git log --shellshown", "SHELLOUTPUT three commits")
    s.bash("cat .env", "HIDDENOUTPUT the user ran this with !!", excludeFromContext=True)
    s.message("custom", "ROLECUSTOM from an extension", customType="notes", display=True, details={"x": "TOOLDETAILS"})
    s.add("custom_message", customType="notes", content="INJECTED by an extension", display=False, details={"x": "TOOLDETAILS"})
    s.add("custom_message", customType="notes", content=[{"type": "text", "text": "INJECTEDLIST"}, {"type": "image", "data": BASE64, "mimeType": "image/png"}], display=True)
    s.add("custom", customType="state", data={"note": "CUSTOMSTATE"})
    s.add("branch_summary", fromId="0badcafe", summary="BRANCHED: tried another way and left it", details={"readFiles": ["TOOLDETAILS"]})
    s.add("label", targetId=s.entries[3]["id"], label="bookmark")
    s.add("label", targetId=s.entries[3]["id"])
    s.add("session_info", name="shop work")
    s.add("usage", kind="cache_warm", provider="anthropic", model="m", usage={"input": 0})
    s.edit(s.message("user", "OMITTED request"))
    s.edit(s.reply("BEFOREEDIT answer"), "AFTEREDIT answer")
    twice = s.user("FIRSTTEXT request")
    s.edit(twice)
    s.edit(twice, [{"type": "text", "text": "LASTTEXT request"}])
    late = s.user("LATEEDIT request")
    s.compacted("ONLY-IN-THE-SUMMARY")
    s.user("KEPT from here")
    s.edit(late)  # written among what is kept, about what is not
    return s


#: What the model saw, and what it did not see or Pi gives it again itself.
SEEN = ("ASKED", "PICTURED", "ANSWERED", "src/till.py", "make receipts", "quokka said no", "SPOKEN", "git log --shellshown", "ROLECUSTOM", "INJECTED by", "INJECTEDLIST",
        "BRANCHED", "AFTEREDIT", "LASTTEXT")
UNSEEN = ("SECRETTHOUGHT", "THOUGHTSIGNATURE", "TEXTSIGNATURE", "CALLSIGNATURE", BASE64[:24], "SYSTEMPROMPT", "TOOLSCHEMA", "HIDDENOUTPUT", "CUSTOMSTATE",
          "TOOLDETAILS", "COMPACTIONDETAILS", "OMITTED", "BEFOREEDIT", "FIRSTTEXT", "LATEEDIT", "ONLY-IN-THE-SUMMARY", "KEPT")


def test_every_type_of_entry_is_told_as_the_model_saw_it():
    s = everything()
    digest = compact(s, s.at(1))["digest"]
    assert [w for w in SEEN if w not in digest] == []
    assert [w for w in UNSEEN if w in digest] == []


def test_recall_finds_every_type_of_message_too():
    s = everything()
    with ThreadPoolExecutor(8) as pool:
        words = ("PICTURED", "RESULTED", "SHELLOUTPUT", "ROLECUSTOM", "INJECTED", "INJECTEDLIST", "BRANCHED", "KEPT")
        for word, text in zip(words, pool.map(lambda w: recall(s.entries, query=w), words)):
            assert word in text and BASE64[:24] not in text and "[m" in text
    assert "failed" in recall(s.entries, query="quokka said no")
    assert "the user ran this" not in recall(s.entries, query="HIDDENOUTPUT")  # !! keeps a command from the model


def test_images_never_reach_the_digest_or_recall():
    s = Session()
    for t in range(8):
        s.message("user", [{"type": "text", "text": f"TASK{t:04d}: compare"}, {"type": "image", "data": BASE64 * 50, "mimeType": "image/png"}])
        s.reply("", [(f"call_{t}", "read", {"path": f"shot_{t}.png"})])
        s.result(f"call_{t}", "read", "Read image file", more=[{"type": "image", "data": BASE64 * 50, "mimeType": "image/png"}])
        s.reply(f"DONE{t:04d}: same")
    digest = compact(s, s.at(1), 4000)["digest"]
    assert BASE64[:24] not in digest and "DONE0003" in digest
    for ref in numbered_refs(digest):
        assert BASE64[:24] not in recall(s.entries, ref=ref, maxChars=100000)


def test_a_huge_system_prompt_takes_nothing_from_the_digest():
    small, large = Session().work(0, 20), Session("rules " * 40000).work(0, 20)
    digests = [compact(s, s.at(2), 4000)["digest"] for s in (small, large)]
    assert numbers(digests[1]) == numbers(digests[0]) and "SYSTEMPROMPT" not in digests[1]


def test_entries_it_does_not_know_and_damaged_ones_are_passed_over():
    """Pi reads session files without checking them, and a newer Pi may write types of its own."""
    s = session(6)
    for odd in ({"type": "from_the_future", "payload": ["FUTURE"]}, {"type": "message"}, {"type": "message", "message": None}, {"type": "message", "message": {"role": "user", "content": None}},
                {"type": "message", "message": {"role": "assistant"}}, {"type": "message", "message": {"role": "toolResult", "content": None}}, {"type": "message", "message": {"role": "bashExecution"}},
                {"type": "message", "message": {"role": "martian", "content": "MARTIAN"}}, {"type": "message", "message": {"role": "assistant", "content": [None, 5, {"type": "hologram", "data": BASE64}, {"type": "toolCall"}]}},
                {"type": "custom_message"}, {"type": "branch_summary"}, {"type": "compaction"}, {"type": "context_edit"}, {"type": "context_edit", "targetId": "gone", "replacement": None}, {"type": None}, {}):
        i = s.add("x")
        s.entries[-1] = {"id": i, **odd}
    s.work(6, 4)
    digest = compact(s, s.at(2), 6000)["digest"]
    assert numbers(digest) == {f"{t:04d}" for t in range(8)} and BASE64[:24] not in digest
    assert_refs_read_back(s.entries, digest)


# ------------------------------------------------------ instructions


def test_instructions_reach_the_digest():
    s = session(40)
    plain, asked = compact(s, s.at(3), 4000), compact(s, s.at(3), 4000, "keep everything about the quokka migration")
    assert "quokka migration" in asked["digest"] and "quokka" not in plain["digest"]
    wanted = compact(s, s.at(3), 1500, "keep what handler_0017_3 returns")["digest"]
    assert "def handler_0017_3" in wanted and "def handler_0017_3" not in compact(s, s.at(3), 1500)["digest"]


def test_empty_instructions_are_none():
    s = session(20)
    plain = compact(s, s.at(3), 3000)
    assert compact(s, s.at(3), 3000, "") == compact(s, s.at(3), 3000, "  \n") == plain
    r = cli("pi-compact", {"entries": s.entries, "firstKeptEntryId": s.at(3), "instructions": None}, "--budget", 3000)
    assert json.loads(r.out) == plain


def test_endless_instructions_do_not_break_the_budget():
    s = session(20)
    compact(s, s.at(3), 3000, "stress the quokka " * 8000)  # checks the size


# ============================================================= 2. pi-recall


def test_recall_by_query():
    s = session(20)
    text = recall(s.entries, query="ValueError bad value 0013")
    assert "bad value 0013" in text and re.search(r"\[m\d+", text)
    assert recall(s.entries, query="zebra crossing").strip()  # nothing found is an answer too


def test_recall_takes_a_ref_a_query_or_both():
    s = session(10)
    ref, number = next((r, n) for r, n in numbered_refs(compact(s, s.at(2), 4000)["digest"]).items() if r[0] == "m")
    by_ref = recall(s.entries, ref=ref)
    assert numbers(by_ref) == {number}
    # A model that has no use for a parameter often sends it empty.
    assert recall(s.entries, ref=ref, query="", maxChars=None) == recall(s.entries, ref=ref, query=None) == by_ref
    assert recall(s.entries, ref="", query="DONE0004") == recall(s.entries, ref=None, query="DONE0004") == recall(s.entries, query="DONE0004")
    assert recall(s.entries, ref=ref, query="handler")


def test_recall_minds_max_chars():
    s = Session()
    s.user("TASK0001: read it")
    s.reply("", [("call_1", "read", {"path": "big.log"})])
    s.result("call_1", "read", "a line of the big file\n" * 9000)
    short, long = (recall(s.entries, query="big file", maxChars=n) for n in (500, 20000))
    assert len(short) <= 750 < 5000 < len(long) <= 22000


def test_recall_of_a_ref_that_does_not_exist_says_so():
    s = session(3)
    for ref in ("m99999", "t99", "quokka"):
        assert not numbers(recall(s.entries, ref=ref))


# ============================================================= 3. both commands as processes


def test_same_input_same_output_and_nothing_is_written(home, tmp_path):
    s = session(20)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    ask = {"entries": s.entries, "firstKeptEntryId": s.at(2)}
    runs = [cli("pi-compact", ask, "--budget", 4000, env=env_of(home, PYTHONPATH=SRC, PYTHONHASHSEED=seed), cwd=cwd) for seed in (0, 1, 77)]
    assert not any(r.returncode for r in runs), runs[0].err
    assert len({r.out for r in runs}) == 1 and json.loads(runs[0].out)
    recall(s.entries, env=env_of(home, PYTHONPATH=SRC), query="DONE0004")
    assert not home.exists() and list(cwd.iterdir()) == []


def test_it_opens_no_connection():
    s = session(10)
    code = ("import socket, sys, runpy\ndef no(*a, **k): raise SystemExit('network')\nsocket.socket = socket.create_connection = socket.getaddrinfo = no\n"
            "sys.argv = ['flashfold', *sys.argv[1:]]\nrunpy.run_module('flashfold', run_name='__main__')")
    for command, ask in (("pi-compact", {"firstKeptEntryId": s.at(2)}), ("pi-recall", {"query": "DONE0004"})):
        r = run([sys.executable, "-c", code, command], json.dumps({"entries": s.entries, **ask}).encode(), env=env_of(PYTHONPATH=SRC))
        assert r.returncode == 0 and json.loads(r.out), r.err


def test_a_session_of_thousands_of_entries_takes_seconds():
    s = session(500)
    assert len(s.entries) > 3500
    t = time.monotonic()
    compact(s, s.at(3))
    recall(s.entries, query="DONE0400")
    assert time.monotonic() - t < 10


def test_text_in_any_language_under_a_plain_locale():
    s = session(3)
    s.user("TASK0066: naïve café 数据库 🦘 and half an emoji \ud83d here")
    s.reply("Готово ✅ \u2028 done")
    last = s.user("next")
    env = env_of(PYTHONPATH=SRC, LC_ALL="C", PYTHONUTF8=0)
    assert "数据库 🦘" in compact(s, last, 4000, "über 数据库", env=env)["digest"]
    assert "Готово ✅" in recall(s.entries, env=env, query="Готово")


GOOD = session(3)
BAD = [b"", b"not json", b"\xff\xfe\x00", b"[]", b"null", b"5", b"{}", b'{"entries": [' + b"[" * 100000, *({"entries": e, "firstKeptEntryId": GOOD.at(1), "query": "x"} for e in (None, {}, [], "m1"))]


@pytest.mark.parametrize("ask", [*BAD, *({"entries": GOOD.entries, **more} for more in (
    {}, {"firstKeptEntryId": None}, {"firstKeptEntryId": 5}, {"firstKeptEntryId": ""}, {"firstKeptEntryId": "ffffffff"},
    {"firstKeptEntryId": GOOD.entries[0]["id"]},  # nothing comes before it
    {"firstKeptEntryId": GOOD.entries[2]["id"]},  # nothing was said before it
    {"entries": ["m1"], "firstKeptEntryId": "m1"},
))], ids=lambda a: repr(a)[-40:])
def test_pi_compact_refuses_a_bad_request(ask):
    refused(cli("pi-compact", ask))


@pytest.mark.parametrize("ask", [*BAD, *({"entries": GOOD.entries, **more} for more in (
    {}, {"ref": None, "query": None}, {"ref": "", "query": "  "}, {"ref": 5}, {"query": ["x"]}, {"maxChars": 500}))], ids=lambda a: repr(a)[-40:])
def test_pi_recall_refuses_a_bad_request(ask):
    refused(cli("pi-recall", ask))


def test_bad_arguments_are_refused():
    s = session(3)
    compact(s, s.at(1), 5000)  # the same call is fine with a good budget
    for budget in ("abc", "nan", "-1"):
        refused(cli("pi-compact", {"entries": s.entries, "firstKeptEntryId": s.at(1)}, f"--budget={budget}"), one_line=False)


# ============================================================= 4. the extension


def pi(plugin, steps, env, cwd=None, hurry=None):
    """What Pi gets from the extension for each step, in one process."""
    ask = {"module": str(plugin / "pi" / "flashfold.js"), "steps": steps, "hurry": hurry}
    r = run([shutil.which("node"), HARNESS], json.dumps(ask).encode(), env=env, cwd=cwd or plugin.parent, timeout=60)
    assert r.returncode == 0, r.err[-1500:]
    out = json.loads(r.out)
    assert len(out["results"]) == len(steps)
    return out


def ask_compact(s, first_kept, **event):
    return {"entries": list(s.entries), "compact": {"firstKeptEntryId": first_kept, "tokensBefore": 98765, **event}}


def ask_recall(s, **given):
    return {"entries": list(s.entries), "recall": given}


def compaction(got, first_kept):
    """The answer Pi keeps, checked."""
    assert got.get("error") is None and set(got.get("value") or ()) == {"compaction"}, got
    c = got["value"]["compaction"]
    assert set(c) == {"summary", "firstKeptEntryId", "tokensBefore", "details"}
    assert (c["firstKeptEntryId"], c["tokensBefore"]) == (first_kept, 98765)
    assert isinstance(c["details"], dict)
    assert not [n for n in got["notes"] if n.get("type") in ("error", "warning")]
    return c["summary"]


def told(got):
    """The text of a tool result that Pi gives the model."""
    assert got.get("error") is None and got["value"].get("isError") is not True, got
    (part,) = got["value"]["content"]
    assert part["type"] == "text"
    return part["text"]


@pytest.fixture
def env(home, path):
    return env_of(home, PATH=path)


@needs_node
def test_what_the_extension_registers(plugin, home):
    out = pi(plugin, [], env_of(home))
    assert out["handlers"].count("session_before_compact") == 1
    (tool,) = out["tools"]
    assert tool["name"] == TOOL and tool["label"].strip() and tool["description"].strip()
    schema = tool["parameters"]
    assert schema["type"] == "object" and set(schema["properties"]) == {"ref", "query", "maxChars"}
    assert {k: v["type"] for k, v in schema["properties"].items()} == {"ref": "string", "query": "string", "maxChars": "number"}
    assert not schema.get("required")


@needs_node
@posix
@pytest.mark.parametrize("reason", ["manual", "threshold", "overflow"])
def test_the_extension_gives_the_digest(plugin, env, reason):
    s = session(120)  # more than fits on a command line, too
    kept = s.at(4)
    (got,) = pi(plugin, [ask_compact(s, kept, reason=reason)], env)["results"]
    summary = compaction(got, kept)
    assert compact(s, kept)["digest"] in summary
    assert TOOL in summary
    assert not re.search(r"(?<!flashfold_)\brecall`? tool", summary)  # no tool of another name


@needs_node
@posix
def test_the_extension_passes_instructions_on(plugin, env):
    s = session(20)
    words = 'keep the "quokka" part; $HOME `id` \'x\'\nsecond line 数据库'
    got, plain = pi(plugin, [ask_compact(s, s.at(3), customInstructions=words), ask_compact(s, s.at(3))], env)["results"]
    assert compact(s, s.at(3), None, words)["digest"] in compaction(got, s.at(3))
    assert "quokka" not in compaction(plain, s.at(3))


@needs_node
@posix
def test_a_whole_session_in_pi(plugin, env):
    """Compact, go on, compact again, and read refs of both digests with the tool. Only a Python is on the machine."""
    s = session(20)
    kept = s.at(3)
    one = compaction(pi(plugin, [ask_compact(s, kept)], env)["results"][0], kept)
    s.compacted(one + "\nONLY-IN-THE-OLD-DIGEST", kept)
    s.work(20, 15)
    kept = s.at(3)
    two = compaction(pi(plugin, [ask_compact(s, kept)], env)["results"][0], kept)
    assert "ONLY-IN-THE-OLD-DIGEST" not in two and "TASK0000" in two
    s.compacted(two, kept)
    s.work(35, 2)
    refs = [pair for digest in (one, two) for pair in some_refs(digest).items()]
    out = pi(plugin, [ask_recall(s, ref=ref, maxChars=100000) for ref, _ in refs], env)
    for (ref, number), got in zip(refs, out["results"]):
        assert numbers(told(got)) == {number}, ref


@needs_node
@posix
def test_the_tool_searches_the_branch_and_only_the_branch(plugin, env):
    s, other = session(6), Session()
    other.user("ELSEWHERE quokka on a branch the user left")
    found, missed, short = pi(plugin, [ask_recall(s, query="bad value 0003"), {**ask_recall(s, query="quokka"), "others": other.entries},
                                       ask_recall(s, query="handler", maxChars=400)], env)["results"]
    assert "bad value 0003" in told(found)
    assert "ELSEWHERE" not in told(missed)
    assert len(told(short)) <= 650


@needs_node
@posix
def test_the_tool_needs_a_ref_or_a_query(plugin, env):
    for got in pi(plugin, [ask_recall(session(2)), ask_recall(session(2), ref="", query="")], env)["results"]:
        assert got.get("error") or got["value"].get("isError") is True, got
        said = got.get("error") or told({"value": {**got["value"], "isError": False}})
        assert "ref" in said and "query" in said


@needs_node
@posix
def test_the_extension_does_not_mind_the_users_folder(plugin, env, tmp_path):
    """Pi runs in the user's project, which may hold a json.py or another flashfold."""
    around = tmp_path / "project"
    (around / "flashfold").mkdir(parents=True)
    for name in ("json.py", "types.py", "flashfold/__init__.py", "flashfold/__main__.py"):
        (around / name).write_text("raise SystemExit('the wrong module ran')")
    s = session(5)
    got, read = pi(plugin, [ask_compact(s, s.at(2)), ask_recall(s, query="DONE0001")], {**env, "PYTHONPATH": str(around)}, cwd=around)["results"]
    assert "TASK0001" in compaction(got, s.at(2)) and "DONE0001" in told(read)


# ------------------------------------------------------ when it goes wrong


def launcher(plugin, script):
    """Another program in place of the flashfold that ships: the extension must be running it by its launcher."""
    p = plugin / "claude-code" / "flashfold.sh"
    p.write_text("#!/bin/sh\n" + script)
    p.chmod(0o755)
    return plugin


def assert_left_to_pi(got):
    """Nothing is returned, so Pi writes its own summary, and the user was told."""
    assert got.get("error") is None and got["isUndefined"], got
    assert got["notes"], "the user was not told"
    for n in got["notes"]:
        assert isinstance(n["message"], str) and n["message"].strip() and n.get("type") in (None, "info", "warning", "error")


ANSWER = json.dumps({"digest": "<flashfold>D</flashfold>", "tokens_before": 900, "tokens_after": 90})


def prints(text, code=0):
    return f"cat >/dev/null\ncat <<'END'\n{text}\nEND\nexit {code}\n"


FAILURES = {
    "no python": "echo 'flashfold: needs Python 3.10 or newer (or uv), and found neither' >&2\nexit 127\n",  # and does not read its input
    "exit code": "cat >/dev/null\necho 'flashfold: no' >&2\nexit 1\n",
    "exit code with an answer": prints(ANSWER, 3),
    "killed": "kill -9 $$\n",
    "nothing printed": "cat >/dev/null\n",
    "not json": prints("Traceback (most recent call last)"),
    "cut short": prints(ANSWER[:-9]),
    "null": prints("null"),
    "a list": prints("[]"),
    "empty": prints("{}"),
    "no digest": prints('{"tokens_before": 900, "tokens_after": 90}'),
    "blank digest": prints('{"digest": " ", "tokens_before": 900, "tokens_after": 90}'),
    "digest of the wrong type": prints('{"digest": 5, "tokens_before": 900, "tokens_after": 90}'),
}


@needs_node
@posix
@pytest.mark.parametrize("why", FAILURES)
def test_whatever_goes_wrong_pi_compacts(plugin, home, why):
    s = session(60)
    assert len(json.dumps(s.entries)) > 200000  # more than a pipe holds: a program that ends early breaks it
    (got,) = pi(launcher(plugin, FAILURES[why]), [ask_compact(s, s.at(2))], env_of(home))["results"]
    assert_left_to_pi(got)


@needs_node
@posix
def test_a_good_answer_from_the_same_stand_in_is_taken(plugin, home):
    """So that the failures above fail for the reason they name."""
    s = session(60)
    (got,) = pi(launcher(plugin, prints(ANSWER)), [ask_compact(s, s.at(2))], env_of(home))["results"]
    assert "<flashfold>D</flashfold>" in compaction(got, s.at(2))


@needs_node
@posix
def test_a_real_refusal_and_a_session_that_cannot_be_read_are_left_to_pi(plugin, env):
    s = session(5)
    refusal, unreadable, no_screen = pi(plugin, [ask_compact(s, "ffffffff"), {**ask_compact(s, s.at(2)), "fake": {"entries": "throws"}},
                                                 {**ask_compact(s, "ffffffff"), "fake": {"notify": "throws"}}], env)["results"]
    for got in (refusal, unreadable, no_screen):
        assert_left_to_pi(got)


@needs_node
@posix
def test_without_a_shell_pi_compacts(plugin, home, tmp_path):
    s = session(60)
    (tmp_path / "empty").mkdir()
    got, read = pi(plugin, [ask_compact(s, s.at(2)), ask_recall(s, query="x")], env_of(home, PATH=tmp_path / "empty"))["results"]
    if not got["isUndefined"]:
        pytest.skip("a shell was found outside PATH")
    assert_left_to_pi(got)
    assert read.get("error") or read["value"]["isError"] is True


@needs_node
@posix
def test_without_python_pi_compacts(plugin, home, tmp_path):
    env = env_of(home, PATH=tools(tmp_path / "bare"))
    if run(["sh", plugin / "claude-code" / "flashfold.sh", "--version"], env=env).returncode == 0:
        pytest.skip("the launcher found a Python outside PATH on this machine")
    s = session(5)
    (got,) = pi(plugin, [ask_compact(s, s.at(2))], env)["results"]
    assert_left_to_pi(got)


#: One program that hangs, and one whose child hangs and holds its output open after it is gone, as `uv run` would.
HANGS = {"itself": 'echo $$ > "$0.pid"\nexec sleep 20\n', "its child": 'echo $$ > "$0.pid"\nsleep 20\nexit 1\n'}


@needs_node
@posix
@pytest.mark.parametrize("which", HANGS)
def test_a_program_that_hangs_is_given_up(plugin, home, which):
    s = session(5)
    got, read = pi(launcher(plugin, HANGS[which]), [ask_compact(s, s.at(2)), ask_recall(s, query="x")], env_of(home), hurry=200)["results"]
    assert_left_to_pi(got)
    assert read.get("error") or read["value"]["isError"] is True
    assert max(got["ms"], read["ms"]) < 10000


def gone(pid):
    for _ in range(40):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@needs_node
@posix
@pytest.mark.parametrize("which", HANGS)
@pytest.mark.parametrize("after", [0, 800])
def test_an_aborted_compaction_ends_at_once_and_says_nothing(plugin, home, which, after):
    s = session(60)
    (got,) = pi(launcher(plugin, HANGS[which]), [{**ask_compact(s, s.at(2)), "abortAfter": after}], env_of(home))["results"]
    assert got.get("error") is None and got["isUndefined"], got
    assert got["notes"] == [] and got["ms"] < after + 3000
    pid = plugin / "claude-code" / "flashfold.sh.pid"
    if after:
        assert pid.exists(), "the test needs the program started"
    if pid.exists() and pid.read_text().strip():
        assert gone(int(pid.read_text())), "the program was left running"


@needs_node
@posix
def test_an_aborted_recall_ends_at_once(plugin, home):
    (got,) = pi(launcher(plugin, HANGS["itself"]), [{**ask_recall(session(3), query="x"), "abortAfter": 800}], env_of(home))["results"]
    assert got["ms"] < 3800


@needs_node
@posix
def test_a_failed_recall_is_an_error_the_model_can_read(plugin, home):
    (got,) = pi(launcher(plugin, FAILURES["no python"]), [ask_recall(session(60), query="x")], env_of(home))["results"]
    said = got.get("error") or (got["value"]["isError"] is True and got["value"]["content"][0]["text"])
    assert "Python 3.10" in said


# ============================================================= 5. the package


def test_the_repository_is_a_pi_package():
    p = loaded(PACKAGE)
    version = re.search(r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    assert (p["name"], p["version"], p["private"]) == ("flashfold", version, True)
    assert "pi-package" in p["keywords"]
    assert p["pi"]["extensions"] == ["./pi/flashfold.js"] and (ROOT / "pi" / "flashfold.js").is_file()
    for kind in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies", "bundledDependencies", "bundleDependencies"):
        assert not p.get(kind), kind


def test_the_sdist_has_the_package():
    """MANIFEST.in read as setuptools does, for the three commands it uses."""
    wanted = {"package.json": False, "pi/flashfold.js": False, "claude-code/flashfold.sh": False, "tests/pi_harness.mjs": False,
              "opencode/flashfold.js": False, "tests/opencode_harness.mjs": False}
    for words in (line.split() for line in (ROOT / "MANIFEST.in").read_text().splitlines()):
        for name in wanted:
            if words[:1] == ["include"] and any(fnmatch(name, w) and name.count("/") == w.count("/") for w in words[1:]):
                wanted[name] = True
            if words[:1] == ["graft"] and any(name.startswith(w.rstrip("/") + "/") for w in words[1:]):
                wanted[name] = True
            if words[:1] == ["recursive-include"] and name.startswith(words[1].rstrip("/") + "/") and any(fnmatch(name.rsplit("/", 1)[-1], w) for w in words[2:]):
                wanted[name] = True
    assert all(wanted.values()), wanted

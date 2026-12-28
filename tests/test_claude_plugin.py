"""The Claude Code plugin: the `claude-compact` command, the hook module that calls it, the launcher and the manifests.

Every test runs the real thing as a process on a session file shaped like the ones Claude Code writes, and looks at what
came out: the command line, the shell launcher with a PATH of its own, and the hook module in node with a stand-in for
Claude Code's `$` that starts real processes."""
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import time

import pytest

from conftest import ROOT

SRC = str(ROOT / "src")
HOOK = ROOT / "claude-code" / "register.js"
LAUNCHER = ROOT / "claude-code" / "flashfold.sh"
MANIFEST = ROOT / ".claude-plugin" / "plugin.json"
MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
HARNESS = ROOT / "tests" / "claude_plugin_harness.mjs"
PYTHON = os.path.realpath(sys.executable)  # not the virtualenv's: nothing is installed beside it
SID = "12afd9df-0000-4000-8000-00000000c0de"
PROJECT = "-home-me-shop"
#: Everything that decides where Claude Code's files, the index and the Python modules are found.
PLACES = ("CLAUDE_CONFIG_DIR", "CLAUDE_PLUGIN_ROOT", "FLASHFOLD_DB", "FLASHFOLD_CLAUDE_PROJECTS", "XDG_CACHE_HOME", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")

posix = pytest.mark.skipif(os.name != "posix", reason="the launcher is a shell script")
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


# ------------------------------------------------------------- a session, as the file and as the hook sees it


class Session:
    """Writes the transcript rows Claude Code writes, and keeps the messages it would hand a session.compact hook."""

    def __init__(self, folder, sid=SID):
        self.path = folder / f"{sid}.jsonl"
        self.sid, self.rows, self.messages, self.n, self.mid = sid, [], [], 0, 0

    def _id(self):
        self.n += 1
        return f"{self.n:08x}-aaaa-4000-8000-{abs(hash_(self.sid)) % 10**12:012d}"

    def _row(self, kind, message=None, **extra):
        last = next((r["uuid"] for r in reversed(self.rows) if r.get("uuid") and not r.get("isSidechain")), None)
        row = {"parentUuid": last, "isSidechain": False, "type": kind, **({"message": message} if message else {}), "uuid": self._id(),
               "timestamp": "2026-12-28T15:28:15.000Z", "userType": "external", "cwd": "/home/me/shop", "sessionId": self.sid, "version": "2.1.358", **extra}
        self.rows.append(row)
        return row["uuid"]

    def _hand(self, role, handle, text="", uses=(), **extra):
        self.messages.append({"role": role, "text": text, "toolUses": list(uses), **extra, "handle": handle})

    def user(self, text, **extra):
        self._hand("user", self._row("user", {"role": "user", "content": text}, **extra), text)
        # What Claude Code writes around a prompt. None of it is a message, though some of it looks like one.
        self._row("attachment", attachment={"type": "todo_reminder", "content": []})
        self.rows.append({"type": "api-request-blob", "sessionId": self.sid, "message": {"role": "user", "content": [{"type": "text", "text": "BLOBTEXT " + text}]}})
        self.rows.append({"type": "last-prompt", "sessionId": self.sid})

    def _assistant(self, block):
        return self._row("assistant", {"model": "claude", "id": f"msg_{self.mid}", "type": "message", "role": "assistant", "content": [block]})

    def reply(self, text="", calls=(), think=False):
        """One answer of the model: a row for each block, all with one message id."""
        self.mid += 1
        if think:
            self._hand("assistant", self._assistant({"type": "thinking", "thinking": "", "signature": "c2ln"}))
        if text:
            self._hand("assistant", self._assistant({"type": "text", "text": text}), text)
        for i, name, given in calls:
            self._hand("assistant", self._assistant({"type": "tool_use", "id": i, "name": name, "input": given}), uses=[{"tool_use_id": i, "tool": name, "input": given}])

    def result(self, i, text, error=False):
        u = self._row("user", {"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": text, "is_error": error}]}, toolUseResult=text)
        got = {"text": text, "isError": error}
        self._hand("user", u, toolResults=[{"tool_use_id": i, **got}])
        for m in self.messages:
            for c in m["toolUses"]:
                if c["tool_use_id"] == i:
                    c.update(got)

    def subagent(self, text):
        self.rows.append({"type": "assistant", "isSidechain": True, "uuid": self._id(), "parentUuid": None, "sessionId": self.sid,
                          "message": {"role": "assistant", "id": "msg_side", "content": [{"type": "text", "text": text}]}})

    def compacted(self, text, keep, own=False):
        """What Claude Code writes once a compaction stands: a boundary, the first message, and a copy of every kept row.
        `own` is its own summary; one from a hook carries no flag that says what it is."""
        self.rows.append({"parentUuid": None, "isSidechain": False, "type": "system", "subtype": "compact_boundary", "content": "Conversation compacted",
                          "uuid": self._id(), "sessionId": self.sid, "compactMetadata": {"trigger": "manual"}})
        flags = {"isCompactSummary": True, "isVisibleInTranscriptOnly": True} if own else {"rowSource": "hook"}
        kept, self.messages = self.messages[keep:], []
        self._hand("user", self._row("user", {"role": "user", "content": text}, **flags), text)
        by_id = {r["uuid"]: r for r in self.rows if "uuid" in r}
        for m in kept:
            old = by_id[m["handle"]]
            self.messages.append({**m, "handle": self._row(old["type"], old["message"], copyOf=old["uuid"])})

    def work(self, first, turns, lines=25):
        """Turns that each hold their own number in what was asked, run, read and answered."""
        for t in range(first, first + turns):
            k = f"{t:04d}"
            self.user(f"TASK{k}: please fix handler_{k} in src/mod_{k}.py and keep the tests green.")
            self.reply(f"Reading the module for step {t}.", [(f"toolu_r{k}", "Read", {"file_path": f"/home/me/shop/src/mod_{k}.py"})], think=True)
            self.result(f"toolu_r{k}", "\n".join(f"{i:4d}  def handler_{k}_{i}(x): return x  # {'pad ' * 6}" for i in range(lines)))
            if t % 5 == 2:
                self.subagent(f"SIDECHAIN{k}")
            two = [(f"toolu_a{k}", "Bash", {"command": f"pytest tests/test_{k}.py"}), (f"toolu_b{k}", "Grep", {"pattern": f"handler_{k}"})]
            self.reply("", two, think=t % 2 == 0)  # calls made side by side
            self.result(f"toolu_a{k}", f"FAILED tests/test_{k}.py: ValueError: bad value {k}", error=t % 4 == 0)
            self.result(f"toolu_b{k}", f"src/mod_{k}.py:1:def handler_{k}")
            self.reply(f"DONE{k}: handler_{k} is fixed, 12 passed.", think=True)

    def write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")
        return self


def hash_(s):
    return sum((i + 1) * ord(c) for i, c in enumerate(s))


@pytest.fixture
def home(tmp_path):
    return tmp_path / "home"


@pytest.fixture
def folder(home):
    return home / ".claude" / "projects" / PROJECT


def session(folder, turns=40, sid=SID, **kw):
    s = Session(folder, sid)
    s.work(0, turns, **kw)
    return s.write()


# ------------------------------------------------------------- running things


def env_of(home=None, **more):
    env = {k: v for k, v in os.environ.items() if k not in PLACES}
    if home is not None:
        env["HOME"] = env["USERPROFILE"] = str(home)
    return {**env, **{k: str(v) for k, v in more.items()}}


def run(argv, stdin=b"", timeout=30, **kw):
    r = subprocess.run([str(a) for a in argv], input=stdin, capture_output=True, timeout=timeout, **kw)
    r.out, r.err = r.stdout.decode("utf-8"), r.stderr.decode("utf-8")
    return r


def payload(s, instructions=None):
    return json.dumps({"messages": s.messages, **({} if instructions is None else {"instructions": instructions})}).encode()


def cli(path, stdin, *args, env=None, **kw):
    return run([sys.executable, "-m", "flashfold", "claude-compact", "--transcript", path, *args], stdin, env=env or env_of(PYTHONPATH=SRC), **kw)


def compact(s, budget=8000, instructions=None, *args, **kw):
    r = cli(s.path, payload(s, instructions), "--budget", budget, *args, **kw)
    assert r.returncode == 0, r.err[-800:]
    return checked(s.messages, json.loads(r.out))


def recalls(home, session_id, refs, argv=None, env=None):
    """What the MCP server's recall tool answers for each ref, asked in one process as Claude Code would."""
    calls = [{"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "recall", "arguments": {"session": session_id, "ref": ref, "maxChars": 100000}}}
             for i, ref in enumerate(refs)]
    r = run(argv or [sys.executable, "-m", "flashfold", "mcp"], "".join(json.dumps(c) + "\n" for c in calls).encode(), env=env or env_of(home, PYTHONPATH=SRC))
    assert r.returncode == 0, r.err[-800:]
    replies = {x["id"]: x["result"] for x in map(json.loads, r.out.splitlines())}
    assert not any(x["isError"] for x in replies.values())
    return {ref: replies[i]["content"][0]["text"] for i, ref in enumerate(refs)}


# ------------------------------------------------------------- what every good answer has


def size(messages, digest=""):
    """Tokens by the library's own rule of four characters each, a tool's output counted once."""
    chars = len(digest)
    for m in messages:
        chars += len(m["text"]) + sum(len(json.dumps(c["input"])) for c in m["toolUses"]) + sum(len(r["text"]) for r in m.get("toolResults", ()))
    return math.ceil(chars / 4)


def assert_valid(kept):
    """No tool result without its call before it."""
    called = set()
    for m in kept:
        called |= {c["tool_use_id"] for c in m["toolUses"]}
        assert {r["tool_use_id"] for r in m.get("toolResults", ())} <= called, "a kept tool result lost its call"


def checked(messages, out):
    assert set(out) == {"digest", "keep", "tokens_before", "tokens_after"}
    assert isinstance(out["digest"], str) and out["digest"].strip()
    for k in ("keep", "tokens_before", "tokens_after"):
        assert type(out[k]) is int and out[k] >= 0, (k, out[k])
    assert out["keep"] <= len(messages)
    kept = messages[out["keep"]:]
    assert_valid(kept)
    for said, real in ((out["tokens_before"], size(messages)), (out["tokens_after"], size(kept, out["digest"]))):
        assert real / 2 <= said <= real * 2 + 50, (said, real)
    return out


def whole(messages, out):
    """All the text Claude has after the compaction."""
    return out["digest"] + "\n" + json.dumps(messages[out["keep"]:], ensure_ascii=False)


NUMBER = re.compile(r"(?:TASK|DONE|handler_|mod_|test_)(\d{4})")
REF = re.compile(r"\[([tm]\d+(?:\.\d+)?)\]")


def numbers(text):
    return set(NUMBER.findall(text))


def numbered_refs(digest):
    """{ref: number} for every digest line that speaks of one numbered turn and gives one ref."""
    out = {}
    for line in digest.splitlines():
        about, refs = numbers(line), REF.findall(line)
        if len(about) == 1 and len(refs) == 1:
            out[refs[0]] = about.pop()
    return out


def assert_refs_read_back(home, session_id, digest, least=10, **kw):
    refs = numbered_refs(digest)
    assert len(refs) >= least and {r[0] for r in refs} == {"t", "m"}, refs
    for ref, text in recalls(home, session_id, list(refs), **kw).items():
        assert numbers(text) == {refs[ref]}, f"{ref} should read back turn {refs[ref]}: {text[:200]}"


# ============================================================= 1. the command


@pytest.mark.parametrize("budget, turns", [(3000, 40), (8000, 40), (40000, 220)])
def test_a_long_session_fits_the_budget_and_keeps_its_latest_messages(folder, budget, turns):
    s = session(folder, turns)
    assert size(s.messages) > 2 * budget
    out = compact(s, budget)
    kept = s.messages[out["keep"]:]
    assert size(kept, out["digest"]) <= budget * 1.1
    assert out["tokens_after"] < out["tokens_before"] / 2
    assert 0 < out["keep"] < len(s.messages)
    assert f"DONE{turns - 1:04d}" in json.dumps(kept)


def test_the_digest_covers_all_that_is_not_kept(folder):
    s = session(folder, 40)
    out = compact(s, 8000)
    assert numbers(whole(s.messages, out)) == {f"{t:04d}" for t in range(40)}


def test_a_larger_budget_keeps_more_word_for_word(folder):
    s = session(folder, 60)
    keeps = [compact(s, b)["keep"] for b in (2000, 6000, 15000)]
    assert keeps == sorted(keeps, reverse=True) and keeps[0] > keeps[-1]


def test_the_budget_can_be_left_out(folder):
    s = session(folder, 40)
    r = cli(s.path, payload(s))
    assert r.returncode == 0, r.err
    checked(s.messages, json.loads(r.out))


def test_no_cut_separates_a_result_from_its_call_or_an_answer_from_its_thinking(folder):
    """Budgets that put the cut at many places, in a session of side-by-side calls."""
    s = Session(folder)
    for t in range(12):
        s.user(f"TASK{t:04d}: check them all")
        ids = [f"toolu_{t}_{i}" for i in range(5)]
        s.reply("Checking.", [(i, "Bash", {"command": f"check {i} " + "y" * 200}) for i in ids], think=True)
        for i in reversed(ids):  # results come back in any order
            s.result(i, f"checked {i} " + "z" * 300)
        s.reply(f"DONE{t:04d}", think=True)
    s.write()
    by_id = {r["uuid"]: r["message"].get("id") for r in s.rows if r["type"] in ("user", "assistant") and "message" in r}
    keeps = set()
    for budget in range(700, 6000, 660):
        keep = compact(s, budget)["keep"]  # checks the results
        keeps.add(keep)
        if 0 < keep < len(s.messages):
            first, before = (by_id[s.messages[i]["handle"]] for i in (keep, keep - 1))
            assert first is None or first != before, f"budget {budget} cuts one answer of the model in two"
    assert len(keeps) > 4


@pytest.mark.parametrize("answered", [0, 1, 2])
def test_a_compaction_in_the_middle_of_a_turn(folder, answered):
    """Claude Code compacts on its own while calls are still open."""
    s = session(folder, 30)
    s.user("TASK0099: run both")
    s.reply("Running.", [("toolu_x", "Bash", {"command": "make x"}), ("toolu_y", "Bash", {"command": "make y"})], think=True)
    for i in ("toolu_x", "toolu_y")[:answered]:
        s.result(i, f"made {i}")
    out = compact(s.write(), 5000)
    assert "TASK0099: run both" in whole(s.messages, out)
    open_calls = [c["tool_use_id"] for m in s.messages[out["keep"]:] for c in m["toolUses"]]
    assert open_calls[-2:] == ["toolu_x", "toolu_y"]  # what the next results will answer


REQUEST = "BEGINQ rework the billing export so that " + "every invoice line carries its currency, " * 9 + "MIDDLEQ and never touch " + "the ledger tables, " * 9 + "and write to out/ENDQ.csv"


def test_the_newest_request_survives_a_long_run_of_tool_work(folder):
    s = session(folder, 10)
    s.user(REQUEST)
    for i in range(120):
        s.reply(f"Step {i}.", [(f"toolu_w{i}", "Bash", {"command": f"step {i}"})], think=True)
        s.result(f"toolu_w{i}", f"output {i} " + "w" * 1200)
    out = compact(s.write(), 5000)
    assert out["keep"] > s.messages.index(next(m for m in s.messages if m["text"] == REQUEST)), "the test needs the request cut"
    for part in ("BEGINQ", "MIDDLEQ", "ENDQ"):
        assert part in out["digest"]
    # A second compaction in the same turn: now the request is only in the file.
    s.compacted(out["digest"], out["keep"])
    for i in range(120, 240):
        s.reply("", [(f"toolu_w{i}", "Bash", {"command": f"step {i}"})])
        s.result(f"toolu_w{i}", f"output {i} " + "w" * 1200)
    again = compact(s.write(), 5000)
    for part in ("BEGINQ", "MIDDLEQ", "ENDQ"):
        assert part in again["digest"]


def test_text_claude_code_injects_is_not_taken_for_the_newest_request(folder):
    s = session(folder, 10)
    s.user(REQUEST)
    for i in range(80):
        s.reply("", [(f"toolu_w{i}", "Bash", {"command": f"step {i}"})])
        s.result(f"toolu_w{i}", "w" * 1500)
        if i % 20 == 5:
            s.user("Caveat: the command below was run directly in Claude Code.", isMeta=True)
            s.user("<local-command-stdout>Set model to haiku</local-command-stdout>")
    out = compact(s.write(), 5000)
    for part in ("BEGINQ", "MIDDLEQ", "ENDQ"):
        assert part in whole(s.messages, out)


def test_one_huge_tool_result_at_the_end_does_not_break_the_budget(folder):
    s = session(folder, 20)
    s.user("TASK0077: read the log")
    s.reply("", [("toolu_big", "Bash", {"command": "cat big.log"})])
    s.result("toolu_big", "log line of the big file\n" * 20000)
    out = compact(s.write(), 8000)
    assert size(s.messages[out["keep"]:], out["digest"]) <= 8800
    assert "TASK0077: read the log" in whole(s.messages, out)


def test_a_newest_request_larger_than_the_budget_still_gives_an_answer(folder):
    s = session(folder, 20)
    s.user("TASK0078: explain this paste\n" + "pasted words " * 30000)
    out = compact(s.write(), 8000)
    assert "TASK0078: explain this paste" in whole(s.messages, out)


@pytest.mark.parametrize("n", [1, 2])
def test_a_short_session(folder, n):
    s = Session(folder)
    s.user("Remember: the deploy port is 8123.")
    if n == 2:
        s.reply("Noted.")
    out = compact(s.write(), 8000)
    assert "8123" in whole(s.messages, out)


# ------------------------------------------------------ refs and the MCP server


def test_the_digest_says_how_to_read_the_originals_back(folder, home):
    s = session(folder)
    out = compact(s, 8000)
    assert "recall" in out["digest"] and f"{PROJECT}/{SID}" in out["digest"]
    assert_refs_read_back(home, f"{PROJECT}/{SID}", out["digest"])


def test_the_session_can_be_named(folder):
    s = session(folder)
    named = json.loads(cli(s.path, payload(s), "--budget", "8000", "--session=-elsewhere/my-run").out)
    assert "-elsewhere/my-run" in named["digest"] and SID not in named["digest"]


def test_refs_stay_right_after_the_compaction_is_written_to_the_file(folder, home):
    """The file goes on growing: the digest itself, copies of what was kept, then new work. Old refs and new ones both hold."""
    s = session(folder, 40)
    one = compact(s, 8000)
    assert_refs_read_back(home, f"{PROJECT}/{SID}", one["digest"])
    s.compacted(one["digest"], one["keep"])
    s.write()
    assert_refs_read_back(home, f"{PROJECT}/{SID}", one["digest"])
    s.work(40, 30)
    s.write()
    two = compact(s, 8000)
    assert_refs_read_back(home, f"{PROJECT}/{SID}", one["digest"])
    assert_refs_read_back(home, f"{PROJECT}/{SID}", two["digest"])


# ------------------------------------------------------ one compaction after another


def test_a_second_digest_is_built_from_the_originals(folder):
    s = session(folder, 40)
    one = compact(s, 8000)
    # The earlier digest with a line only it has, as one from another version would.
    lines = one["digest"].split("\n")
    s.compacted("\n".join([*lines[:-1], "ONLY-IN-THE-OLD-DIGEST quokka", lines[-1]]), one["keep"])
    s.work(40, 20)
    two = compact(s.write(), 8000)
    assert "ONLY-IN-THE-OLD-DIGEST" not in whole(s.messages, two)
    assert "TASK0000" in two["digest"]


def test_many_compactions_lose_no_more_than_one(folder):
    plain = session(folder, 60, sid="aaaaaaaa-0000-4000-8000-000000000001")
    s = Session(folder)
    s.work(0, 20)
    for first in range(20, 60, 10):
        out = compact(s.write(), 4000)
        s.compacted(out["digest"], out["keep"])
        s.work(first, 10)
    often, once = compact(s.write(), 8000), compact(plain, 8000)
    had, has = numbers(whole(plain.messages, once)), numbers(whole(s.messages, often))
    assert len(has & had) >= 0.9 * len(had), sorted(had - has)
    for t in range(60):  # a kept message is in the file more than once; it was still only said once
        assert often["digest"].count(f"TASK{t:04d}: please fix") <= 1
    assert size(s.messages[often["keep"]:], often["digest"]) <= 8800


def test_a_session_claude_code_summarised_itself(folder, home):
    s = session(folder, 40)
    s.compacted("This session is being continued from a previous conversation. ONLY-IN-THE-SUMMARY wombat", len(s.messages) - 8, own=True)
    s.work(40, 20)
    out = compact(s.write(), 8000)
    assert out["keep"] > 0 and "ONLY-IN-THE-SUMMARY" not in whole(s.messages, out)
    assert "TASK0000" in out["digest"]
    assert_refs_read_back(home, f"{PROJECT}/{SID}", out["digest"])


def test_two_compactions_with_nothing_said_between(folder):
    s = session(folder, 40)
    one = compact(s, 8000)
    s.compacted(one["digest"], one["keep"])
    two = compact(s.write(), 8000)
    assert numbers(whole(s.messages, two)) == {f"{t:04d}" for t in range(40)}


# ------------------------------------------------------ matching the messages to the file


def test_messages_without_handles_that_say_the_same_thing_again_and_again(folder):
    s = Session(folder)
    for t in range(60):
        s.user("continue")
        s.reply("On it.", [(f"toolu_{t}", "Bash", {"command": "make"})], think=True)
        s.result(f"toolu_{t}", "ok")
        s.reply(f"DONE{t:04d}: " + "same words " * 40)
    s.write()
    for m in s.messages:
        del m["handle"]
    out = compact(s, 6000)
    assert 0 < out["keep"] < len(s.messages)
    # No gap between what the digest covers and what is kept: the digest reaches the last turns cut (it picks its lines,
    # so not each of them has to be there).
    cut = sorted(numbers(json.dumps(s.messages[:out["keep"]])))
    assert int(max(numbers(out["digest"]))) >= int(cut[-1]) - 5
    assert size(s.messages[out["keep"]:], out["digest"]) <= 6600


def test_a_session_the_user_went_back_in(folder):
    """Editing an earlier prompt leaves the old branch in the file, but not in the conversation."""
    s = session(folder, 30)
    at, back_to = len(s.messages), next(r["uuid"] for r in reversed(s.rows) if r["type"] == "assistant" and not r["isSidechain"])
    s.user("ABANDONED request")
    s.reply("ABANDONED answer")
    del s.messages[at:]
    s.user("TASK0088: the request as edited", parentUuid=back_to)
    s.reply("DONE0088")
    out = compact(s.write(), 6000)
    assert "TASK0088: the request as edited" in whole(s.messages, out)


def test_what_is_not_the_conversation_stays_out(folder):
    s = session(folder)
    out = compact(s, 8000)
    assert "SIDECHAIN" not in out["digest"] and "BLOBTEXT" not in out["digest"]


# ------------------------------------------------------ instructions


def test_instructions_reach_the_digest(folder):
    s = session(folder)
    plain = compact(s, 8000)
    asked = compact(s, 8000, "keep everything about the quokka migration")
    assert asked["digest"] != plain["digest"]
    assert "quokka migration" in asked["digest"] or numbers(asked["digest"]) != numbers(plain["digest"])


def test_empty_instructions_are_none(folder):
    s = session(folder)
    plain = compact(s, 8000)
    assert compact(s, 8000, "") == compact(s, 8000, "  \n") == plain
    r = cli(s.path, json.dumps({"messages": s.messages, "instructions": None}).encode(), "--budget", "8000")
    assert json.loads(r.out) == plain


def test_endless_instructions_do_not_break_the_budget(folder):
    s = session(folder)
    out = compact(s, 8000, "stress the quokka " * 8000)
    assert size(s.messages[out["keep"]:], out["digest"]) <= 8800


# ------------------------------------------------------ the process itself


def test_same_input_same_output_and_the_transcript_is_only_read(folder, tmp_path):
    s = session(folder)
    before = (s.path.read_bytes(), s.path.stat().st_mtime_ns)
    outs = {cli(s.path, payload(s), "--budget", "8000", env=env_of(tmp_path / "h", PYTHONPATH=SRC, PYTHONHASHSEED=seed)).out for seed in (0, 1, 77)}
    assert len(outs) == 1 and json.loads(outs.pop())
    assert (s.path.read_bytes(), s.path.stat().st_mtime_ns) == before
    assert [p.name for p in folder.iterdir()] == [s.path.name]


def test_it_opens_no_connection(folder):
    s = session(folder, 20)
    code = ("import socket, sys, runpy\ndef no(*a, **k): raise SystemExit('network')\nsocket.socket = socket.create_connection = socket.getaddrinfo = no\n"
            "sys.argv = ['flashfold', *sys.argv[1:]]\nrunpy.run_module('flashfold', run_name='__main__')")
    r = run([sys.executable, "-c", code, "claude-compact", "--transcript", s.path, "--budget", 4000], payload(s), env=env_of(PYTHONPATH=SRC))
    assert r.returncode == 0, r.err
    checked(s.messages, json.loads(r.out))


def test_a_session_of_thousands_of_messages_takes_seconds(folder):
    s = session(folder, 500)
    assert len(s.messages) > 5000
    t = time.monotonic()
    out = compact(s, 40000)
    assert time.monotonic() - t < 8
    assert size(s.messages[out["keep"]:], out["digest"]) <= 44000


def test_text_in_any_language_under_a_plain_locale(folder):
    s = session(folder, 20)
    s.user("TASK0066: naïve café 数据库 🦘 and half an emoji \ud83d here")
    s.reply("Готово ✅")
    out = compact(s.write(), 4000, "über 数据库", env=env_of(PYTHONPATH=SRC, LC_ALL="C", PYTHONUTF8=0))
    assert "数据库 🦘" in whole(s.messages, out)


def test_a_line_still_being_written_is_passed_over(folder):
    s = session(folder, 20)
    with open(s.path, "a") as f:
        f.write('{"type":"assistant","message":{"role":"assi')
    assert numbers(whole(s.messages, compact(s, 5000))) >= {"0000", "0019"}


def test_a_row_with_a_damaged_block_is_passed_over(folder):
    s = session(folder, 20)
    for r in s.rows:
        if r["type"] == "assistant" and "SIDECHAIN" not in json.dumps(r):
            r["message"]["content"] = ["damaged", None, *r["message"]["content"]]
    assert numbers(whole(s.messages, compact(s.write(), 5000))) >= {"0000", "0019"}


def refused(r, one_line=True):
    assert r.returncode != 0 and r.out == ""
    assert r.err.strip() and "Traceback" not in r.err
    if one_line:
        assert len(r.err.strip().splitlines()) == 1, r.err


@pytest.mark.parametrize("stdin", [b"", b"not json", b"[]", b"null", b"{}", b'{"messages": null}', b'{"messages": {}}', b'{"messages": []}', b'{"messages": ["hi"]}',
                                   b'{"messages": [{"text": 5}]}', b"\xff\xfe\x00", b'{"messages": [' + b"[" * 100000])
def test_a_bad_request_is_refused(folder, stdin):
    refused(cli(session(folder, 5).path, stdin))


@pytest.mark.parametrize("content", [None, b"", b"\n\n", b"garbage\nmore garbage\n", b"\x00\xff" * 500, b'{"type":"mode","sessionId":"s"}\n', "folder"])
def test_a_transcript_that_cannot_be_used_is_refused(folder, content):
    s = session(folder, 5)
    path = folder / "other.jsonl"
    if content == "folder":
        path.mkdir()
    elif content is not None:
        path.write_bytes(content)
    refused(cli(path, payload(s)))


@posix
def test_a_transcript_it_may_not_read_is_refused(folder):
    s = session(folder, 5)
    s.path.chmod(0)
    if os.access(s.path, os.R_OK):
        pytest.skip("runs as root")
    refused(cli(s.path, payload(s)))


def test_the_transcript_of_another_session_is_refused(folder):
    s = session(folder, 5)
    other = Session(folder, "bbbbbbbb-0000-4000-8000-000000000002")
    for t in range(8):
        other.user(f"Something else entirely, part {t}")
        other.reply(f"An unrelated answer {t}", [(f"toolu_other{t}", "Bash", {"command": f"ls {t}"})])
        other.result(f"toolu_other{t}", f"listing {t}")
    refused(cli(other.write().path, payload(s)))


def test_bad_arguments_are_refused(folder):
    s = session(folder, 5)
    compact(s, 5000)  # the same call is fine with a good budget
    for budget in ("abc", "nan", "-1"):
        refused(cli(s.path, payload(s), f"--budget={budget}"), one_line=False)
    refused(run([sys.executable, "-m", "flashfold", "claude-compact"], payload(s), env=env_of(PYTHONPATH=SRC)), one_line=False)


# ============================================================= 2. the hook module


def shipped(to):
    """The plugin as an install leaves it: the repository's files in a folder of their own, with nothing else around."""
    skip = shutil.ignore_patterns(".git", ".venv", "__pycache__", "bench", "verify", "tests", "docs", "examples", "*.pyc")
    return shutil.copytree(ROOT, to, ignore=skip)


@pytest.fixture
def plugin(tmp_path):
    return shipped(tmp_path / "plugins" / "flash fold")  # a home folder may have a space in it


def tools(folder, **commands):
    """A PATH with the usual small tools, no Python, and the scripts given."""
    folder.mkdir(parents=True)
    for name in "sh bash env cat dirname basename readlink realpath uname sed grep head tail sort cut tr awk ls find mkdir expr test printf pwd id".split():
        if (at := shutil.which(name)) and at.startswith("/"):
            (folder / name).symlink_to(at)
    for name, script in commands.items():
        p = folder / name.replace("_", ".")
        p.write_text("#!/bin/sh\n" + script)
        p.chmod(0o755)
    return folder


def works(python=PYTHON):
    return f'exec "{python}" "$@"\n'


@pytest.fixture
def path(tmp_path):
    return tools(tmp_path / "bin", python3=works()) if os.name == "posix" else os.environ["PATH"]


def hook(s, plugin=ROOT, env=None, options=None, fake=None, cwd=None, **event):
    given = {"trigger": "manual", "messages": s.messages, **event}
    ask = {"module": str(plugin / "claude-code" / "register.js"), "root": str(plugin), "event": given, "transcriptPath": str(s.path), "options": options or {},
           "env": env or env_of(), "cwd": str(cwd or s.path.parent), "fake": fake or {}}
    r = run([shutil.which("node"), HARNESS], json.dumps(ask).encode())
    assert r.returncode == 0, r.err[-1500:]
    out = json.loads(r.out)
    out["given"] = json.loads(json.dumps(given))
    return out


def assert_fell_back(out):
    """Claude Code's own compaction ran once, on what it was given, and the user was told."""
    assert out["next"] == [out["given"]]
    assert out["result"]["messages"][0]["text"] == "CORE SUMMARY"
    assert out["toasts"] and all(isinstance(t, str) and t.strip() for t in out["toasts"])


@needs_node
@posix
@pytest.mark.parametrize("trigger", ["manual", "auto", "plugin", "precompute"])
def test_the_hook_gives_the_digest_and_the_kept_messages(folder, home, plugin, path, trigger):
    s = session(folder, 60)
    out = hook(s, plugin, env_of(home, PATH=path), {"budgetTokens": 6000}, trigger=trigger)
    assert out["next"] == [] and not out["hookFailed"], out["toasts"]
    direct = compact(s, 6000)
    first, *kept = out["result"]["messages"]
    assert first["role"] == "user" and direct["digest"] in first["text"] and first["toolUses"] == []
    assert "handle" not in first
    assert kept == s.messages[direct["keep"]:]  # handles too: Claude Code keeps those rows as they are
    assert out["result"].get("tokensBefore") in (None, direct["tokens_before"])
    assert out["result"].get("tokensAfter") in (None, direct["tokens_after"])


@needs_node
@posix
def test_the_hook_by_default_is_on_with_a_budget_of_40000(folder, home, plugin, path):
    s = session(folder, 220)  # more than fits on a command line, too
    out = hook(s, plugin, env_of(home, PATH=path))
    direct = compact(s, 40000)
    assert out["next"] == [] and direct["digest"] in out["result"]["messages"][0]["text"]
    assert len(out["result"]["messages"]) == 1 + len(s.messages) - direct["keep"]


@needs_node
@posix
def test_the_hook_passes_instructions_on(folder, home, plugin, path):
    s = session(folder, 60)
    words = 'keep the "quokka" part; $HOME `id` \'x\'\nsecond line'
    out = hook(s, plugin, env_of(home, PATH=path), {"budgetTokens": 6000}, instructions=words)
    assert out["next"] == [] and compact(s, 6000, words)["digest"] in out["result"]["messages"][0]["text"]


@needs_node
@pytest.mark.parametrize("trigger", ["manual", "auto"])
def test_a_subagents_compaction_is_left_to_claude_code(folder, trigger):
    out = hook(session(folder, 5), agentId="agent-1", trigger=trigger)
    assert out["next"] == [out["given"]] and out["runs"] == []
    assert out["result"]["messages"][0]["text"] == "CORE SUMMARY"


@needs_node
def test_turned_off_it_does_nothing(folder):
    out = hook(session(folder, 5), options={"enabled": False, "budgetTokens": 40000})
    assert out["next"] == [out["given"]] and out["runs"] == [] and out["toasts"] == []


def says(stdout, code=0):
    return {"run": {"exitCode": code, "stdout": stdout if isinstance(stdout, str) else json.dumps(stdout), "stderr": "flashfold: no" if code else ""}}


ANSWER = {"digest": "<flashfold>D</flashfold>", "keep": 1, "tokens_before": 900, "tokens_after": 90}

FAILURES = {
    "cannot start": {"run": {"error": "spawn sh ENOENT"}},
    "timed out": {"run": {"error": "timed out"}},
    "exit code": says("", 1),
    "exit code with an answer": says(ANSWER, 3),
    "nothing printed": says(""),
    "not json": says("Traceback (most recent call last)"),
    "cut short": says(json.dumps(ANSWER)[:-9]),
    "null": says("null"),
    "a list": says([]),
    "empty": says({}),
    "no digest": says({k: v for k, v in ANSWER.items() if k != "digest"}),
    "blank digest": says({**ANSWER, "digest": " "}),
    "digest of the wrong type": says({**ANSWER, "digest": 5}),
    "no keep": says({k: v for k, v in ANSWER.items() if k != "keep"}),
    "keep below zero": says({**ANSWER, "keep": -1}),
    "keep past the end": says({**ANSWER, "keep": 10**6}),
    "keep not whole": says({**ANSWER, "keep": 1.5}),
    "keep as text": says({**ANSWER, "keep": "1"}),
    "no session info": {"info": {"error": "no session"}},
    "no transcript": {"info": {"platform": "macos"}},
    "blank transcript": {"info": {"transcriptPath": ""}},
}


@needs_node
@pytest.mark.parametrize("why", FAILURES)
def test_whatever_goes_wrong_claude_code_compacts(folder, why):
    assert_fell_back(hook(session(folder, 5), fake=FAILURES[why]))


@needs_node
def test_a_toast_that_fails_does_not_cost_the_compaction(folder):
    assert_fell_back(hook(session(folder, 5), fake={**FAILURES["exit code"], "toast": {"error": "no screen"}}))


@needs_node
def test_a_failed_precompute_makes_no_model_call(folder):
    out = hook(session(folder, 5), fake=FAILURES["exit code"], trigger="precompute")
    assert out["next"] == [] and out["result"]["skip"].strip()  # nothing is kept; the compaction that comes is made afresh


@needs_node
def test_a_real_refusal_ends_in_claude_codes_compaction(folder):
    s = session(folder, 5)
    s.path.write_text("")
    assert_fell_back(hook(s))


@needs_node
@posix
def test_without_python_claude_code_compacts(folder, home, plugin, tmp_path):
    env = env_of(home, PATH=tools(tmp_path / "bare"))
    if run(launch(plugin, "--version"), env=env).returncode == 0:
        pytest.skip("the launcher found a Python outside PATH on this machine")
    assert_fell_back(hook(session(folder, 5), plugin, env))


# ============================================================= 3. the launcher


def launch(plugin, *args):
    p = plugin / "claude-code" / "flashfold.sh"
    return [p, *args] if os.access(p, os.X_OK) else ["sh", p, *args]


OLD = f"""case "$1" in
--version|-V) echo "Python 3.9.6" ;;
-c) shift; exec "{PYTHON}" -c '
import sys, collections
sys.version_info = collections.namedtuple("version_info", "major minor micro releaselevel serial")(3, 9, 6, "final", 0)
sys.version, sys.hexversion = "3.9.6 (default)", 0x030906F0
code = sys.argv[1]; sys.argv = ["-c"] + sys.argv[2:]
exec(code)' "$@" ;;
*) echo "Python 3.9 was asked to run flashfold" >&2; exit 97 ;;
esac
"""

UV = f"""echo "$@" >> "$0.log"
case "$1" in
--version) echo "uv 0.9.0"; exit ;;
python) echo "{PYTHON}"; exit ;;
run) shift ;;
esac
while [ $# -gt 0 ]; do
  case "$1" in
  python*) shift; exec "{PYTHON}" "$@" ;;
  -m) exec "{PYTHON}" "$@" ;;
  -p|--python|--with|--project|--directory|--python-preference) shift 2 ;;
  *) shift ;;
  esac
done
exit 98
"""


@posix
def test_the_launcher_can_be_run():
    assert LAUNCHER.stat().st_mode & stat.S_IXUSR


@posix
def test_the_launcher_passes_arguments_input_and_exit_code_through(folder, home, plugin, path):
    env = env_of(home, PATH=path)
    odd = folder.parent / "a folder with 'quotes' $HOME *"
    s = session(odd, 30)
    r = run(launch(plugin, "claude-compact", "--transcript", s.path, "--budget", 5000), payload(s, "数据库"), env=env)
    assert r.returncode == 0 and r.err == "", r.err
    assert json.loads(r.out) == compact(s, 5000, "数据库")
    wrong = run(launch(plugin, "claude-compact", "--transcript", s.path), b"not json", env=env)
    straight = cli(s.path, b"not json")
    assert (wrong.returncode, wrong.out, wrong.err) == (straight.returncode, "", straight.err)
    assert run(launch(plugin, "no-such-command"), env=env).returncode == 2


@posix
@pytest.mark.parametrize("newer", ["python3_12", "python", "uv"])
def test_the_launcher_looks_past_a_python_that_is_too_old(folder, home, plugin, tmp_path, newer):
    bin_ = tools(tmp_path / "bin", python3=OLD, **{newer: UV if newer == "uv" else works()})
    s = session(folder, 20)
    r = run(launch(plugin, "claude-compact", "--transcript", s.path, "--budget", 4000), payload(s), env=env_of(home, PATH=bin_))
    assert r.returncode == 0, r.err
    assert json.loads(r.out) == compact(s, 4000)


@posix
@pytest.mark.parametrize("old", [{}, {"python3": OLD, "python": OLD}])
def test_with_no_python_the_launcher_says_so(home, plugin, tmp_path, old):
    r = run(launch(plugin, "--version"), env=env_of(home, PATH=tools(tmp_path / "bin", **old)))
    if r.returncode == 0:
        pytest.skip("the launcher found a Python outside PATH on this machine")
    refused(r)
    assert "python" in r.err.lower() and "3.10" in r.err


@posix
def test_the_launcher_runs_its_own_flashfold_whatever_is_around(folder, home, plugin, path, tmp_path):
    """Claude Code starts it in the user's project, which may hold a json.py or another flashfold."""
    around = tmp_path / "project"
    (around / "flashfold").mkdir(parents=True)
    for name in ("json.py", "types.py", "flashfold/__init__.py", "flashfold/__main__.py"):
        (around / name).write_text("raise SystemExit('the wrong module ran')")
    s = session(folder, 20)
    for extra in ({}, {"PYTHONPATH": around}):
        env = env_of(home, PATH=path, **({"PYTHONPATH": around / "nothing"} if not extra else {}))
        r = run(launch(plugin, "claude-compact", "--transcript", s.path, "--budget", 4000), payload(s), env=env, cwd=around)
        assert r.returncode == 0, r.err
        assert json.loads(r.out) == compact(s, 4000)


# ============================================================= 4. the manifests


def loaded(p):
    return json.loads(p.read_text(encoding="utf-8"))


def servers(plugin):
    """The MCP servers the plugin brings: in its manifest, in a file the manifest names, or in .mcp.json."""
    named = loaded(plugin / ".claude-plugin" / "plugin.json").get("mcpServers", ".mcp.json")
    found = loaded(plugin / named) if isinstance(named, str) else named
    return found.get("mcpServers", found)


def modules(plugin):
    """The hook modules the manifest leads to, as paths."""
    named = loaded(plugin / ".claude-plugin" / "plugin.json").get("hooks", "hooks/hooks.json")
    assert isinstance(named, str), "Claude Code ignores modules written into plugin.json itself"
    return [((plugin / named).parent / m).resolve() for m in loaded(plugin / named)["modules"]]


def test_every_version_is_the_same():
    version = re.search(r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    assert loaded(MANIFEST)["version"] == version
    assert run([sys.executable, "-m", "flashfold", "--version"], env=env_of(PYTHONPATH=SRC)).out.split()[1] == version
    entry = next(p for p in loaded(MARKETPLACE)["plugins"] if p["name"] == "flashfold")
    assert entry.get("version", version) == version


def test_the_repository_is_a_marketplace_that_offers_the_plugin():
    market = loaded(MARKETPLACE)
    assert market["name"] and market["owner"]["name"]
    entry = next(p for p in market["plugins"] if p["name"] == "flashfold")
    assert (ROOT / entry["source"]).resolve() == ROOT
    assert loaded(MANIFEST)["name"] == "flashfold" and loaded(MANIFEST)["description"]


def test_the_manifest_names_the_hook_module_and_its_options():
    assert modules(ROOT) == [HOOK.resolve()]
    options = loaded(MANIFEST)["userConfig"]
    assert options["enabled"]["type"] == "boolean" and options["enabled"]["default"] is True
    assert options["budgetTokens"]["type"] == "number" and options["budgetTokens"]["default"] == 40000


def bundled(plugin, env):
    """The bundled server's command line and variables, as Claude Code fills them in."""
    (server,) = servers(plugin).values()

    def fill(v):
        return v.replace("${CLAUDE_PLUGIN_ROOT}", str(plugin))

    return [fill(a) for a in [server["command"], *server.get("args", [])]], {**env, "CLAUDE_PLUGIN_ROOT": str(plugin), **{k: fill(v) for k, v in server.get("env", {}).items()}}


@posix
@needs_node
@pytest.mark.parametrize("config", [None, "claude-work"])
def test_installed_the_two_halves_work_together(folder, home, plugin, path, config):
    """Compact through the hook, then read a ref of its digest through the server the plugin brings, with only a Python on
    the machine. Claude Code can keep its sessions elsewhere than ~/.claude."""
    if config:
        folder = home / config / "projects" / PROJECT
    env = env_of(home, PATH=path, **({"CLAUDE_CONFIG_DIR": home / config} if config else {}))
    s = session(folder)
    out = hook(s, plugin, env, {"budgetTokens": 8000})
    assert out["next"] == [], out["toasts"]
    argv, env = bundled(plugin, env)
    assert_refs_read_back(home, f"{PROJECT}/{SID}", out["result"]["messages"][0]["text"], argv=argv, env=env)


@pytest.mark.skipif(shutil.which("claude") is None, reason="needs Claude Code")
def test_claude_code_accepts_the_plugin(plugin, home):
    home.mkdir()
    r = run([shutil.which("claude"), "plugin", "validate", "--json", plugin], env=env_of(home))
    assert r.returncode == 0, r.out + r.err
    report = json.loads(r.out)
    assert report["success"] and [m["path"] for m in report["provides"]["modules"]] == ["claude-code/register.js"]
    assert [m["type"] for m in report["provides"]["mcpServers"]] == ["stdio"]
    assert '"hasCatch": false' not in json.dumps(report)
    assert "ignored at runtime" not in json.dumps(report)

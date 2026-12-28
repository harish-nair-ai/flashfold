"""The OpenCode plugin: the `opencode-fold` and `opencode-recall` commands, the plugin that calls them, and its package.

As for the Pi extension, every test runs the real thing as a process on a session shaped like the ones OpenCode 1.18.30
keeps: the command line, and the plugin in node with a stand-in for OpenCode that loads it and calls its hooks the same way.
Tokens are counted by the library's own rule, four characters each."""
import copy
import json
import math
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import ROOT
from test_claude_plugin import shipped
from test_pi_extension import (  # noqa: F401  (env, home, path and plugin are fixtures)
    BASE64,
    HANGS,
    PACKAGE,
    REQUEST,
    SRC,
    TOOL,
    cli,
    env,
    env_of,
    gone,
    home,
    launcher,
    loaded,
    needs_node,
    numbered_refs,
    numbers,
    path,
    plugin,
    posix,
    prints,
    refused,
    run,
    some_refs,
    tools,
)

HARNESS = ROOT / "tests" / "opencode_harness.mjs"
BIG = {"providerID": "acme", "modelID": "big"}
SMALL = {"foldAt": 8000, "budgetTokens": 3000}


# ------------------------------------------------------------- a session, as OpenCode keeps it


class Session:
    """The messages of one session, in the shapes of @opencode-ai/sdk 1.18.30 and of what its hook was seen to get."""

    def __init__(self, sid="ses_d426ba054ffemJKwP9maF5jW4a"):
        self.sid, self.messages, self.n = sid, [], 0

    def _id(self, kind):
        self.n += 1
        return f"{kind}_{self.n:06d}{self.sid[4:12]}"

    def part(self, type_, /, **fields):
        """A part of the newest message."""
        m = self.messages[-1]
        m["parts"].append({"type": type_, **fields, "id": self._id("prt"), "sessionID": self.sid, "messageID": m["info"]["id"]})
        return m["parts"][-1]

    def user(self, text=None, **part):
        self.messages.append({"info": {"role": "user", "time": {"created": 1798471695000 + self.n}, "agent": "build", "model": dict(BIG), "id": self._id("msg"), "sessionID": self.sid}, "parts": []})
        if text is not None:
            self.part("text", text=text, **part)
        return self.messages[-1]

    def step(self, text="", calls=(), think=False, **info):
        """One answer of the model. OpenCode keeps a call and its result in one part."""
        parent = next((m["info"]["id"] for m in reversed(self.messages) if m["info"]["role"] == "user"), "msg_0")
        at = 1798471695000 + self.n
        none = {"input": 0, "output": 0, "reasoning": 0, "cache": {"read": 0, "write": 0}}  # many local providers tell no usage
        self.messages.append({"info": {
            "parentID": parent, "role": "assistant", "mode": "build", "agent": "build", "path": {"cwd": "/home/me/shop", "root": "/home/me/shop"}, "cost": 0, "tokens": none, "modelID": "big",
            "providerID": "acme", "time": {"created": at, "completed": at + 1}, "finish": "tool-calls" if calls else "stop", "id": self._id("msg"), "sessionID": self.sid, **info}, "parts": []})
        self.part("step-start", snapshot="SNAPSHOTHASH")
        if think:
            self.part("reasoning", text="SECRETTHOUGHT about it", time={"start": at, "end": at}, metadata={"anthropic": {"signature": "THOUGHTSIGNATURE"}})
        if text:
            self.part("text", text=text, time={"start": at, "end": at}, metadata={"openai": {"itemId": "TEXTMETADATA"}})
        for name, given, output, *more in calls:
            self.tool(name, given, output, *more)
        self.part("step-finish", reason="tool-calls" if calls else "stop", tokens=none, cost=0, snapshot="SNAPSHOTHASH")
        return self.messages[-1]

    def tool(self, name, given, output, status="completed", **more):
        when = {"start": 1798471695000, "end": 1798471695001}
        if status == "completed":
            state = {"status": status, "input": given, "output": output, "title": "TOOLTITLE", "metadata": {"preview": "TOOLMETADATA"}, "time": when, **more}
        elif status == "error":
            state = {"status": status, "input": given, "error": output, "metadata": {"preview": "TOOLMETADATA"}, "time": when, **more}
        elif status == "running":
            state = {"status": status, "input": given, "time": {"start": when["start"]}, **more}
        else:
            state = {"status": status, "input": given, "raw": ""}
        return self.part("tool", tool=name, callID=self._id("call"), state=state, metadata={"google": {"thoughtSignature": "CALLSIGNATURE"}})

    def work(self, first, turns, lines=12):
        """Turns of about 300 tokens (at 12 lines) that each hold their own number in what was asked, run, read and answered."""
        for t in range(first, first + turns):
            k = f"{t:04d}"
            self.user(f"TASK{k}: please fix handler_{k} in src/mod_{k}.py and keep the tests green.")
            self.step(f"Reading the module for step {t}.", [("read", {"filePath": f"src/mod_{k}.py"}, "\n".join(f"{i:4d}  def handler_{k}_{i}(x): return x  # {'pad ' * 6}" for i in range(lines)))], think=True)
            self.step("", [("bash", {"command": f"pytest tests/test_{k}.py"}, f"FAILED tests/test_{k}.py: ValueError: bad value {k}", "error" if t % 4 == 0 else "completed"),
                           ("grep", {"pattern": f"handler_{k}"}, f"src/mod_{k}.py:1:def handler_{k}")])
            self.step(f"DONE{k}: handler_{k} is fixed, 12 passed.", think=True)
        return self

    def chat(self, times=1):
        """A few words more."""
        for _ in range(times):
            self.user("Thanks, go on.")
            self.step("Will do.")
        return self

    def compacted(self, summary, tail=None):
        """OpenCode compacts by itself: a user message that asks for it, the summary, and "continue". `tail` messages stay."""
        start = {} if tail is None else {"tail_start_id": self.messages[-tail]["info"]["id"]}
        asked = self.user()
        self.part("compaction", auto=True, **start)
        self.step(summary, summary=True, mode="compaction", agent="compaction", parentID=asked["info"]["id"])
        self.user("Continue if you have next steps, or stop and ask for clarification if you are unsure how to proceed.", synthetic=True, metadata={"compaction_continue": True})
        return self

    def seen(self):
        """What the hook gets, from OpenCode's filterCompacted: nothing from before a compaction but its tail, which then comes after the summary."""
        ms = self.messages
        done = {m["info"]["parentID"] for m in ms if m["info"].get("summary") is True and m["info"].get("finish") and not m["info"].get("error")}
        at = next((i for i in range(len(ms) - 1, -1, -1) if ms[i]["info"]["id"] in done), None)
        if at is None:
            return copy.deepcopy(ms)
        start = next(p for p in ms[at]["parts"] if p["type"] == "compaction").get("tail_start_id")
        tail = [] if start is None else ms[next(i for i, m in enumerate(ms) if m["info"]["id"] == start):at]
        return copy.deepcopy(ms[at:at + 2] + tail + ms[at + 2:])


def session(turns=40, **kw):
    return Session().work(0, turns, **kw)


def size(messages):
    chars = 0
    for p in (p for m in messages for p in m["parts"]):
        if p["type"] == "text":
            chars += len(p["text"])
        elif p["type"] == "tool":
            chars += len(json.dumps(p["state"]["input"])) + len(p["state"].get("output") or p["state"].get("error") or "")
    return math.ceil(chars / 4)


def newest_request(messages):
    """What the user typed last: not what OpenCode or a plugin adds to a message or writes in the user's name."""
    for m in reversed(messages):
        said = [p["text"] for p in m["parts"] if p["type"] == "text" and not p.get("synthetic") and not p.get("ignored")]
        if m["info"]["role"] == "user" and said:
            return "\n".join(said)


def text_of(messages):
    return json.dumps(messages, ensure_ascii=False)


# ------------------------------------------------------------- running the commands


def fold(messages, budget=None, **kw):
    r = cli("opencode-fold", {"messages": messages}, *(() if budget is None else ("--budget", budget)), **kw)
    assert r.returncode == 0, r.err[-800:]
    out = json.loads(r.out)
    assert set(out) == {"digest", "keep", "tokens_before", "tokens_after"}
    assert isinstance(out["digest"], str) and out["digest"].strip() and TOOL in out["digest"]
    assert all(type(out[k]) is int for k in ("keep", "tokens_before", "tokens_after"))
    assert 0 < out["keep"] < len(messages), "the newest message always stays"
    kept = messages[out["keep"]:]
    after = size(kept) + math.ceil(len(out["digest"]) / 4)
    for said, real in ((out["tokens_before"], size(messages)), (out["tokens_after"], after)):
        assert real / 2 <= said <= real * 2 + 50, (said, real)
    if size(kept[-1:]) < (budget or 40000) / 3:
        assert after <= (budget or 40000) * 1.1
    assert newest_request(messages) in out["digest"] or newest_request(messages) == newest_request(kept)
    return out


def recall(messages, env=None, **ask):
    r = cli("opencode-recall", {"messages": messages, **ask}, env=env)
    assert r.returncode == 0, r.err[-800:]
    out = json.loads(r.out)
    assert set(out) == {"text"} and isinstance(out["text"], str) and out["text"].strip()
    return out["text"]


def assert_refs_read_back(messages, *digests):
    asked = {pair for d in digests for pair in some_refs(d).items()}
    with ThreadPoolExecutor(8) as pool:
        for (ref, number), text in zip(asked, pool.map(lambda a: recall(messages, ref=a[0], maxChars=100000), asked)):
            assert numbers(text) == {number}, f"{ref} should read back turn {number}: {text[:200]}"


# ============================================================= 1. opencode-fold


@pytest.mark.parametrize("budget, turns, lines", [(3000, 40, 12), (8000, 60, 12), (None, 75, 120)])
def test_a_long_session_fits_the_budget_and_keeps_its_latest_messages(budget, turns, lines):
    s = session(turns, lines=lines)
    assert size(s.messages) > 2 * (budget or 40000)
    out = fold(s.messages, budget)
    assert out["tokens_after"] < out["tokens_before"] / 2
    assert f"DONE{turns - 1:04d}" in text_of(s.messages[out["keep"]:])


def test_the_digest_covers_all_that_is_not_kept():
    s = session(40)
    out = fold(s.messages, 6000)
    kept = numbers(text_of(s.messages[out["keep"]:]))
    assert numbers(out["digest"]) | kept == {f"{t:04d}" for t in range(40)}
    assert "TASK0000: please fix handler_0000" in out["digest"]


def test_a_larger_budget_keeps_more_word_for_word():
    s = session(60)
    keeps = [fold(s.messages, b)["keep"] for b in (2000, 6000, 12000)]
    assert keeps == sorted(keeps, reverse=True) and keeps[0] > keeps[-1]


def long_turn(turns=10, steps=60, wide=1200):
    s = session(turns)
    s.user(REQUEST)
    for i in range(steps):
        s.step(f"Step {i}.", [("bash", {"command": f"step {i}"}, f"output {i} " + "w" * wide)], think=True)
    return s


def test_the_newest_request_survives_a_long_run_of_tool_work():
    s = long_turn()
    out = fold(s.messages, 5000)
    assert REQUEST not in text_of(s.messages[out["keep"]:]), "the test needs the request cut"
    assert REQUEST in out["digest"]


def test_what_opencode_writes_in_the_users_name_is_not_the_newest_request():
    """After a background task or a compaction it sends a user message of its own, and it adds texts to the user's."""
    s = session(10)
    s.user(REQUEST)
    s.part("text", text="Called the Read tool with the following input: {}", synthetic=True)
    s.part("text", text="NOTFORTHEMODEL", ignored=True)
    for i in range(30):
        s.step(f"Step {i}.", [("bash", {"command": f"step {i}"}, "w" * 1200)])
    s.user("Summarize the task tool output above and continue with your task.", synthetic=True)
    for i in range(30, 60):
        s.step(f"Step {i}.", [("bash", {"command": f"step {i}"}, "w" * 1200)])
    digest = fold(s.messages, 5000)["digest"]
    assert REQUEST in digest and "NOTFORTHEMODEL" not in digest


@pytest.mark.parametrize("who", ["user", "tool"])
def test_a_newest_message_larger_than_the_budget_stays(who):
    """The model has not read it yet. Folding it would have the model fetch it again, for ever."""
    s = session(20)
    if who == "user":
        s.user("PASTED " + "a line of a log\n" * 3000)
    else:
        s.user("TASK0099: read the log")
        s.step("", [("read", {"filePath": "big.log"}, "a line of a log\n" * 3000)])
    out = fold(s.messages, 3000)  # checks that the last message is kept
    assert out["keep"] >= 60 and len(out["digest"]) < 3000 * 4 * 1.1


def everything():
    """A session with each type of part OpenCode has, all of it before the last turns."""
    s = Session()
    s.user("ASKED: look at the shop")
    s.messages[-1]["info"].update(system="SYSTEMPROMPT", summary={"title": "TURNTITLE", "body": "TURNBODY", "diffs": [{"file": "a", "before": "DIFFTEXT", "after": "DIFFTEXT", "additions": 1, "deletions": 1}]})
    s.user("PICTURED: this is the error")
    s.part("file", mime="image/png", filename="shot.png", url=f"data:image/png;base64,{BASE64}")
    s.part("file", mime="text/plain", filename="till.py", url="file:///home/me/shop/till.py", source={"type": "file", "path": "till.py", "text": {"value": "SOURCETEXT", "start": 0, "end": 9}})
    s.part("text", text="IGNOREDTEXT the model does not get", ignored=True)
    s.part("agent", name="explore", source={"value": "@explore", "start": 0, "end": 8})
    s.step("ANSWERED: reading", [("read", {"filePath": "src/till.py"}, "def open_till(): RESULTED"), ("bash", {"command": "make receipts"}, "the quokka said no", "error")], think=True)
    s.tool("read", {"filePath": "shot.png"}, "SHOTREAD fine", attachments=[{"type": "file", "mime": "image/png", "url": f"data:image/png;base64,{BASE64}", "id": "prt_a", "sessionID": s.sid, "messageID": "msg_a"}])
    s.tool("bash", {"command": "sleep --interrupted"}, None, "running")
    s.tool("bash", {"command": "sleep --pending"}, None, "pending")
    s.part("patch", hash="PATCHHASH", files=["src/till.py"])
    s.part("snapshot", snapshot="SNAPSHOTHASH")
    s.part("retry", attempt=1, error={"name": "APIError", "data": {"message": "RETRYERROR", "isRetryable": True}}, time={"created": 1})
    s.step("", finish=None, error={"name": "MessageAbortedError", "data": {"message": "ABORTERROR"}})["parts"].clear()  # stopped before it said a word
    s.step("SPOKEN then stopped", error={"name": "MessageAbortedError", "data": {"message": "ABORTERROR"}})
    s.user()
    s.part("subtask", prompt="look around", description="look", agent="explore")
    s.step("", [("task", {"description": "look", "prompt": "SUBTASKED look around", "subagent_type": "explore"}, "TASKRESULT all is well")])
    return s


#: What the model saw, and what it did not see or is not for a digest.
SEEN = ("ASKED", "PICTURED", "ANSWERED", "src/till.py", "make receipts", "quokka said no", "sleep --interrupted")
UNSEEN = ("SECRETTHOUGHT", "THOUGHTSIGNATURE", "TEXTMETADATA", "CALLSIGNATURE", BASE64[:24], "SYSTEMPROMPT", "TURNBODY", "DIFFTEXT", "SOURCETEXT", "IGNOREDTEXT", "TOOLMETADATA", "PATCHHASH",
          "SNAPSHOTHASH", "RETRYERROR")


def test_every_type_of_part_is_told_as_the_model_saw_it():
    s = everything().work(1, 30)
    digest = fold(s.messages, 6000)["digest"]
    assert [w for w in SEEN if w not in digest] == []
    assert [w for w in UNSEEN if w in digest] == []


def test_recall_finds_every_type_of_part_too():
    s = everything()
    words = ("PICTURED", "RESULTED", "SHOTREAD", "SPOKEN", "TASKRESULT", "SUBTASKED")
    with ThreadPoolExecutor(6) as pool:
        for word, text in zip(words, pool.map(lambda w: recall(s.messages, query=w), words)):
            assert word in text and "[m" in text and not [w for w in UNSEEN if w in text]
    assert "failed" in recall(s.messages, query="quokka said no")
    for hidden in ("SECRETTHOUGHT", "IGNOREDTEXT"):
        assert f"{hidden} " not in recall(s.messages, query=hidden)


def test_the_summary_of_opencodes_own_compaction_is_told():
    s = session(20).compacted("## Goal\nONLYINTHESUMMARY wombat export", tail=4).work(20, 30)
    seen = s.seen()
    out = fold(seen, 5000)
    assert "ONLYINTHESUMMARY" in out["digest"]
    assert numbers(out["digest"]) <= {f"{t:04d}" for t in range(19, 50)}
    assert_refs_read_back(seen, out["digest"])


def test_every_ref_holds_as_the_session_grows():
    s, digests = session(30), []
    for first in (30, 45):
        digests.append(fold(s.messages, 5000)["digest"])
        s.work(first, 15)
    digests.append(fold(s.messages, 5000)["digest"])
    s.chat(3)
    assert_refs_read_back(s.messages, *digests)


def test_refs_hold_when_opencode_clears_old_results_or_marks_old_messages():
    """Its pruning marks a result as cleared, and a finished turn gets a title and its diffs. Neither moves a message."""
    s = session(30)
    digest = fold(s.messages, 5000)["digest"]
    for m in s.messages[:80]:
        if m["info"]["role"] == "user":
            m["info"]["summary"] = {"title": "t", "diffs": []}
        for p in m["parts"]:
            if p["type"] == "tool" and p["state"]["status"] == "completed":
                p["state"]["time"]["compacted"] = 1798471699000
    assert_refs_read_back(s.messages, digest)


def test_messages_and_parts_it_does_not_know_are_passed_over():
    s = session(10)
    s.user("TASK0010: go on")
    for odd in ({"type": "from-the-future", "payload": ["FUTURE"], "data": BASE64}, {"type": "text"}, {"type": "text", "text": None}, {"type": "tool"}, {"type": "tool", "tool": "x", "callID": "c", "state": None},
                {"type": "tool", "tool": "x", "callID": "c2", "state": {"status": "completed", "input": None, "output": None}}, {"type": "file"}, {"type": None}, {}, None, 5):
        s.messages[-1]["parts"].append(odd)
        s.step("")["parts"].append(odd)
    s.messages += [{"info": {"role": "martian", "id": "m1", "sessionID": s.sid}, "parts": []}, {"info": {"role": "user", "id": "m2", "sessionID": s.sid}, "parts": None}, {"info": None, "parts": []}, {}]
    s.work(11, 20)
    r = cli("opencode-fold", {"messages": s.messages}, "--budget", 5000)
    assert r.returncode == 0, r.err
    digest = json.loads(r.out)["digest"]
    assert "TASK0000" in digest and BASE64[:24] not in digest
    assert_refs_read_back(s.messages, digest)


# ============================================================= 2. opencode-recall


def test_recall_takes_a_ref_a_query_or_both():
    s = session(20)
    ref, number = next((r, n) for r, n in numbered_refs(fold(s.messages, 3000)["digest"]).items() if r[0] == "m")
    by_ref = recall(s.messages, ref=ref)
    assert numbers(by_ref) == {number}
    # OpenCode tells the model that every parameter is needed, so it sends the ones it has no use for empty.
    assert recall(s.messages, ref=ref, query="", maxChars=None) == recall(s.messages, ref=ref, query=None, maxChars=0) == by_ref
    assert recall(s.messages, ref="", query="DONE0004") == recall(s.messages, query="DONE0004")
    assert "bad value 0013" in recall(s.messages, query="ValueError bad value 0013")
    assert recall(s.messages, ref=ref, query="handler")
    for missing in ("m99999", "t99", "quokka"):
        assert not numbers(recall(s.messages, ref=missing))


def test_recall_minds_max_chars():
    s = Session()
    s.user("TASK0001: read it")
    s.step("", [("read", {"filePath": "big.log"}, "a line of the big file\n" * 9000)])
    short, long = (recall(s.messages, query="big file", maxChars=n) for n in (500, 20000))
    assert len(short) <= 750 < 5000 < len(long) <= 22000


# ============================================================= 3. both commands as processes


def test_same_input_same_output_and_nothing_is_written(home, tmp_path):
    s = session(30)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    runs = [cli("opencode-fold", {"messages": s.messages}, "--budget", 4000, env=env_of(home, PYTHONPATH=SRC, PYTHONHASHSEED=seed), cwd=cwd) for seed in (0, 1, 77)]
    assert not any(r.returncode for r in runs), runs[0].err
    assert len({r.out for r in runs}) == 1 and json.loads(runs[0].out)
    recall(s.messages, env=env_of(home, PYTHONPATH=SRC), query="DONE0004")
    assert not home.exists() and list(cwd.iterdir()) == []


def test_a_session_of_thousands_of_messages_takes_seconds():
    s = session(750)
    assert len(s.messages) == 3000
    t = time.monotonic()
    fold(s.messages)
    recall(s.messages, query="DONE0400")
    assert time.monotonic() - t < 10


def test_text_in_any_language_under_a_plain_locale():
    s = Session()
    s.user("TASK0066: naïve café 数据库 🦘 and half an emoji \ud83d here")
    s.step("Готово ✅ \u2028 done")
    s.work(0, 20)
    env = env_of(PYTHONPATH=SRC, LC_ALL="C", PYTHONUTF8=0)
    assert "数据库 🦘" in fold(s.messages, 4000, env=env)["digest"]
    assert "Готово ✅" in recall(s.messages, env=env, query="Готово")


GOOD = session(3).messages
BAD = [b"", b"not json", b"\xff\xfe\x00", b"[]", b"null", b"5", b"{}", b'{"messages": [' + b"[" * 100000, *({"messages": m, "query": "x"} for m in (None, {}, [], "m1", ["m1"]))]


@pytest.mark.parametrize("ask", BAD, ids=lambda a: repr(a)[-40:])
def test_opencode_fold_refuses_a_bad_request(ask):
    refused(cli("opencode-fold", ask))


@pytest.mark.parametrize("ask", [*BAD, *({"messages": GOOD, **more} for more in (
    {}, {"ref": None, "query": None}, {"ref": "", "query": "  "}, {"ref": 5}, {"query": ["x"]}, {"maxChars": 500}))], ids=lambda a: repr(a)[-40:])
def test_opencode_recall_refuses_a_bad_request(ask):
    refused(cli("opencode-recall", ask))


def test_bad_budgets_are_refused():
    s = session(20)
    fold(s.messages, 3000)  # the same call is fine with a good budget
    for budget in ("abc", "nan", "-1"):
        refused(cli("opencode-fold", {"messages": s.messages}, f"--budget={budget}"), one_line=False)


# ============================================================= 4. the plugin


def counted(plugin, first="", then=None):
    """The shipped launcher behind one that counts its starts. `first` and `then` are scripts for the first start and the
    later ones; one that does not exit goes on to the real thing."""
    at = plugin / "claude-code"
    (at / "real.sh").write_bytes((at / "flashfold.sh").read_bytes())
    then = first if then is None else then
    return launcher(plugin, f'if [ -f "$0.starts" ]; then echo x >>"$0.starts"\n:\n{then}\nelse echo x >>"$0.starts"\n:\n{first}\nfi\nexec sh "${{0%flashfold.sh}}real.sh" "$@"\n')


def opencode(plugin, steps, env, options=SMALL, cwd=None, hurry=None, module="opencode/flashfold.js"):
    """What OpenCode has after each step, in one process."""
    ask = {"module": str(plugin / module), "steps": steps, "hurry": hurry, "starts": str(plugin / "claude-code" / "flashfold.sh.starts"), **({} if options is ... else {"options": options})}
    r = run([shutil.which("node"), HARNESS], json.dumps(ask).encode(), env=env, cwd=cwd or plugin.parent, timeout=60)
    assert r.returncode == 0, r.err[-1500:]
    out = json.loads(r.out)
    assert len(out["results"]) == len(steps) and out["plugins"] == 1
    return out["results"]


def ask(s, **more):
    """One model request as the session stands."""
    seen = s.seen() if isinstance(s, Session) else copy.deepcopy(s)
    return {"request": seen, **({"stored": copy.deepcopy(s.messages)} if isinstance(s, Session) else {}), **more}


def ask_recall(s, **given):
    return {"recall": given, "sessionID": s.sid}


def tells(s, context, agent="build", provider="acme", model="big"):
    limit = {"context": context, "output": 4000}
    return {"params": {"sessionID": s.sid, "agent": agent, "model": {"id": model, "providerID": provider, "name": model, "limit": limit, "status": "active", "options": {}, "headers": {}}}}


def assert_untouched(got, step):
    assert got.get("error") is None, got["error"]
    assert got["messages"] == step["request"]


def digest_in(got, step, budget=SMALL["budgetTokens"]):
    """The digest a request got, once all that must hold of it does."""
    assert got.get("error") is None, got["error"]
    sent, (first, *kept) = step["request"], got["messages"]
    assert got["messages"] != sent, "nothing was folded"
    assert first["info"]["role"] == "user" and first["info"]["sessionID"] == sent[0]["info"]["sessionID"] and first["info"]["id"]
    assert {"time", "agent", "model"} <= set(first["info"])
    (part,) = first["parts"]
    assert part["type"] == "text" and not part.get("ignored")
    assert 0 < len(kept) < len(sent) and kept == sent[-len(kept):], "what is kept must be the latest messages exactly as they were"
    assert TOOL in part["text"] and not re.search(r"(?<!flashfold_)\brecall`? tool", part["text"])
    assert newest_request(sent) in part["text"] or newest_request(sent) == newest_request(kept)
    assert budget is None or size(got["messages"]) <= budget * 1.1
    assert not [t for t in got["toasts"] if t["variant"] in ("error", "warning")]
    return part["text"]


def told(got):
    assert got.get("error") is None and isinstance(got["text"], str), got
    return got["text"]


def assert_the_tool_reads_back(plugin, env, s, steps, digests):
    """Refs of all these digests, asked in one process after the requests in `steps`."""
    refs = sorted({pair for digest in digests for pair in some_refs(digest).items()})
    *_, read = opencode(plugin, [*steps, {"together": [ask_recall(s, ref=ref, maxChars=100000) for ref, _ in refs]}], env)
    for (ref, number), got in zip(refs, read["together"]):
        assert numbers(told(got)) == {number}, f"{ref} should read back turn {number}"


@needs_node
@posix
def test_a_small_conversation_is_left_alone_and_nothing_is_started(plugin, env):
    s, steps = Session(), []
    for t in range(4):
        steps.append(ask(s.work(t * 4, 4)))
    assert 4000 < size(s.messages) < 6000
    for got, step in zip(opencode(counted(plugin), steps, env), steps):
        assert_untouched(got, step)
        assert got["starts"] == 0 and got["toasts"] == []


@needs_node
@posix
@pytest.mark.parametrize("options", [..., None, {}, {"foldAt": "9", "budgetTokens": "9"}, {"foldAt": 0, "budgetTokens": 0}, {"foldAt": -5, "budgetTokens": -5}, {"foldAt": None, "budgetTokens": None},
                                     {"foldAt": True, "budgetTokens": [9]}], ids=repr)
def test_the_defaults(plugin, env, options):
    """Fold over 100000 tokens, to at most 40000."""
    under, over = ask(session(36, lines=120)), ask(session(75, lines=120))
    assert 65000 < size(under["request"]) < 85000 and 125000 < size(over["request"]) < 160000
    small, large = opencode(counted(plugin), [under, over], env, options)
    assert_untouched(small, under)
    assert small["starts"] == 0
    digest_in(large, over, 40000)
    assert size(large["messages"]) > 10000  # and makes some use of them


@needs_node
@posix
@pytest.mark.parametrize("bad", ["3000", 0, -1, None, True, [], {}], ids=repr)
def test_one_bad_option_does_not_spoil_the_other(plugin, env, bad):
    step = ask(session(40))
    (left,) = opencode(counted(plugin), [step], env, {"foldAt": bad, "budgetTokens": 3000})
    assert_untouched(left, step)
    (got,) = opencode(plugin, [step], env, {"foldAt": 8000, "budgetTokens": bad})
    digest_in(got, step, 8000)


@needs_node
@posix
def test_a_long_conversation_is_folded_and_the_fold_stays(plugin, env):
    """The provider's prompt cache holds only when what comes first is the same byte for byte."""
    s = session(40)
    steps = [ask(s)]
    for t in range(6):  # in steps of one turn too, and with the user's next words
        s.user(f"TASK{40 + t:04d}: next")
        steps.append(ask(s))
        s.step("Looking.", [("bash", {"command": "ls"}, "a b c " * 20)])
        steps.append(ask(s))
        s.step(f"DONE{40 + t:04d}")
    first, *later = opencode(counted(plugin), steps, env)
    digest = digest_in(first, steps[0])
    assert "TASK0000" in digest and first["starts"] == 1
    cut = first["messages"][1]
    for got, step in zip(later, steps[1:]):
        assert digest_in(got, step, None) == digest and got["messages"][1] == cut
        assert got["starts"] == 1


@needs_node
@posix
def test_the_fold_stays_when_opencode_marks_old_messages(plugin, env):
    """None of this changes what was said: the title and diffs of a finished turn, a pruned result, costs that come late,
    and the reminder of plan mode, which is added anew to the newest user message for each request and is not stored."""
    s = long_turn(10, 40)
    reminded = ask(s)
    at = next(i for i, m in enumerate(s.messages) if m["parts"][0].get("text") == REQUEST)
    reminder = {"type": "text", "text": "<system-reminder> Plan mode is active. </system-reminder>", "synthetic": True, "sessionID": s.sid, "messageID": s.messages[at]["info"]["id"]}
    reminded["request"][at]["parts"].append({**reminder, "id": "prt_reminder1"})
    again = copy.deepcopy(reminded)
    again["request"][at]["parts"][-1]["id"] = "prt_reminder2"
    s.messages[at]["info"]["summary"] = {"title": "Rework the export", "diffs": [{"file": "a.py", "additions": 1, "deletions": 0}]}
    s.messages[at + 1]["info"].update(cost=0.25, tokens={"total": 9, "input": 5, "output": 4, "reasoning": 0, "cache": {"read": 0, "write": 0}})
    s.messages[at + 1]["parts"][-2]["state"]["time"]["compacted"] = 1798471699000
    s.user("TASK0070: next")
    plain = ask(s)
    first, second, third = opencode(counted(plugin), [reminded, again, plain], env)
    digest = digest_in(first, reminded)
    assert len(first["messages"]) < len(s.messages) - at, "the test needs that message folded"
    assert digest_in(second, again, None) == digest == digest_in(third, plain, None)
    assert third["starts"] == 1


@needs_node
@posix
def test_it_folds_again_from_the_originals_and_refs_of_every_digest_hold(plugin, env):
    s, steps = session(40), []
    for first in (40, 75, 110):
        steps.append(ask(s))
        s.work(first, 35)
    steps.append(ask(s.chat()))
    counted(plugin)
    results = opencode(plugin, steps, env)
    digests = [digest_in(got, step) for got, step in zip(results, steps)]
    assert [got["starts"] for got in results] == [1, 2, 3, 4]
    assert len(set(digests)) == 4
    for digest in digests:
        assert "TASK0000" in digest
        assert digest.count("TASK0000: please fix") == 1
    assert_the_tool_reads_back(plugin, env, s, steps[-1:], digests)


@needs_node
@posix
def test_a_new_fold_owes_nothing_to_the_digest_before_it(plugin, env):
    s = session(40)
    steps = [ask(s), ask(s.work(40, 35))]
    answer = json.dumps({"digest": f"ONLYINTHEOLDDIGEST {TOOL} {newest_request(steps[0]['request'])}", "keep": 152, "tokens_before": 12000, "tokens_after": 2400})
    first, second = opencode(counted(plugin, prints(answer), ":"), steps, env)
    assert "ONLYINTHEOLDDIGEST" in digest_in(first, steps[0])
    digest = digest_in(second, steps[1])
    assert "ONLYINTHEOLDDIGEST" not in digest and "TASK0000" in digest and second["starts"] == 2


@needs_node
@posix
def test_sessions_do_not_mix(plugin, env):
    """Two sessions and a subagent's take turns and run at the same time. A subagent is a session of its own."""
    a, b, sub = Session("ses_aaaaaaaaaaaa"), Session("ses_bbbbbbbbbbbb"), Session("ses_cccccccccccc")
    a.work(0, 40), b.work(1000, 40), sub.work(2000, 8)
    steps = [ask(a), ask(sub), ask(b)]
    more = [ask(b.chat()), ask(sub.work(2008, 40)), ask(a.chat())]
    (together, *turns) = opencode(counted(plugin), [{"together": steps}, *more, *(ask_recall(s, query="handler DONE") for s in (a, b, sub))], env)
    one, small, two = together["together"]
    assert_untouched(small, steps[1])
    digests = {"0": digest_in(one, steps[0]), "1": digest_in(two, steps[2])}
    again_b, now_sub, again_a = turns[:3]
    assert digest_in(again_a, more[2], None) == digests["0"] and digest_in(again_b, more[0], None) == digests["1"]
    digests["2"] = digest_in(now_sub, more[1])
    assert again_a["starts"] == 3
    for own, digest in digests.items():
        assert {n[0] for n in numbers(digest)} == {own}
    for own, got in zip("012", turns[3:]):
        assert {n[0] for n in numbers(told(got))} == {own}


@needs_node
@posix
def test_requests_of_one_session_at_the_same_time(plugin, env):
    s = session(40)
    steps = [ask(s) for _ in range(4)]
    after = ask(s.chat())
    together, later = opencode(counted(plugin), [{"together": steps}, after], env)
    digests = {digest_in(got, step) for got, step in zip(together["together"], steps)}
    assert digests == {digest_in(later, after, None)}
    assert later["starts"] == 1, "one fold serves them all"


# ------------------------------------------------------ a history that changes


def _reword(s):
    s.messages[12]["parts"][0]["text"] = "REWORDED request"


def _result(s):
    s.messages[13]["parts"][-2]["state"]["output"] = "REWORDED result"


def _part(s):
    s.messages[12]["parts"].clear()


def _message(s):
    del s.messages[12:14]


@needs_node
@posix
@pytest.mark.parametrize("change", [_reword, _result, _part, _message])
def test_a_history_edited_before_the_cut_is_folded_anew(plugin, env, change):
    s = session(40)
    before = ask(s)
    change(s)
    after = ask(s)
    one, two = opencode(counted(plugin), [before, after], env)
    assert "TASK0003: please fix" in digest_in(one, before)
    digest = digest_in(two, after)
    assert two["starts"] == 2
    assert ("TASK0003: please fix" in digest) == (change is _result)


@needs_node
@posix
def test_a_revert_to_before_the_cut_drops_the_fold(plugin, env):
    """/undo takes messages away, and the next request goes on from there."""
    s = session(40)
    full = ask(s)
    del s.messages[40:]
    short = ask(s.work(100, 2))
    grown = ask(s.work(102, 30))
    one, two, three = opencode(counted(plugin), [full, short, grown], env)
    assert "0030" in numbers(digest_in(one, full))
    assert_untouched(two, short)
    digest = digest_in(three, grown)
    assert numbers(digest) <= {f"{t:04d}" for t in (*range(10), *range(100, 132))} and "TASK0000" in digest


@needs_node
@posix
def test_a_revert_to_after_the_cut_keeps_the_fold(plugin, env):
    s = session(40)
    full = ask(s)
    del s.messages[-2:]
    s.step("Another answer.")
    after = ask(s)
    one, two = opencode(counted(plugin), [full, after], env)
    assert digest_in(one, full) == digest_in(two, after, None) and two["starts"] == 1


@needs_node
@posix
@pytest.mark.parametrize("tail", [None, 4])
def test_opencodes_own_compaction_stands(plugin, env, tail):
    """What it summarized is not brought back, and refs of the digest before it, which its summary may quote, still hold."""
    s = session(40)
    full = ask(s)
    s.chat()
    summarized = ask(s.messages[:-4])  # it hands the hook what it is about to summarize, too
    s.compacted("## Goal\nONLYINTHESUMMARY wombat export", tail)
    small = ask(s)
    grown = ask(s.work(40, 40))
    steps = [full, summarized, small, grown]
    results = opencode(counted(plugin), steps, env)
    old = digest_in(results[0], full)
    digest_in(results[1], summarized, None)
    assert_untouched(results[2], small)
    new = digest_in(results[3], grown)
    assert "ONLYINTHESUMMARY" in new
    assert numbers(new) <= {f"{t:04d}" for t in range(39 if tail else 40, 80)}
    assert_the_tool_reads_back(plugin, env, s, steps, (old, new))


# ------------------------------------------------------ how large is too large


@needs_node
@posix
def test_the_models_limit_lowers_the_fold_point(plugin, env):
    """OpenCode tells the limit in hooks that come after the messages', so from the second request on."""
    s, other = session(40), Session("ses_other0000000").work(0, 40)
    assert 10000 < size(s.messages) < 14000
    steps = [ask(s), tells(s, 14000), ask(s), ask(other), ask(s.chat())]
    before, _, after, elsewhere, stable = opencode(counted(plugin), steps, env, ...)
    assert_untouched(before, steps[0])
    digest = digest_in(after, steps[2], 14000 * 0.6 / 1.1)  # though the budget by default is 40000
    assert_untouched(elsewhere, steps[3])
    assert digest_in(stable, steps[4], None) == digest and stable["starts"] == 1


@needs_node
@posix
def test_limits_that_do_not_count(plugin, env):
    """A model without a known limit has 0, a large one raises nothing, and titles are written by a small model."""
    s = session(40)
    for hook, options, folds in ((tells(s, 0), ..., False), (tells(s, 1000000), SMALL, True), (tells(s, 5000, "title", "acme", "tiny"), ..., False), (tells(s, None), ..., False)):
        steps = [tells(s, 200000), hook, ask(s)] if hook["params"]["agent"] == "title" else [hook, ask(s)]
        got = opencode(plugin, steps, env, options)[-1]
        digest_in(got, steps[-1]) if folds else assert_untouched(got, steps[-1])


@needs_node
@posix
def test_a_change_to_a_larger_model_raises_the_fold_point_again(plugin, env):
    s = session(40)
    for m in s.messages:
        if m["info"]["role"] == "user":
            m["info"]["model"] = {"providerID": "acme", "modelID": "huge"}
    steps = [tells(s, 9000), tells(s, 900000, model="huge"), ask(s)]
    assert_untouched(opencode(plugin, steps, env, ...)[-1], steps[-1])


@needs_node
@posix
def test_a_budget_above_the_fold_point_is_held_below_it(plugin, env):
    s = session(60)
    steps = [ask(s), ask(s.work(60, 1))]
    first, second = opencode(counted(plugin), steps, env, {"foldAt": 8000})
    digest = digest_in(first, steps[0], 8000 / 1.1)
    assert digest_in(second, steps[1], None) == digest and second["starts"] == 1, "each request would fold again"


@needs_node
@posix
def test_pictures_do_not_count_as_text(plugin, env):
    """The base64 of one screenshot is longer than foldAt. No model reads it as text."""
    s = session(4)
    s.user("TASK0004: compare")
    s.part("file", mime="image/png", filename="shot.png", url="data:image/png;base64," + BASE64 * 100)
    s.step("", [("read", {"filePath": "b.png"}, "Image read successfully")])
    s.messages[-1]["parts"][-2]["state"]["attachments"] = [{"type": "file", "mime": "image/png", "url": "data:image/png;base64," + BASE64 * 100}]
    small = ask(s)
    grown = ask(s.work(5, 40))
    got, folded = opencode(counted(plugin), [small, grown], env)
    assert_untouched(got, small)
    assert got["starts"] == 0
    assert BASE64[:24] not in digest_in(folded, grown)


@needs_node
@posix
def test_a_newest_message_that_no_fold_makes_fit(plugin, env):
    """It stays, and it does not start a process for each request that follows."""
    s = session(20)
    s.user("TASK0099: read the log")
    s.step("", [("read", {"filePath": "big.log"}, "a line of a log\n" * 3000)])
    steps = [ask(s)]
    for i in range(5):
        s.step(f"Line {i}.", [("bash", {"command": f"sed -n {i}p"}, "a line")])
        steps.append(ask(s))
    results = opencode(counted(plugin), steps, env)
    assert all(got.get("error") is None for got in results)
    assert results[0]["messages"][-1] == steps[0]["request"][-1]
    assert results[-1]["starts"] <= 2
    for got, step in zip(results, steps):
        assert got["messages"][-1] == step["request"][-1]
        assert newest_request(step["request"]) in text_of(got["messages"])


# ------------------------------------------------------ the tool


@needs_node
def test_what_opencode_tells_the_model_of_the_tool(plugin, home):
    """Nothing is installed beside the plugin, so this also shows that it imports no package."""
    ask_ = {"module": str(plugin / "opencode" / "flashfold.js"), "steps": []}
    r = run([shutil.which("node"), HARNESS], json.dumps(ask_).encode(), env=env_of(home), timeout=60)
    assert r.returncode == 0, r.err[-1500:]
    out = json.loads(r.out)
    assert out["plugins"] == 1 and set(out["tools"]) == {TOOL}
    tool = out["tools"][TOOL]
    assert tool["description"].strip() and tool["zod"] is False
    schema = tool["jsonSchema"]
    assert {k: v["type"] for k, v in schema["properties"].items()} == {"ref": "string", "query": "string", "maxChars": "number"}
    assert all(v["description"].strip() for v in schema["properties"].values())
    assert not schema.get("required"), "OpenCode requires every plain argument unless the tool.definition hook says otherwise"


@needs_node
@posix
def test_the_tool_reads_the_session(plugin, env):
    s = session(40)
    s.user("TASK0099: the newest words")
    ref, number = next((r, n) for r, n in numbered_refs(fold(s.messages, 3000)["digest"]).items() if r[0] == "m")
    asked = [{"query": "bad value 0003"}, {"query": "newest words"}, {"query": "handler", "maxChars": 400}, {"ref": ref, "query": "", "maxChars": 0}, {"ref": ref, "query": None, "maxChars": None}]
    _, found, newest, short, *by_ref = opencode(plugin, [ask(s), *(ask_recall(s, **a) for a in asked)], env)
    assert "bad value 0003" in told(found) and "TASK0099" in told(newest) and len(told(short)) <= 650
    for got in by_ref:
        assert numbers(told(got)) == {number}


@needs_node
@posix
def test_the_tool_needs_a_ref_or_a_query(plugin, env):
    s = session(2)
    for got in opencode(plugin, [ask(s), ask_recall(s), ask_recall(s, ref="", query="")], env)[1:]:
        said = got.get("error") or told(got)
        assert "ref" in said and "query" in said


@needs_node
@posix
def test_the_plugin_does_not_mind_the_users_folder(plugin, env, tmp_path):
    """OpenCode runs in the user's project, which may hold a json.py or another flashfold."""
    around = tmp_path / "project"
    (around / "flashfold").mkdir(parents=True)
    for name in ("json.py", "types.py", "flashfold/__init__.py", "flashfold/__main__.py"):
        (around / name).write_text("raise SystemExit('the wrong module ran')")
    s = session(40)
    step = ask(s)
    got, read = opencode(plugin, [step, ask_recall(s, query="DONE0001")], {**env, "PYTHONPATH": str(around)}, cwd=around)
    assert "TASK0000" in digest_in(got, step) and "DONE0001" in told(read)


# ------------------------------------------------------ when it goes wrong


def assert_told_once(results, times=1):
    toasts = [t for got in results for t in got["toasts"]]
    assert len(toasts) == times, toasts
    for t in toasts:
        assert t["message"].strip() and t["variant"] in ("info", "success", "warning", "error")


GIVEN = session(40)
OK = {"digest": f"<flashfold>D {TOOL} {newest_request(GIVEN.messages)}</flashfold>", "keep": 152, "tokens_before": 12000, "tokens_after": 2400}


def says(**change):
    return prints(json.dumps({k: v for k, v in {**OK, **change}.items() if v is not ...}))


FAILURES = {
    "no python": "echo 'flashfold: needs Python 3.10 or newer (or uv), and found neither' >&2\nexit 127\n",  # and does not read its input
    "exit code": "cat >/dev/null\necho 'flashfold: no' >&2\nexit 1\n",
    "exit code with an answer": prints(json.dumps(OK), 3),
    "killed": "kill -9 $$\n",
    "nothing printed": "cat >/dev/null\nexit 0\n",
    "not json": prints("Traceback (most recent call last)"),
    "cut short": prints(json.dumps(OK)[:-9]),
    "null": prints("null"),
    "a list": prints("[]"),
    "empty": prints("{}"),
    "no digest": says(digest=...),
    "blank digest": says(digest=" "),
    "digest of the wrong type": says(digest=5),
    "no keep": says(keep=...),
    "keep of the wrong type": says(keep="152"),
    "half a message": says(keep=151.5),
    "keep before the first": says(keep=-8),
    "keep after the last": says(keep=9999),
    "nothing folded": says(keep=0),
}


@needs_node
@posix
@pytest.mark.parametrize("why", FAILURES)
def test_whatever_goes_wrong_the_request_goes_on_as_it_was(plugin, env, why):
    """The user is told once, and the next requests do not each try again."""
    s = copy.deepcopy(GIVEN)
    steps = [ask(s), *(ask(s.chat()) for _ in range(5))]
    assert len(json.dumps(steps[0]["request"])) > 100000  # more than a pipe holds: a program that ends early breaks it
    results = opencode(counted(plugin, FAILURES[why]), steps, env)
    for got, step in zip(results, steps):
        assert_untouched(got, step)
        assert got["starts"] == 1
    assert_told_once(results)


@needs_node
@posix
def test_a_good_answer_from_the_same_stand_in_is_taken(plugin, env):
    """So that the failures above fail for the reason they name."""
    step = ask(GIVEN)
    (got,) = opencode(counted(plugin, says()), [step], env)
    assert OK["digest"] in digest_in(got, step) and got["messages"][1:] == step["request"][152:]


@needs_node
@posix
def test_it_tries_again_once_the_conversation_has_grown(plugin, env):
    s = session(40)
    steps = [ask(s), ask(s.chat()), ask(s.work(40, 40)), ask(s.chat())]
    fails = opencode(counted(plugin, FAILURES["exit code"]), steps, env)
    assert [got["starts"] for got in fails] == [1, 1, 2, 2]
    assert_told_once(fails)  # not again for the second failure
    (plugin / "claude-code" / "flashfold.sh.starts").unlink()
    shutil.copy(plugin / "claude-code" / "real.sh", plugin / "claude-code" / "flashfold.sh")
    first, _, third, fourth = opencode(counted(plugin, FAILURES["exit code"], ":"), steps, env)
    assert_untouched(first, steps[0])
    assert digest_in(third, steps[2]) == digest_in(fourth, steps[3], None) and fourth["starts"] == 2


@needs_node
@posix
def test_each_session_is_told_of_its_own_failure(plugin, env):
    a, b = Session("ses_aaaaaaaaaaaa").work(0, 40), Session("ses_bbbbbbbbbbbb").work(0, 40)
    steps = [ask(a), ask(b), ask(a.chat()), ask(b.chat())]
    results = opencode(counted(plugin, FAILURES["exit code"]), steps, env)
    assert [len(got["toasts"]) for got in results] == [1, 1, 0, 0] and results[-1]["starts"] == 2


@needs_node
@posix
def test_when_a_later_fold_fails(plugin, env):
    """Then the request goes on whole, or with the fold it had, which is as true as before. Nothing in between."""
    s = session(40)
    steps = [ask(s), ask(s.work(40, 40)), ask(s.chat())]
    first, *later = opencode(counted(plugin, "", FAILURES["exit code"]), steps, env)
    digest = digest_in(first, steps[0])
    for got, step in zip(later, steps[1:]):
        assert got.get("error") is None and got["starts"] == 2
        assert got["messages"] == step["request"] or got["messages"][0]["parts"][0]["text"] == digest and got["messages"][1:] == step["request"][len(step["request"]) - len(got["messages"]) + 1:]
    assert_told_once(later)


@needs_node
@posix
@pytest.mark.parametrize("toast", ["throws", "rejects", "hangs"])
def test_a_screen_that_fails_changes_nothing(plugin, env, toast):
    s = session(40)
    steps = [ask(s, toast=toast), ask(s.chat(), toast=toast)]
    for got, step in zip(opencode(counted(plugin, FAILURES["exit code"]), steps, env), steps):
        assert_untouched(got, step)
        assert got["ms"] < 5000


@needs_node
@posix
@pytest.mark.parametrize("without", ["a shell", "python"])
def test_a_machine_that_lacks_something(plugin, home, tmp_path, without):
    bare = tools(tmp_path / "bare")
    if without == "a shell":
        (bare / "sh").unlink(), (bare / "bash").unlink(missing_ok=True)
    env = env_of(home, PATH=bare)
    if without == "python" and run([shutil.which("sh"), plugin / "claude-code" / "flashfold.sh", "--version"], env=env).returncode == 0:
        pytest.skip("the launcher found a Python outside PATH on this machine")
    s = session(40)
    steps = [ask(s), ask(s.chat()), ask_recall(s, query="x")]
    *results, read = opencode(plugin, steps, env)
    if results[0]["messages"] != steps[0]["request"] and without == "a shell":
        pytest.skip("a shell was found outside PATH")
    for got, step in zip(results, steps):
        assert_untouched(got, step)
    assert_told_once(results)
    assert read.get("error") or read["text"].strip()


@needs_node
@posix
@pytest.mark.parametrize("which", HANGS)
def test_a_program_that_hangs_is_given_up_after_a_minute(plugin, env, which):
    s = session(40)
    steps = [ask(s), ask_recall(s, query="DONE0001")]
    got, read = opencode(counted(plugin, HANGS[which]), steps, env, hurry=100)
    assert_untouched(got, steps[0])
    assert_told_once([got])
    assert "DONE0001" not in (read.get("error") or read["text"])
    assert max(got["ms"], read["ms"]) < 10000
    assert gone(int((plugin / "claude-code" / "flashfold.sh.pid").read_text())), "the program was left running"


@needs_node
@posix
def test_a_failed_recall_is_something_the_model_can_read(plugin, env):
    s = session(40)
    (got,) = opencode(counted(plugin, FAILURES["no python"]), [{**ask_recall(s, query="x"), "stored": s.messages}, ask(s)][:1], env)
    assert (got.get("error") or got["text"]).strip()


@needs_node
@posix
def test_messages_of_a_shape_it_does_not_know(plugin, env):
    """A throw in this hook ends the user's request in OpenCode, so it must not come to one."""
    s = session(40)
    odd = ask(s)["request"]
    odd[5:5] = [{"info": {"id": "msg_odd", "role": "user", "sessionID": s.sid}, "parts": None}, {"info": {"id": "msg_odd2", "role": "assistant", "sessionID": s.sid}, "parts": [None, {}, {"type": "tool"}, {"type": "text"}]}, {}]
    for messages in ([], [{}], odd, [{"info": None, "parts": None}] * 3):
        step = {"request": messages}
        (got,) = opencode(plugin, [step], env)
        assert got.get("error") is None, got["error"]
        if got["messages"] != messages:
            assert messages is odd and got["messages"][1:] == messages[len(messages) - len(got["messages"]) + 1:]


# ============================================================= 5. the package


def test_the_repository_is_an_opencode_plugin_too():
    p = loaded(PACKAGE)
    assert p.get("main") == "./opencode/flashfold.js" and (ROOT / "opencode" / "flashfold.js").is_file()
    assert p["name"] == "flashfold" and p["type"] == "module"  # OpenCode takes the plugin's id from the name
    if "files" in p:  # npm installs nothing else
        assert {"opencode", "claude-code", "src", "pi"} <= {f.strip("./").split("/")[0] for f in p["files"]}
    # npm runs these when it installs from git, on a machine that may have no build tools.
    assert not {"prepare", "prepack", "build", "preinstall", "install", "postinstall"} & set(p.get("scripts") or {})


@needs_node
@posix
def test_the_package_works_where_npm_puts_it(tmp_path, env):
    """OpenCode takes exports["./server"] or else main, and loads that file. Another program would import it by name."""
    at = shipped(tmp_path / "node_modules" / "flashfold")
    r = run([shutil.which("node"), "--input-type=module", "-e", "console.log(import.meta.resolve('flashfold'))"], env=env, cwd=tmp_path)
    assert r.returncode == 0, r.err[-800:]
    assert r.out.strip().endswith("/node_modules/flashfold/opencode/flashfold.js")
    p = loaded(at / "package.json")
    exports = p.get("exports")
    entry = exports.get("./server") if isinstance(exports, dict) else None
    entry = entry if isinstance(entry, str) else (entry or {}).get("import") or (entry or {}).get("default") or p["main"]
    step = ask(session(40))
    (got,) = opencode(at, [step], env, module=entry)
    digest_in(got, step)

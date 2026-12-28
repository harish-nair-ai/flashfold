import json
import os
import re
import sys

import pytest
from conftest import ROOT
from test_claude_plugin import SRC, Session, env_of, posix, refused, run

from flashfold.cli import main
from flashfold.report import build_report, file_compactions, render


def _rec(kind, content, uuid, ts, **extra):
    r = {"parentUuid": None, "isSidechain": False, "type": kind, "uuid": uuid, "timestamp": ts, "message": {"role": kind, "content": content}}
    r.update(extra)
    return r


def _transcript(path):
    rows = [_rec("user", "Fix the bug in parse_config", "u0", "2026-12-01T10:00:00Z")]
    for i in range(1, 30):
        rows.append(_rec("assistant", [{"type": "tool_use", "id": f"t{i}", "name": "Read", "input": {"file_path": f"src/app/module_{i}.py"}}], f"a{i}", "2026-12-01T10:00:01Z"))
        rows.append(_rec("user", [{"type": "tool_result", "tool_use_id": f"t{i}", "content": f"def handler_{i}():\n    return load_settings_{i}()\n"}], f"r{i}", "2026-12-01T10:00:02Z"))
    rows.append({"parentUuid": None, "isSidechain": False, "type": "system", "subtype": "compact_boundary", "uuid": "b1",
                 "timestamp": "2026-12-01T10:01:10Z", "compactMetadata": {"trigger": "auto", "preTokens": 150000, "durationMs": 68000}})
    rows.append(_rec("user", "Summary: we are fixing parse_config.", "s1", "2026-12-01T10:01:11Z", isCompactSummary=True))
    # After the compaction the agent uses names it saw before, without reading them again.
    rows.append(_rec("assistant", [{"type": "text", "text": "Next I'll change handler_3 in src/app/module_3.py and load_settings_7."}], "a99", "2026-12-01T10:01:20Z"))
    # A side conversation (a subagent) is left out.
    rows.append(_rec("assistant", [{"type": "text", "text": "handler_9"}], "x1", "2026-12-01T10:01:21Z", isSidechain=True))
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_one_compaction(tmp_path):
    p = tmp_path / "proj" / "s.jsonl"
    p.parent.mkdir()
    _transcript(p)
    [c] = file_compactions(p)
    assert c.trigger == "auto" and c.seconds == 68 and c.tokens_before == 150000
    shown = {k.split(":", 1)[1] for k in c.needed}
    assert {"handler_3", "load_settings_7", "app/module_3.py"} <= shown and "handler_9" not in shown
    assert not any(k.endswith("handler_3") for k in c.kept_by_summary)
    assert len(c.kept_by_flashfold) > len(c.kept_by_summary)


def test_report_text_and_json(tmp_path, capsys):
    p = tmp_path / "proj" / "s.jsonl"
    p.parent.mkdir()
    _transcript(p)
    (tmp_path / "proj" / "quiet.jsonl").write_text(json.dumps(_rec("user", "hi", "u", "2026-12-01T10:00:00Z")) + "\n")
    rep = build_report(tmp_path)
    text = render(rep)
    assert "1 compaction(s) in 1 of 2 transcript file(s)" in text and "kept by flashfold" in text and "handler_3" in text
    main(["report", str(tmp_path), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["compactions"] == 1 and data["secondsWaiting"] == 68 and data["keptByFlashfold"] > data["keptBySummary"]


def test_no_compactions(tmp_path):
    assert "No compactions found" in render(build_report(tmp_path))


# ============================================================= the command, on files shaped like Claude Code's own

SUMMARY = "This session is being continued from a previous conversation. We were fixing the shop."
#: What the report says of Claude Code's own compactions.
CLAUDES = ("sessionsCompacted", "compactions", "secondsWaiting", "namesNeeded", "keptBySummary", "keptByFlashfold", "droppedMostOften")
#: A home folder that is not there, so that nothing reads the real one.
NOWHERE = ROOT / "no-such-home"
INSTALL = "/plugin install flashfold --marketplace harish-nair-ai/flashfold"


def sid(n):
    return f"{n:08d}-0000-4000-8000-00000000feed"


def compacted(s, *, own=True, seconds=68, tokens=150000, text=SUMMARY, keep=None):
    s.compacted(text, len(s.messages) if keep is None else keep, own=own)
    boundary = [r for r in s.rows if r.get("subtype") == "compact_boundary"][-1]
    boundary["compactMetadata"] = {"trigger": "auto", "preTokens": tokens, "durationMs": int(seconds * 1000)}


def summarized(folder, n=1, after="Next: handler_0003 in src/mod_0003.py.", **kw):
    """A session Claude Code summarised itself, after which the agent goes on with names it had seen."""
    s = Session(folder, sid(n))
    s.work(0, 8, lines=3)
    compacted(s, **kw)
    s.reply(after)
    return s


def report(*args, env=None, **kw):
    return run([sys.executable, "-m", "flashfold", "report", *args], env=env or env_of(NOWHERE, PYTHONPATH=SRC), **kw)


def said(*args, **kw):
    r = report(*args, **kw)
    assert r.returncode == 0 and r.err == "", r.err[-800:]
    return r.out


def figures(path, **kw):
    return json.loads(said(path, "--json", **kw))


def claudes(data):
    return {k: data[k] for k in CLAUDES}


@pytest.fixture
def projects(tmp_path):
    return tmp_path / "projects"


@pytest.fixture
def folder(projects):
    return projects / "-home-me-shop"


# ------------------------------------------------------------- where it looks


def test_the_command_reads_a_folder_or_one_file(projects, folder):
    one = summarized(folder, 1).write()
    summarized(projects / "-home-me-other", 2).write()
    whole, single = figures(projects), figures(one.path)
    assert (whole["files"], whole["compactions"], whole["secondsWaiting"]) == (2, 2, 136)
    assert (single["files"], single["compactions"], single["secondsWaiting"], single["byPlugins"]) == (1, 1, 68, 0)
    text = said(projects)
    assert "2 compaction" in text and "mod_0003.py" in text


def test_by_default_it_reads_claude_codes_projects_folder(tmp_path):
    """The same places, in the same order, as the MCP server."""
    home, config, named = tmp_path / "home", tmp_path / "claude work", tmp_path / "named"
    for n, projects in enumerate((home / ".claude" / "projects", config / "projects", named, home / "under-home"), 1):
        for i in range(n):  # as many sessions as tell the four apart
            summarized(projects / "-p", 10 * n + i).write()

    def seen(**places):
        return json.loads(said("--json", env=env_of(home, PYTHONPATH=SRC, **places)))["compactions"]

    assert seen() == 1
    assert seen(CLAUDE_CONFIG_DIR=config) == 2
    assert seen(CLAUDE_CONFIG_DIR="") == 1
    assert seen(FLASHFOLD_CLAUDE_PROJECTS=named) == seen(FLASHFOLD_CLAUDE_PROJECTS=named, CLAUDE_CONFIG_DIR=config) == 3
    assert seen(FLASHFOLD_CLAUDE_PROJECTS="~/under-home") == 4


@pytest.mark.parametrize("args", [(), ("--json",), ("--share",)])
def test_a_path_that_is_not_there_is_an_error(tmp_path, args):
    refused(report(tmp_path / "nowhere", *args))
    refused(report(*args, env=env_of(tmp_path / "home", PYTHONPATH=SRC)))  # nor is the default one


def test_with_no_compactions_it_says_so(folder, projects):
    s = Session(folder)
    s.work(0, 2)
    s.write()
    assert re.search(r"\bno compactions\b", said(projects), re.I)
    data = figures(projects)
    assert (data["files"], data["compactions"], data["byPlugins"], data["secondsWaiting"]) == (1, 0, 0, 0)


# ------------------------------------------------------------- whose compactions


DIGEST = "<flashfold>handler_0001 handler_0002 handler_0005 src/mod_0005.py</flashfold>"


def mixed(folder, plugin):
    """The same session with and without a plugin's compactions around Claude Code's own."""
    s = Session(folder, sid(1))
    s.work(0, 5, lines=3)
    if plugin:
        compacted(s, own=False, seconds=1, tokens=70000, text=DIGEST)
    s.work(5, 5, lines=3)
    compacted(s)
    s.reply("Next: handler_0003 in src/mod_0003.py.")
    if plugin:
        compacted(s, own=False, seconds=2, tokens=80000, text=DIGEST)
        s.reply("Then handler_0004 in src/mod_0004.py.")  # what this one lost is not the summary's doing
    return s.write()


def test_a_plugins_compactions_are_left_out_of_claudes_figures(tmp_path):
    mixed(tmp_path / "with", True)
    mixed(tmp_path / "without", False)
    both, alone = figures(tmp_path / "with"), figures(tmp_path / "without")
    assert alone["compactions"] == 1 and alone["namesNeeded"] > 0
    assert claudes(both) == claudes(alone)
    assert len(both["details"]) == 1
    assert (both["byPlugins"], alone["byPlugins"]) == (2, 0)
    text = said(tmp_path / "with")
    assert "1 compaction" in text and "150,000 tokens" in text
    assert any("plugin" in line and re.search(r"\b2\b", line) for line in text.splitlines()), text
    assert "handler_0004" not in text


def test_only_a_plugins_compactions(folder, projects):
    s = Session(folder)
    s.work(0, 5, lines=3)
    compacted(s, own=False, text=DIGEST)
    s.reply("Next: handler_0003 in src/mod_0003.py.")
    s.write()
    data = figures(projects)
    assert (data["compactions"], data["sessionsCompacted"], data["byPlugins"], data["secondsWaiting"], data["namesNeeded"]) == (0, 0, 1, 0, 0)
    text = said(projects)
    assert any("plugin" in line and re.search(r"\b1\b", line) for line in text.splitlines()), text


def test_a_summary_that_a_plugin_had_a_hand_in_is_still_claudes(folder, projects):
    """Only a row from a hook in place of the summary means that no summary was written."""
    s = summarized(folder)
    next(r for r in s.rows if r.get("isCompactSummary"))["rowSource"] = "hook"
    s.write()
    data = figures(projects)
    assert (data["compactions"], data["byPlugins"], data["secondsWaiting"]) == (1, 0, 68)


def test_the_messages_claude_code_kept_are_not_new_work(folder, projects):
    """It writes them again after the summary. The agent has not asked for those names since."""
    s = Session(folder)
    s.work(0, 8, lines=3)
    compacted(s, keep=len(s.messages) - 6)
    s.write()
    assert sum("copyOf" in r for r in s.rows) == 6
    data = figures(projects)
    assert (data["compactions"], data["namesNeeded"]) == (1, 0)


# ------------------------------------------------------------- the names that were dropped


def test_dropped_names_put_files_first(folder, projects):
    """Code names are used more, and there are more of them than the list holds."""
    words = " ".join(f"handler_{i:04d}" for i in range(8)) + " handler_0000_1 handler_0001_1 handler_0002_1"
    for n in range(3):
        s = summarized(folder, n, after=f"Now {words}")
        if n == 0:
            s.reply("Then src/mod_0003.py")
        s.write()
    dropped = [name for name, _ in figures(projects)["droppedMostOften"]]
    assert dropped[0] == "src/mod_0003.py" and "handler_0000" in dropped
    line = next(x for x in said(projects).splitlines() if "handler_0000" in x)
    assert line.index("src/mod_0003.py") < line.index("handler_0000")


def test_a_bare_file_name_comes_before_code_words_too(folder, projects):
    s = Session(folder)
    s.user("TASK0001: read CHECKLIST.md and parse_config first")
    s.reply("Reading.")
    compacted(s)
    s.reply("I need parse_config.")
    s.reply("And CHECKLIST.md.")
    s.write()
    assert [name for name, _ in figures(projects)["droppedMostOften"]] == ["CHECKLIST.md", "parse_config"]


def test_dropped_names_hold_no_system_devices(folder, projects):
    devices = "make >/dev/null 2>/dev/stderr </dev/tty | tee /dev/stdout /dev/fd/3 && head -c9 /dev/urandom"
    ours = "/home/me/shop/src/dev/loader.py"  # a folder of one's own may be called dev
    s = Session(folder)
    s.user("TASK0001: start")
    s.reply("", [("toolu_1", "Bash", {"command": devices}), ("toolu_2", "Read", {"file_path": ours})])
    s.result("toolu_1", "ok")
    s.result("toolu_2", "ok")
    compacted(s)
    s.reply("", [("toolu_3", "Bash", {"command": devices}), ("toolu_4", "Bash", {"command": f"wc {ours}"})])
    s.write()
    assert [name for name, _ in figures(projects)["droppedMostOften"]] == ["dev/loader.py"]
    text = said(projects)
    assert "dev/loader.py" in text
    for name in ("null", "stderr", "stdout", "dev/tty", "fd/3", "urandom"):
        assert name not in text


# ------------------------------------------------------------- --share


def test_share_is_short_and_gives_nothing_of_the_machine_away(tmp_path):
    projects = tmp_path / "home" / "quillan" / "projects"
    for n in range(3):
        s = summarized(projects / "-Users-quillan-acmevault", 7100 + n, after="Next: handler_0003 in src/mod_0003.py and CHECKLIST.md",
                       tokens=987654321)
        s.rows = json.loads(json.dumps(s.rows).replace("/home/me/shop", "/Users/quillan/acmevault").replace("step 3", "CHECKLIST.md"))
        s.write()
    assert figures(projects)["namesNeeded"] > 0
    out = said(projects, "--share")
    block = out.strip("\n")
    assert len(block.splitlines()) <= 8 and len(block) <= 600
    assert INSTALL in [line.strip() for line in block.splitlines()]
    rest = block.replace(INSTALL, "")
    assert re.search(r"\b3\b", rest) and re.search(r"\b(204|3\.4)\b", rest) and "%" in rest  # how many, how long, what was kept
    for secret in ("quillan", "acmevault", "handler", "mod_", ".py", ".md", "CHECKLIST", "0000-4000", "7100", ".jsonl", ".claude", "projects", str(tmp_path), "/", "\\", "\x1b"):
        assert secret not in rest, secret


def test_share_counts_only_claudes_own(tmp_path):
    mixed(tmp_path / "with", True)
    mixed(tmp_path / "without", False)
    block = said(tmp_path / "with", "--share")
    assert len(block.strip().splitlines()) <= 8 and len(block.strip()) <= 600
    for line in said(tmp_path / "without", "--share").splitlines():
        if re.search(r"\d", line):
            assert line in block  # the same figures; a line on plugins may come on top


@pytest.mark.parametrize("plugin", [False, True])
def test_share_with_nothing_to_share_says_so(tmp_path, plugin):
    s = Session(tmp_path / "-Users-quillan-acmevault")
    s.work(0, 3, lines=3)
    if plugin:
        compacted(s, own=False, text=DIGEST)
    s.write()
    out = said(tmp_path, "--share")
    assert re.search(r"\bno\b.*\bcompactions?\b", out, re.I)
    assert len(out.strip().splitlines()) <= 8 and len(out.strip()) <= 600
    assert "quillan" not in out and str(tmp_path) not in out


# ------------------------------------------------------------- files as they are found


def test_damaged_lines_are_passed_over(tmp_path):
    clean = summarized(tmp_path / "clean")
    clean.write()
    bad = summarized(tmp_path / "bad")
    bad.write()
    junk = [b"garbage", b"", b"{", b"\xff\xfe\x00{", b'{"type":"assistant","message":{"role":"assi', b'{"a":' * 100000, b"[1]", b"null", b'"compact_boundary"',
            b'{"type":"user","message":null}', b'{"type":"user","message":{"content":5},"timestamp":5}', b'{"type":"attachment"}', b"{}",
            b'{"type":"assistant","message":{"content":[null,5,{"type":"tool_use"},{"type":"text","text":null}]},"timestamp":"yesterday"}']
    rows = bad.path.read_bytes().splitlines()
    for i, line in enumerate(junk):
        rows.insert(1 + i * len(rows) // len(junk), line)
    bad.path.write_bytes(b"\n".join(rows))
    assert claudes(figures(tmp_path / "bad")) == claudes(figures(tmp_path / "clean"))
    said(tmp_path / "bad")


@posix
def test_what_it_may_not_read_is_passed_over(projects, folder):
    summarized(folder, 1).write()
    locked = summarized(folder, 2).write().path
    closed = projects / "closed"
    summarized(closed, 3).write()
    locked.chmod(0)
    closed.chmod(0o400)  # its files can be listed and not looked at
    try:
        if os.access(locked, os.R_OK):
            pytest.skip("runs as root")
        data = figures(projects)
        assert (data["compactions"], data["secondsWaiting"]) == (1, 68)
    finally:
        closed.chmod(0o700)


def test_it_only_reads_and_opens_no_connection(projects, folder):
    s = summarized(folder).write()

    def state():
        return {str(p): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None) for p in [projects, *projects.rglob("*")]}

    before = state()
    code = ("import socket, sys, runpy\ndef no(*a, **k): raise SystemExit('network')\nsocket.socket = socket.create_connection = socket.getaddrinfo = no\n"
            "sys.argv = ['flashfold', *sys.argv[1:]]\nrunpy.run_module('flashfold', run_name='__main__')")
    for args in ((), ("--json",), ("--share",)):
        r = run([sys.executable, "-c", code, "report", projects, *args], env=env_of(NOWHERE, PYTHONPATH=SRC))
        assert r.returncode == 0, r.err
    assert state() == before and s.path.is_file()


def test_text_in_any_language_under_a_plain_locale(folder, projects):
    s = Session(folder)
    s.user("TASK0001: naïve café 数据库 🦘 in src/shop.py, and half an emoji \ud83d here")
    s.reply("Готово ✅")
    compacted(s, text="数据库 \ud83d")
    s.reply("Back to src/shop.py ✅")
    s.write()
    env = env_of(NOWHERE, PYTHONPATH=SRC, LC_ALL="C", PYTHONUTF8=0)
    for args in ((), ("--share",)):
        said(projects, *args, env=env)
    assert figures(projects, env=env)["droppedMostOften"] == [["src/shop.py", 1]]


# ------------------------------------------------------------- transcripts that leave things out


def _boundary(ts, **meta):
    return {"type": "system", "subtype": "compact_boundary", "uuid": "b" + ts, "timestamp": ts, **({"compactMetadata": meta} if meta else {})}


def _rows(path, *rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_a_compaction_without_details_is_timed_by_the_clock(tmp_path):
    p = _rows(tmp_path / "s.jsonl",
              _rec("user", "look at handler_one", "u1", "2026-12-01T10:00:00Z"),
              _rec("assistant", [{"type": "tool_use", "id": "t", "name": "Edit", "input": {"files": ["src/shop/till.py", ""]}}, {"type": "text", "text": ""}], "a1", "2026-12-01T10:00:10Z"),
              _boundary("2026-12-01T10:00:52Z"),
              _rec("user", SUMMARY, "s1", "2026-12-01T10:00:53Z", isCompactSummary=True),
              _rec("assistant", [{"type": "text", "text": "Now handler_one in src/shop/till.py"}], "a2", "2026-12-01T10:01:00Z"))
    data = figures(p)
    assert (data["compactions"], data["secondsWaiting"], data["namesNeeded"]) == (1, 42, 3)
    text = said(p)
    assert "42 s" in text and "Context summarized" not in text and "1 auto" in text


def test_a_compaction_with_no_time_and_nothing_needed(tmp_path):
    p = _rows(tmp_path / "s.jsonl", _boundary("no time"), {"type": "user", "isCompactSummary": True, "message": None}, _rec("assistant", [{"type": "text", "text": "Hello."}], "a", "no time"))
    data = figures(p)
    assert (data["compactions"], data["secondsWaiting"], data["namesNeeded"]) == (1, 0, 0)
    text, shared = said(p), said(p, "--share")
    assert "Waiting" not in text and "Names needed" not in text
    assert "1 time." in shared and "waited" not in shared and "%" not in shared


def test_names_known_only_from_an_attachment(tmp_path):
    """They count as needed, though there is no conversation yet to fold."""
    p = _rows(tmp_path / "s.jsonl",
              {"type": "attachment", "uuid": "x", "timestamp": "2026-12-01T10:00:00Z", "attachment": {"type": "file", "content": "see src/shop/till.py"}},
              _boundary("2026-12-01T10:00:10Z", durationMs=8000000),
              _rec("user", SUMMARY + " src/shop/till.py", "s1", "2026-12-01T10:00:53Z", isCompactSummary=True),
              _rec("assistant", [{"type": "text", "text": "Now src/shop/till.py"}], "a2", "2026-12-01T10:01:00Z"))
    data = figures(p)
    assert data["namesNeeded"] == data["keptBySummary"] * data["namesNeeded"] > 0
    text = said(p)
    assert "2.2 h" in text and "Dropped" not in text and "ms median" not in text

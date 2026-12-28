import json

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

import json

from conftest import agent_history
from flashfold.cli import main


def test_compact_recall_and_store(tmp_path, capsys):
    h = tmp_path / "h.json"
    h.write_text(json.dumps(agent_history(40)))
    main(["compact", str(h), "--budget", "1500", "--out", str(tmp_path / "o.json"), "--archive", str(tmp_path / "a.gz")])
    out = json.loads((tmp_path / "o.json").read_text())
    assert "<flashfold" in json.dumps(out)
    main(["compact", str(h), "--budget", "1500", "--digest"])
    assert capsys.readouterr().out.startswith("<flashfold")
    main(["recall", str(tmp_path / "a.gz"), "--query", "parseConfig"])
    assert "parseConfig" in capsys.readouterr().out
    db = str(tmp_path / "s.db")
    main(["store", "save", db, "run1", str(h)])
    main(["store", "search", db, "parseConfig"])
    assert "run1" in capsys.readouterr().out
    main(["store", "list", db])
    assert "run1" in capsys.readouterr().out


def test_reads_json_lines(tmp_path, capsys):
    p = tmp_path / "h.jsonl"
    p.write_text("\n".join(json.dumps(m) for m in agent_history(30)))
    main(["compact", str(p), "--budget", "1200", "--digest"])
    assert capsys.readouterr().out.startswith("<flashfold")

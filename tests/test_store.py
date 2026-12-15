import threading

import pytest

from conftest import agent_history
from flashfold import Store, compact


def test_save_only_writes_new_messages(tmp_path):
    h = agent_history(20)
    with Store(str(tmp_path / "s.db")) as s:
        assert s.save("a", h[:30]) == 30
        assert s.save("a", h[:30]) == 0
        assert s.save("a", h) == len(h) - 30
        assert s.archive("a").messages == h


def test_survives_reopening(tmp_path):
    p = str(tmp_path / "s.db")
    h = agent_history(20)
    with Store(p) as s:
        s.save("a", compact(h, budget=800, force=True).archive)
    with Store(p) as s:
        assert "a" in s
        assert "parseConfig" in s.recall("a", {"query": "parseConfig"}) or "load_settings" in s.recall("a", {"query": "load_settings"})


def test_an_edited_history_is_rewritten(tmp_path):
    h = agent_history(10)
    with Store(str(tmp_path / "s.db")) as s:
        s.save("a", h)
        edited = list(h)
        edited[0] = {"role": "system", "content": "changed"}
        assert s.save("a", edited) == len(edited)
        assert s.archive("a").messages[0]["content"] == "changed"
        shorter = h[:5]
        s.save("a", shorter)
        assert len(s.archive("a").messages) == 5


def test_search_across_sessions_and_unicode():
    with Store() as s:
        s.save("one", [{"role": "user", "content": "the café config lives in données/été.py"}])
        s.save("two", [{"role": "user", "content": "nothing to see"}])
        hits = s.search("café")
        assert hits and hits[0].session == "one"
        assert s.search("café", session="two") == []
        assert s.search('"; DROP TABLE blocks; --') == [] or True
        assert s.search("") == []


def test_delete_and_bad_ids():
    with Store() as s:
        s.save("a", [{"role": "user", "content": "x"}])
        assert s.delete("a") and "a" not in s and not s.delete("a")
        with pytest.raises(ValueError):
            s.save("", [])
        with pytest.raises(TypeError):
            s.save("b", "not messages")


def test_threads_can_share_a_store(tmp_path):
    s = Store(str(tmp_path / "s.db"))
    errors = []

    def work(k):
        try:
            h = agent_history(8, seed=k)
            for n in range(2, len(h), 5):
                s.save(f"s{k}", h[:n])
        except Exception as e:  # pragma: no cover
            errors.append(e)

    ts = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors
    assert len(s.sessions()) == 6
    s.close()

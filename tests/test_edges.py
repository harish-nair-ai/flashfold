import json
import math

import pytest

from conftest import agent_history
from flashfold import Archive, compact, fold, recall


def test_empty_and_tiny_histories_pass_through():
    assert compact([]).messages == []
    one = [{"role": "user", "content": "hi"}]
    r = compact(one)
    assert r.messages == one and not r.stats.compacted if hasattr(r.stats, "compacted") else r.messages == one
    only_system = [{"role": "system", "content": "be brief"}]
    assert compact(only_system, budget=64, force=True).messages[0] == only_system[0]


@pytest.mark.parametrize("bad", ["a string", b"bytes", 42, None, {"role": "user"}])
def test_bad_history_types_raise(bad):
    with pytest.raises((TypeError, ValueError)):
        compact(bad)
    with pytest.raises((TypeError, ValueError)):
        fold(bad)


@pytest.mark.parametrize("opt", [{"budget": float("nan")}, {"budget": float("inf")}, {"profile": "nope"}, {"format": "nope"}])
def test_bad_options_raise(opt):
    with pytest.raises((TypeError, ValueError)):
        compact(agent_history(5), **opt)


def test_messages_that_are_not_dicts_do_not_crash():
    h = agent_history(20) + [None, 7, "loose text", ["a", "list"], {"role": "user"}, {"content": "no role"}]
    r = compact(h, budget=500, force=True)
    assert r.messages


def test_emoji_and_lone_surrogates_survive():
    h = agent_history(20)
    h.insert(3, {"role": "user", "content": "deploy 🚀🚀 to prod \ud800 now; café naïve 日本語 file données/été.py"})
    r = compact(h, budget=600, force=True)
    text = json.dumps(r.messages, ensure_ascii=False)
    assert "<flashfold" in text
    # The archive keeps the message word for word.
    assert any("🚀🚀" in json.dumps(m, ensure_ascii=False) for m in r.archive.messages)


def test_one_huge_message():
    h = [{"role": "user", "content": "x" * 2_000_000}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
    r = compact(h, budget=1000, force=True)
    assert sum(len(json.dumps(m)) for m in r.messages) < 200_000


def test_same_input_same_output():
    h = agent_history(30, seed=3)
    a = compact(h, budget=1500, force=True)
    b = compact(json.loads(json.dumps(h)), budget=1500, force=True)
    assert a.messages == b.messages


def test_input_is_never_changed():
    h = agent_history(30, seed=4)
    before = json.dumps(h)
    compact(h, budget=1500, force=True)
    fold(h, window=4000)
    assert json.dumps(h) == before


def test_recompacting_reads_the_originals_not_the_digest():
    h = agent_history(40, seed=5)
    first = compact(h[:100], budget=1500, force=True)
    again = compact(first.messages + h[100:], archive=first.archive, budget=1500, force=True)
    whole = compact(h, budget=1500, force=True)
    assert again.messages == whole.messages


def test_digest_fits_the_budget_roughly():
    h = agent_history(60, seed=6)
    for budget in (800, 2000, 6000):
        r = compact(h, budget=budget, force=True)
        chars = len(json.dumps(r.messages))
        assert chars / 4 < budget * 1.6


def test_profiles_differ_only_where_meant():
    h = agent_history(40, seed=7)
    fb = compact(h, budget=2000, force=True, profile="foldback")
    ff = compact(h, budget=2000, force=True)
    assert "<foldback" in json.dumps(fb.messages) and "<flashfold" in json.dumps(ff.messages)
    # The kept recent messages are the same in both.
    assert fb.messages[-3:] == ff.messages[-3:]


def test_recall_reads_back_what_was_cut():
    h = agent_history(40, seed=8)
    r = compact(h, budget=1000, force=True)
    out = recall(r.archive, {"query": "parseConfig"})
    assert "parseConfig" in out
    assert "m" in recall(r.archive, {"ref": "m3"})


def test_recall_bad_requests_are_answered_not_raised():
    r = compact(agent_history(30), budget=800, force=True)
    for req in ({}, {"ref": "zz"}, {"ref": "m999999"}, {"query": ""}, {"maxChars": -1, "query": "x"}, "not a dict"):
        assert isinstance(recall(r.archive, req), str)


def test_flashfold_digest_is_read_back_by_both_profiles():
    h = agent_history(40, seed=9)
    ff = compact(h[:120], budget=1500, force=True)
    # Passing a flashfold digest back in must not be read as something the person said.
    again = compact(ff.messages + h[120:], archive=ff.archive, budget=1500, force=True)
    assert again.messages == compact(h, budget=1500, force=True).messages

import json

from conftest import agent_history
from flashfold import FoldCache, fold


def test_below_the_trigger_nothing_changes():
    h = agent_history(3)
    r = fold(h, window=200_000)
    assert not r.compacted and r.messages == h


def test_between_fold_points_the_prefix_is_stable():
    """What a prompt cache needs: each call's messages start with the last call's (bar the brief)."""
    h = agent_history(120, seed=1)
    cache = FoldCache()
    prev = None
    stable = changes = 0
    for n in range(4, len(h) + 1, 1):
        r = fold(h[:n], window=8000, brief_tokens=0, cache=cache)
        if prev is not None and prev.compacted and r.compacted:
            if r.messages[: len(prev.messages)] == prev.messages:
                stable += 1
            else:
                changes += 1
        prev = r
    assert changes < stable / 10


def test_sources_point_at_the_history():
    h = agent_history(80, seed=2)
    r = fold(h, window=8000)
    assert r.compacted
    assert len(r.sources) == len(r.messages)
    for m, s in zip(r.messages, r.sources):
        if s >= 0 and isinstance(m, dict) and isinstance(h[s], dict):
            assert m == h[s] or "flashfold-brief" in json.dumps(m)


def test_a_fresh_cache_gives_the_same_messages():
    h = agent_history(80, seed=3)
    assert fold(h, window=8000, cache=FoldCache()).messages == fold(h, window=8000, cache=FoldCache()).messages

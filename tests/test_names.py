from flashfold.names import rank_names
from flashfold.normalize import normalize
from flashfold.turns import build_turns


def _turns(h):
    msgs = normalize(h, "anthropic")
    return build_turns(msgs, 0, len(msgs), lambda t: t)


def test_names_from_tool_results_count_and_shown_ones_are_left_out():
    h = [
        {"role": "user", "content": "find where the retries happen"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "Grep", "input": {"pattern": "retry"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "src/net/client.py:12: MAX_RETRIES = 3\nsrc/net/backoff.py:4 def computeDelay(n):"}]},
        {"role": "assistant", "content": "MAX_RETRIES is in client.py."},
    ]
    names = rank_names(_turns(h), "")
    assert "MAX_RETRIES" in names and "computeDelay" in names
    assert any("client.py" in n for n in names)
    assert "MAX_RETRIES" not in rank_names(_turns(h), "we already show MAX_RETRIES here")


def test_escaped_newlines_do_not_glue_onto_names():
    from flashfold.names import _found

    text = '{"content": "## Notes\\nLeanProject files go in FormalConjectures/Basic.lean\\tSee [guide](docs/guide.md](https://example.com/x)"}'
    shown = [show for _key, show, _kind in _found(text)]
    assert "LeanProject" in shown and "nLeanProject" not in shown
    assert not any("](" in s for s in shown)


def test_recall_ranks_whole_word_matches_first():
    from flashfold import fold, recall

    history = [{"role": "user", "content": "Find the rule."}]
    for i in range(100):
        history += [
            {"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "Read", "input": {"file_path": f"rule_{i}.py"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": f"def apply_rule_{i}(x):\n" + "    pass\n" * 100}]},
        ]
    r = fold(history, window=8000)
    top = [l for l in recall(r.archive, {"query": "apply_rule_7"}).splitlines() if l.startswith("[m")]
    assert top[0].startswith("[m16.0]")
    old = [l for l in recall(r.archive, {"query": "apply_rule_7"}, profile="foldback").splitlines() if l.startswith("[m")]
    assert not any(l.startswith("[m16.0]") for l in old[:1])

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

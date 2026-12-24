"""AI SDK tool results: plain JSON is data, screenshots are media."""
import json

from flashfold import compact, recall


def _history(output):
    h = [{"role": "user", "content": [{"type": "text", "text": f"Turn {i}: " + "look at the parser again. " * 40}]} for i in range(30)]
    h.append({"role": "assistant", "content": [{"type": "tool-call", "toolCallId": "t", "toolName": "ls", "input": {"path": "/repo"}}]})
    h.append({"role": "tool", "content": [{"type": "tool-result", "toolCallId": "t", "toolName": "ls", "output": output}]})
    return h


def test_a_file_listing_is_not_taken_for_media():
    listing = {"type": "json", "value": [{"type": "file", "name": f"mod_{i}.py"} for i in range(12)]}
    h = _history(listing)
    r = compact(h, budget=3000, force=True, format="ai-sdk")
    assert r.messages[-1] == h[-1]


def test_screenshots_over_the_budget_leave_a_working_ref():
    shots = [{"type": "text", "text": "page loaded"}] + [{"type": "media", "data": f"{i}QUJD" * 2000, "mediaType": "image/png"} for i in range(6)]
    h = _history({"type": "content", "value": shots})
    r = compact(h, budget=3000, force=True, format="ai-sdk")
    last = json.dumps(r.messages[-1])
    assert last.count('"media"') <= 2 and "page loaded" in last
    assert f"m{len(h) - 1}.0" in last
    assert recall(r.archive, {"ref": f"m{len(h) - 1}.0"}).startswith(f"[m{len(h) - 1}.0]")
    assert h == _history({"type": "content", "value": shots})

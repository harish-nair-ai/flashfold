"""Random, malformed and hostile inputs: compact, fold and recall must answer, never crash."""
import json
import random

from flashfold import compact, fold, recall

ATOMS = [None, True, 0, -1, 1.5, float("nan"), "", "x", "🚀", "\ud83d", "a" * 5000, "../../etc/passwd", "C:\\Win\\x.dll", "<flashfold v=\"1\">", "</foldback>", "<foldback-brief>x</foldback-brief>"]
ROLES = ["user", "assistant", "system", "tool", "developer", "", None, 3]
KINDS = ["text", "tool_use", "tool_result", "image", "thinking", "function_call", "function_call_output", "weird", None]


def rnd_value(r, depth=0):
    c = r.random()
    if depth > 3 or c < 0.5:
        return r.choice(ATOMS)
    if c < 0.75:
        return [rnd_value(r, depth + 1) for _ in range(r.randint(0, 3))]
    return {r.choice(["a", "text", "content", "input", "id"]): rnd_value(r, depth + 1) for _ in range(r.randint(0, 3))}


def rnd_block(r):
    b = {"type": r.choice(KINDS)}
    for k in r.sample(["text", "input", "content", "id", "tool_use_id", "name", "arguments", "output", "call_id", "is_error"], r.randint(0, 4)):
        b[k] = rnd_value(r)
    return b


def rnd_message(r):
    m = {"role": r.choice(ROLES)}
    if r.random() < 0.5:
        m["content"] = r.choice(ATOMS) if r.random() < 0.4 else [rnd_block(r) for _ in range(r.randint(0, 4))]
    if r.random() < 0.2:
        m["type"] = r.choice(KINDS)
    if r.random() < 0.1:
        return rnd_value(r)
    return m


def test_fuzz():
    r = random.Random(12345)
    for i in range(400):
        h = [rnd_message(r) for _ in range(r.randint(0, 40))]
        for profile in ("flashfold", "foldback"):
            try:
                res = compact(h, budget=r.choice([64, 300, 2000]), force=r.random() < 0.7, profile=profile)
            except (TypeError, ValueError):
                continue  # a clear refusal is fine
            json.dumps(res.messages, default=str)
            recall(res.archive, {"query": "x"})
            recall(res.archive, {"ref": "m1"})
        try:
            fold(h, window=1000)
        except (TypeError, ValueError):
            pass

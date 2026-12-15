"""Deterministic generator of varied agent conversations in all four wire formats.

Each case is built from one abstract conversation (a list of events) and
rendered as Anthropic Messages, OpenAI Chat Completions, OpenAI Responses
(snake_case, or Agents SDK camelCase) or Vercel AI SDK messages. A share of the
cases is deliberately broken (missing fields, orphan results, malformed JSON,
odd types) to exercise the edges.

    python verify/gen_corpus.py --cases 3000 --seed 1 --out corpus.json
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Any, Dict, List

# Only BMP characters here: the Python port counts code points and the
# TypeScript original counts UTF-16 units, which differ for astral characters
# (emoji). Those are checked separately (see ASTRAL in run_diff.py).
ODD = ["é", "ü", "中文", "★", "—", "“quoted”", "é", " ", "​", "﻿", " ", "\t", "\r\n", "ñ", "Ω", "→", "…"]

DIRS = ["/work/app", "/home/dev/proj", "/srv/api", "~/code/tool", "/repo"]
FILES = [
    "src/index.ts", "src/server.py", "src/utils/strings.ts", "lib/parser.rb", "tests/test_api.py", "package.json",
    "README.md", "src/components/Button.tsx", "cmd/main.go", "Cargo.toml", "src/lib.rs", "config/settings.yaml",
    "docs/guide.md", "scripts/build.sh", "src/db/models.py", ".env.example", "Makefile", "src/app/routes/user.ts",
]
IDENTS = ["parseConfig", "handle_request", "UserService", "validate_input", "retryWithBackoff", "TokenBucket", "MAX_RETRIES", "fetchUser", "build_index", "SessionStore"]
URLS = ["https://docs.python.org/3/library/re.html", "https://developer.mozilla.org/en-US/docs/Web/API/fetch", "https://github.com/org/repo/issues/42", "https://example.com/api?token=abc&page=2#frag", "http://localhost:3000/health", "https://stackoverflow.com/questions/12345/how-to-x"]
WORDS = "the a fix bug test api server config parse error retry user token cache index build deploy route handler model schema migrate log timeout memory leak slow query".split()


def sentence(r: random.Random, n: int = 10) -> str:
    ws = [r.choice(WORDS) for _ in range(n)]
    if r.random() < 0.3:
        ws.insert(r.randrange(len(ws)), r.choice(IDENTS))
    if r.random() < 0.3:
        ws.insert(r.randrange(len(ws)), r.choice(FILES))
    if r.random() < 0.15:
        ws.insert(r.randrange(len(ws)), r.choice(ODD))
    s = " ".join(ws)
    return s[0].upper() + s[1:] + r.choice([".", "?", "!", ":", ""])


def para(r: random.Random, lines: int) -> str:
    return "\n".join(sentence(r, r.randint(3, 14)) for _ in range(lines))


def code(r: random.Random, lines: int) -> str:
    out = []
    for i in range(lines):
        idt = r.choice(IDENTS)
        out.append(r.choice([
            f"  const {idt}_{i} = compute({i}, '{r.choice(WORDS)}');",
            f"def {idt.lower()}_{i}(x):\n    return x + {i}",
            f"    if err != nil {{ return fmt.Errorf(\"{r.choice(WORDS)}: %w\", err) }}",
            f"import {{ {idt} }} from './{r.choice(FILES).rsplit('.', 1)[0]}';",
            f"# {sentence(r, 6)}",
        ]))
    return "\n".join(out)


def output(r: random.Random, fail: bool) -> str:
    size = r.choice([0, 1, 3, 10, 40, 200, 800]) if r.random() < 0.9 else r.randint(1000, 4000)
    body = code(r, size) if r.random() < 0.5 else para(r, size)
    if fail:
        tail = r.choice([
            f"Traceback (most recent call last):\n  File \"{r.choice(FILES)}\", line {r.randint(1, 400)}, in {r.choice(IDENTS)}\nValueError: {sentence(r, 6)}",
            f"FAIL {r.choice(FILES)}\n  ● {r.choice(IDENTS)} › {sentence(r, 4)}\n    expect(received).toBe(expected)",
            f"error[E0308]: mismatched types\n --> {r.choice(FILES)}:{r.randint(1, 99)}:5",
            f"npm ERR! code ELIFECYCLE\nnpm ERR! errno 1\nExit code: {r.randint(1, 3)}",
            f"Error: ENOENT: no such file or directory, open '{r.choice(DIRS)}/{r.choice(FILES)}'",
        ])
        return (body + "\n" + tail).strip()
    return (body + ("\n" + r.choice(["PASS all tests", "ok", "Done in 2.3s", "exit code 0", "Build succeeded", ""]))).strip()


def tool_event(r: random.Random, i: int) -> Dict[str, Any]:
    d = r.choice(DIRS)
    f = r.choice(FILES)
    p = f"{d}/{f}" if r.random() < 0.6 else f
    kind = r.choice(["read", "bash", "bash", "edit", "write", "grep", "web", "todo", "multiedit", "patch", "glob", "odd"])
    dialect = r.choice(["cc", "generic", "codex"])
    if kind == "read":
        name, inp = ({"cc": ("Read", {"file_path": p}), "generic": ("read_file", {"path": p}), "codex": ("view", {"path": p, "view_range": [1, 80]})})[dialect]
    elif kind == "bash":
        cmd = r.choice([
            f"cd {d} && npm test -- {r.choice(IDENTS)}",
            "pytest -x -q tests/",
            "git status && git diff --stat",
            f"cat > {f} <<'EOF'\n{code(r, r.randint(1, 8))}\nEOF",
            f"sed -i 's/{r.choice(IDENTS)}/{r.choice(IDENTS)}/g' {f}",
            f"python - <<'PY'\nimport re\nsrc = open('{f}').read()\nsrc = src.replace('a', 'b')\nopen('{f}', 'w').write(src)\nPY",
            f"FOO=1 make build 2>&1 | tail -20",
            f"rg -n '{r.choice(IDENTS)}' src/",
            f"echo '{sentence(r, 3)}' >> {f}",
            "git checkout -- " + f,
            "ls -la " + d,
            f"cd {d}\nnpm run lint &> lint.log; cat lint.log",
        ])
        name, inp = ({"cc": ("Bash", {"command": cmd, "description": sentence(r, 4)}), "generic": ("run_shell", {"command": cmd}), "codex": ("shell", {"command": ["bash", "-lc", cmd], "workdir": d})})[dialect]
    elif kind == "edit":
        inp = {"file_path": p, "old_string": code(r, r.randint(1, 4)), "new_string": code(r, r.randint(1, 6))}
        name = {"cc": "Edit", "generic": "edit_file", "codex": "str_replace_editor"}[dialect]
        if dialect == "codex":
            inp = {"command": "str_replace", "path": p, "old_str": inp["old_string"], "new_str": inp["new_string"]}
    elif kind == "write":
        name, inp = ("Write" if dialect == "cc" else "write_file", {"file_path" if dialect == "cc" else "path": p, "content": code(r, r.randint(1, 30))})
    elif kind == "grep":
        name, inp = ("Grep" if dialect == "cc" else "search", {"pattern": r.choice(IDENTS), "path": d})
    elif kind == "web":
        name, inp = ("WebFetch" if dialect == "cc" else "fetch_url", {"url": r.choice(URLS), "prompt": sentence(r, 5)})
    elif kind == "todo":
        todos = [{"content": sentence(r, 4), "status": r.choice(["pending", "in_progress", "completed"]), "activeForm": sentence(r, 3)} for _ in range(r.randint(1, 6))]
        name, inp = ("TodoWrite", {"todos": todos}) if dialect == "cc" else ("update_plan", {"plan": [{"step": t["content"], "status": t["status"]} for t in todos]})
    elif kind == "multiedit":
        name, inp = "MultiEdit", {"file_path": p, "edits": [{"old_string": code(r, 1), "new_string": code(r, 2)} for _ in range(r.randint(1, 3))]}
    elif kind == "patch":
        name, inp = "apply_patch", {"input": f"*** Begin Patch\n*** Update File: {f}\n@@\n-{code(r, 1)}\n+{code(r, 1)}\n*** End Patch"}
    elif kind == "glob":
        name, inp = "Glob", {"pattern": "**/*.ts"}
    else:
        name, inp = r.choice([("mcp__server__do_thing", {"q": sentence(r, 3), "n": r.randint(1, 9), "nested": {"a": [1, 2.5, None, True]}}), ("weird tool!", "just a string input"), ("", {}), ("Task", {"description": sentence(r, 3), "prompt": para(r, 3)})])
    fail = r.random() < 0.2
    out = output(r, fail)
    if kind == "edit" and not fail:
        out = r.choice(["File updated.", "The file has been updated successfully.", f"Edited {p}"])
    return {"kind": "call", "id": f"call_{i}_{r.randint(0, 99999)}", "name": name, "input": inp, "result": out, "error": fail, "result_shape": r.choice(["str", "str", "blocks", "json"])}


def conversation(r: random.Random) -> List[Dict[str, Any]]:
    ev: List[Dict[str, Any]] = []
    if r.random() < 0.8:
        ev.append({"kind": "system", "text": "You are a coding agent. " + sentence(r, 6)})
    turns = r.choice([1, 2, 3, 5, 8, 12, 20, 35]) if r.random() < 0.95 else r.randint(50, 90)
    n = 0
    for _t in range(turns):
        u = r.random()
        if u < 0.7:
            ev.append({"kind": "user", "text": sentence(r, r.randint(4, 30)) + ("\n" + para(r, r.randint(1, 5)) if r.random() < 0.3 else "")})
        elif u < 0.78:
            ev.append({"kind": "user", "text": "continue"})
        elif u < 0.84:
            ev.append({"kind": "user", "text": "<system-reminder>\n" + sentence(r, 8) + "\n</system-reminder>"})
        elif u < 0.88:
            ev.append({"kind": "user", "text": "[Request interrupted by user]"})
        elif u < 0.92:
            ev.append({"kind": "user", "text": "Here is the log:\n```\n" + output(r, True) + "\n```\nWhat is wrong?"})
        elif u < 0.95:
            ev.append({"kind": "user", "text": "<foldback-brief>\n[m1.0] USER:\n  " + sentence(r, 5) + "\n</foldback-brief>\n\n" + sentence(r, 8)})
        else:
            ev.append({"kind": "user", "text": sentence(r, 6), "image": True})
        steps = r.choice([0, 1, 2, 3, 5, 8, 14])
        for _s in range(steps):
            if r.random() < 0.35:
                ev.append({"kind": "assistant", "text": sentence(r, r.randint(3, 25)), "thinking": para(r, 2) if r.random() < 0.2 else None})
            n += 1
            ev.append(tool_event(r, n))
            if r.random() < 0.15:  # parallel calls
                n += 1
                ev[-1]["parallel"] = tool_event(r, n)
        if r.random() < 0.85:
            ev.append({"kind": "assistant", "text": para(r, r.randint(1, 6)) if r.random() < 0.5 else sentence(r, r.randint(5, 40)), "thinking": None})
    if r.random() < 0.2:  # ends on an open call / open request
        if r.random() < 0.5:
            n += 1
            t = tool_event(r, n)
            t["open"] = True
            ev.append(t)
        else:
            ev.append({"kind": "user", "text": sentence(r, 10)})
    return ev


def result_content(r: random.Random, e: Dict[str, Any]) -> Any:
    if e["result_shape"] == "blocks":
        return [{"type": "text", "text": e["result"]}]
    return e["result"]


def to_anthropic(ev: List[Dict[str, Any]], r: random.Random) -> List[Any]:
    out: List[Any] = []
    for e in ev:
        k = e["kind"]
        if k == "system":
            out.append({"role": "system", "content": e["text"]})
        elif k == "user":
            if e.get("image"):
                out.append({"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}, {"type": "text", "text": e["text"]}]})
            else:
                out.append({"role": "user", "content": e["text"] if r.random() < 0.7 else [{"type": "text", "text": e["text"]}]})
        elif k == "assistant":
            c = []
            if e.get("thinking"):
                c.append({"type": "thinking", "thinking": e["thinking"], "signature": "sig"})
            c.append({"type": "text", "text": e["text"]})
            out.append({"role": "assistant", "content": c})
        else:
            calls = [e] + ([e["parallel"]] if e.get("parallel") else [])
            out.append({"role": "assistant", "content": [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["input"]} for c in calls]})
            if not e.get("open"):
                out.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": c["id"], "content": result_content(r, c), **({"is_error": True} if c["error"] else {})} for c in calls]})
    return out


def _args(inp: Any) -> str:
    return json.dumps(inp, ensure_ascii=False, separators=(",", ":")) if not isinstance(inp, str) else inp


def to_openai(ev: List[Dict[str, Any]], r: random.Random) -> List[Any]:
    out: List[Any] = []
    for e in ev:
        k = e["kind"]
        if k == "system":
            out.append({"role": r.choice(["system", "developer"]), "content": e["text"]})
        elif k == "user":
            if e.get("image"):
                out.append({"role": "user", "content": [{"type": "text", "text": e["text"]}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]})
            else:
                out.append({"role": "user", "content": e["text"]})
        elif k == "assistant":
            out.append({"role": "assistant", "content": e["text"]})
        else:
            calls = [e] + ([e["parallel"]] if e.get("parallel") else [])
            out.append({"role": "assistant", "content": None if r.random() < 0.6 else sentence(r, 5), "tool_calls": [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": _args(c["input"])}} for c in calls]})
            if not e.get("open"):
                for c in calls:
                    out.append({"role": "tool", "tool_call_id": c["id"], "content": c["result"]})
    return out


def to_responses(ev: List[Dict[str, Any]], r: random.Random, camel: bool) -> List[Any]:
    out: List[Any] = []
    cid = "callId" if camel else "call_id"
    for e in ev:
        k = e["kind"]
        if k == "system":
            if not camel:
                out.append({"role": "developer", "content": e["text"]})
        elif k == "user":
            out.append({"role": "user", "content": e["text"] if camel or r.random() < 0.3 else [{"type": "input_text", "text": e["text"]}]})
        elif k == "assistant":
            if e.get("thinking") and not camel:
                out.append({"type": "reasoning", "summary": [{"type": "summary_text", "text": e["thinking"]}]})
            out.append({"type": "message", "role": "assistant", **({"status": "completed"} if camel else {}), "content": [{"type": "output_text", "text": e["text"]}]})
        else:
            calls = [e] + ([e["parallel"]] if e.get("parallel") else [])
            for c in calls:
                if not camel and r.random() < 0.3:
                    out.append({"type": "reasoning", "summary": [{"type": "summary_text", "text": f"Calling {c['name']} next."}]})
                out.append({"type": "function_call", cid: c["id"], "name": c["name"], "arguments": _args(c["input"]), **({"status": "completed"} if camel else {})})
            if not e.get("open"):
                for c in calls:
                    if camel:
                        out.append({"type": "function_call_result", "callId": c["id"], "name": c["name"], "status": "completed", "output": {"type": "text", "text": c["result"]}})
                    else:
                        out.append({"type": "function_call_output", "call_id": c["id"], "output": c["result"]})
    return out


def to_ai_sdk(ev: List[Dict[str, Any]], r: random.Random) -> List[Any]:
    out: List[Any] = []
    for e in ev:
        k = e["kind"]
        if k == "system":
            out.append({"role": "system", "content": e["text"]})
        elif k == "user":
            if e.get("image"):
                out.append({"role": "user", "content": [{"type": "text", "text": e["text"]}, {"type": "image", "image": "data:image/png;base64,iVBORw0KGgo=", "mediaType": "image/png"}]})
            else:
                out.append({"role": "user", "content": e["text"]})
        elif k == "assistant":
            parts = []
            if e.get("thinking"):
                parts.append({"type": "reasoning", "text": e["thinking"]})
            parts.append({"type": "text", "text": e["text"]})
            out.append({"role": "assistant", "content": parts})
        else:
            calls = [e] + ([e["parallel"]] if e.get("parallel") else [])
            out.append({"role": "assistant", "content": [{"type": "tool-call", "toolCallId": c["id"], "toolName": c["name"], "input": c["input"]} for c in calls]})
            if not e.get("open"):
                parts = []
                for c in calls:
                    if c["error"]:
                        o = {"type": "error-text", "value": c["result"]}
                    elif c["result_shape"] == "json":
                        o = {"type": "json", "value": {"stdout": c["result"], "code": 0}}
                    else:
                        o = {"type": "text", "value": c["result"]}
                    parts.append({"type": "tool-result", "toolCallId": c["id"], "toolName": c["name"], "output": o})
                out.append({"role": "tool", "content": parts})
    return out


def chaos(msgs: List[Any], r: random.Random) -> List[Any]:
    """Break a conversation in small ways: what real histories and buggy callers send."""
    msgs = json.loads(json.dumps(msgs))
    for _ in range(r.randint(1, 6)):
        if not msgs:
            break
        i = r.randrange(len(msgs))
        m = msgs[i]
        op = r.randrange(14)
        if op == 0:
            msgs.insert(i, None)
        elif op == 1:
            msgs.insert(i, "a bare string message")
        elif op == 2 and isinstance(m, dict):
            m["content"] = None
        elif op == 3 and isinstance(m, dict):
            m["content"] = r.choice([42, 3.5, True, [], {}, [None, 7, "x"], {"text": "obj content"}])
        elif op == 4:
            del msgs[i]  # leaves an orphan call or result
        elif op == 5 and isinstance(m, dict):
            m.pop("role", None)
        elif op == 6 and isinstance(m, dict) and isinstance(m.get("tool_calls"), list) and m["tool_calls"]:
            m["tool_calls"][0]["function"]["arguments"] = '{"path": "src/a.py", broken'
        elif op == 7 and isinstance(m, dict) and isinstance(m.get("arguments"), str):
            m["arguments"] = "not json at all {"
        elif op == 8:
            msgs.insert(i, {"role": "user", "content": ""})
        elif op == 9:
            msgs.insert(i, {"role": "assistant", "content": [{"type": "mystery_block", "data": [1, 2, 3]}]})
        elif op == 10:
            msgs.insert(i, {"role": "user", "content": "x" * r.randint(20000, 60000)})
        elif op == 11 and isinstance(m, dict) and isinstance(m.get("content"), list):
            r.shuffle(m["content"])
        elif op == 12:
            msgs.insert(i, {"role": "user", "content": '<foldback v="1" covered="3" tail="1">\nDigest of the conversation so far\n## Timeline\n[t1] USER: old work on src/old.py\n</foldback>'})
        elif op == 13 and isinstance(m, dict):
            m["role"] = r.choice(["function", "developer", "model", 7])
    return msgs


def make_case(seed: int) -> Dict[str, Any]:
    r = random.Random(seed)
    ev = conversation(r)
    fmt = r.choice(["anthropic", "openai", "responses", "agents", "ai-sdk"])
    msgs = {
        "anthropic": lambda: to_anthropic(ev, r),
        "openai": lambda: to_openai(ev, r),
        "responses": lambda: to_responses(ev, r, False),
        "agents": lambda: to_responses(ev, r, True),
        "ai-sdk": lambda: to_ai_sdk(ev, r),
    }[fmt]()
    broken = r.random() < 0.15
    if broken:
        msgs = chaos(msgs, r)
    users = [e["text"] for e in ev if e["kind"] == "user"]
    queries = [r.choice(IDENTS), r.choice(FILES), sentence(r, 3), r.choice(WORDS) + " " + r.choice(WORDS)]
    total = sum(len(json.dumps(m)) for m in msgs)
    budgets = sorted({max(64, int(total / 4 * f)) for f in (r.uniform(0.05, 0.2), r.uniform(0.2, 0.6), 1.5)} | {r.choice([64, 300, 1700, 8000])})
    return {
        "id": seed,
        "gen": fmt,
        "broken": broken,
        "messages": msgs,
        "budgets": budgets,
        "tail_share": r.choice([None, 0, 0.1, 0.25, 0.5, 0.9]),
        "recall_false": r.random() < 0.2,
        "counter": r.choice(["default", "default", "c33"]),
        "weights": r.choice([None, None, None, {"files": 0.3, "names": 0}, {"work": 0, "timeline": 1}]),
        "refs": ["t1", "t2", f"t{r.randint(1, 40)}", "m0", f"m{r.randint(0, 60)}", f"m{r.randint(0, 60)}.{r.randint(0, 3)}", "[m3.1]", "x9", "T1"],
        "offset": r.choice([0, 0, 50, 5000]),
        "queries": queries,
        "brief_msg": r.choice(users) if users else "",
        "fold_window": r.choice([1000, 2000, 4000, 12000]),
        "fold_placement": r.choice(["inside", "before"]),
        "fold_brief": r.choice([0, 200, 600]),
    }


def claude_code_case(seed: int) -> Dict[str, Any]:
    r = random.Random(seed)
    ev = conversation(r)
    msgs = to_anthropic(ev, r)
    lines = []
    for m in msgs:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant":
            mid = f"msg_{r.randint(0, 999999)}"
            blocks = m["content"]
            if len(blocks) > 1 and r.random() < 0.5:  # Claude Code writes one record per block
                for b in blocks:
                    lines.append({"type": "assistant", "message": {"id": mid, "role": "assistant", "content": [b]}})
            else:
                lines.append({"type": "assistant", "message": {"id": mid, "role": "assistant", "content": blocks}})
        else:
            rec: Dict[str, Any] = {"type": "user", "message": {"role": "user", "content": m["content"]}}
            x = r.random()
            if x < 0.05:
                rec["isMeta"] = True
            elif x < 0.08:
                rec["isSidechain"] = True
            elif x < 0.1:
                rec["isCompactSummary"] = True
            lines.append(rec)
        if r.random() < 0.05:
            lines.append({"type": "attachment", "attachment": {"type": "queued_command", "prompt": sentence(r, 6)}})
        if r.random() < 0.05:
            lines.append({"type": "summary", "summary": "x"})
    text = "\n".join(json.dumps(l, ensure_ascii=False) for l in lines)
    if r.random() < 0.3:
        text += '\n{"message": broken json\n\n'
    return {"id": seed, "jsonl": text}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cases = [make_case(a.seed * 1_000_003 + i) for i in range(a.cases)]
    cc = [claude_code_case(a.seed * 7_000_001 + i) for i in range(max(1, a.cases // 10))]
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"cases": cases, "claude_code": cc}, f, ensure_ascii=False)


if __name__ == "__main__":
    main()

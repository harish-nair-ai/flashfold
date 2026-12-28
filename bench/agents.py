"""flashfold in Pi and OpenCode against each app's own compaction, on stretches of your own Claude Code sessions.

Each stretch (about 103,000 tokens, at most 3 per session) is loaded into the real app. The app compacts it, once by
itself and once with flashfold, and is then given one more prompt. What it sends to the model at that point is what gets
tested. A local stand-in takes the app's requests: it passes a request for a summary on to a strong model and answers
"ok" to the rest. Questions and marks work as in head_to_head.py.

  pi, opencode               what the app sends after its own compaction
  pi_flashfold, ..           what it sends with flashfold at its default settings, with up to 8 `recall` lookups
  pi_same_size, ..           flashfold held to the size of the app's own result, with the same lookups

THIS SENDS TEXT FROM YOUR SESSIONS TO CLAUDE, through the `claude` command you are logged in to, and uses your quota:
about 20 requests a stretch. Replies are cached in --out. The apps get a home folder of their own there.

    python bench/agents.py --out qa --pi path/to/pi --opencode path/to/opencode [--limit 20] [--shard 0/4] [--capture-only]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(HERE)]

import live  # noqa: E402
from cases import messages_text  # noqa: E402
from flashfold import opencode as oc  # noqa: E402
from flashfold import pi_extension as pi  # noqa: E402
from flashfold.claude_code import parse_claude_code  # noqa: E402
from flashfold.recall import recall  # noqa: E402
from flashfold.types import Archive  # noqa: E402
from head_to_head import Client  # noqa: E402

SIZE = 103000
NONE = {"input": 0, "output": 0, "reasoning": 0, "cache": {"read": 0, "write": 0}}
ARMS = [f"{app}{kind}" for app in ("pi", "opencode") for kind in ("", "_flashfold", "_same_size")]


def blocks(m: Dict[str, Any]) -> List[Dict[str, Any]]:
    c = m["content"]
    return [{"type": "text", "text": c}] if isinstance(c, str) else [b for b in c if isinstance(b, dict)]


def plain(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text") or "[image]" for b in content or [] if isinstance(b, dict))


def typed(m: Dict[str, Any]) -> bool:
    return m["role"] == "user" and any(b.get("type") == "text" and b["text"].strip() for b in blocks(m)) and not any(b.get("type") == "tool_result" for b in blocks(m))


# ------------------------------------------------------------- a stretch of a session, as each app keeps it


def for_pi(history: List[Dict[str, Any]], cwd: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = [{"type": "session", "version": 3, "id": "11111111-1111-4111-8111-111111111111", "timestamp": "2026-12-01T10:00:00.000Z", "cwd": cwd}]
    names: Dict[str, str] = {}

    def add(message: Dict[str, Any]) -> None:
        n = len(out)
        out.append({"type": "message", "id": f"{n:08x}", "parentId": f"{n - 1:08x}" if n > 1 else None, "timestamp": "2026-12-01T10:00:00.000Z", "message": {**message, "timestamp": 1796119200000 + n}})

    for m in history:
        text = [{"type": "text", "text": b["text"]} for b in blocks(m) if b.get("type") == "text" and b["text"]]
        if m["role"] == "user":
            for b in blocks(m):
                if b.get("type") == "tool_result":
                    call = b["tool_use_id"]
                    add({"role": "toolResult", "toolCallId": call, "toolName": names.get(call, "tool"), "content": [{"type": "text", "text": plain(b.get("content"))}], "isError": bool(b.get("is_error"))})
            if text:
                add({"role": "user", "content": text})
            continue
        calls = [{"type": "toolCall", "id": b["id"], "name": b["name"], "arguments": b["input"]} for b in blocks(m) if b.get("type") == "tool_use"]
        names.update({c["id"]: c["name"] for c in calls})
        if text or calls:
            usage = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}}
            add({"role": "assistant", "content": text + calls, "api": "openai-completions", "provider": "bench", "model": "m", "usage": usage, "stopReason": "toolUse" if calls else "stop"})
    return out


def for_opencode(history: List[Dict[str, Any]], cwd: str, sid: str) -> List[Dict[str, Any]]:
    results = {b["tool_use_id"]: b for m in history for b in blocks(m) if b.get("type") == "tool_result"}
    out: List[Dict[str, Any]] = []
    parent = ""
    for n, m in enumerate(history):
        text = [b["text"] for b in blocks(m) if b.get("type") == "text" and b["text"]]
        calls = [b for b in blocks(m) if b.get("type") == "tool_use"]
        if not text and not calls:
            continue
        mid, at = f"msg_{n:012x}bench000000000", 1796119200000 + n
        parts: List[Dict[str, Any]] = [{"type": "text", "text": t} for t in text]
        for c in calls:
            r = results.get(c["id"], {"content": "[interrupted]", "is_error": True})
            state = {"input": c["input"], "time": {"start": at, "end": at}, "metadata": {}}
            state.update({"status": "error", "error": plain(r.get("content"))} if r.get("is_error") else {"status": "completed", "output": plain(r.get("content")), "title": c["name"]})
            parts.append({"type": "tool", "tool": c["name"], "callID": c["id"], "state": state})
        if m["role"] == "user":
            parent = mid
            info = {"role": "user", "time": {"created": at}, "agent": "build", "model": {"providerID": "bench", "modelID": "m"}}
        else:
            info = {"role": "assistant", "parentID": parent, "mode": "build", "agent": "build", "path": {"cwd": cwd, "root": cwd}, "cost": 0, "tokens": NONE,
                    "modelID": "m", "providerID": "bench", "time": {"created": at, "completed": at}, "finish": "tool-calls" if calls else "stop"}
        out.append({"info": {**info, "id": mid, "sessionID": sid}, "parts": [{**p, "id": f"prt_{n:012x}{k:03d}bench000000", "sessionID": sid, "messageID": mid} for k, p in enumerate(parts)]})
    return out


def stretches(projects: Path) -> List[Dict[str, Any]]:
    found = []
    for f in sorted(projects.glob("*/*.jsonl")):
        if f.stat().st_size < 4 * SIZE or "scratchpad" in str(f):
            continue
        history = parse_claude_code(f.read_text(encoding="utf-8", errors="replace"))
        mine, start = [], 0
        while start < len(history):
            while start < len(history) and not typed(history[start]):
                start += 1
            size, end = 0, start
            while end < len(history) and size < SIZE * 4:
                size += sum(len(b.get("text") or "") + (len(json.dumps(b["input"])) if b.get("type") == "tool_use" else 0) + (len(plain(b.get("content"))) if b.get("type") == "tool_result" else 0) for b in blocks(history[end]))
                end += 1
            if size < SIZE * 4:
                break
            while end < len(history) and any(b.get("type") == "tool_result" for b in blocks(history[end])):
                end += 1  # the results of the last calls
            if size < SIZE * 6:  # one huge message would leave nothing to choose
                mine.append({"id": f"{f.stem[:8]}-{start}", "history": history[start:end]})
            start = end
        random.Random(7).shuffle(mine)
        found += mine[:3]
    random.Random(11).shuffle(found)
    return found


# ------------------------------------------------------------- the apps


def shown(messages: List[Dict[str, Any]]) -> str:
    parts = []
    for m in messages:
        if m["role"] in ("system", "developer"):
            continue
        parts.append(f"[{m['role']}] {plain(m.get('content'))}")
        parts += [f"[tool call] {c['function']['name']} {c['function']['arguments']}" for c in m.get("tool_calls") or []]
    return "\n".join(parts)


class StandIn:
    """The model the apps talk to."""

    def __init__(self, client: Client, writer: str) -> None:
        self.requests: List[List[Dict[str, Any]]] = []
        self.summaries = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                messages = body["messages"]
                last = plain(messages[-1].get("content"))
                system = "\n".join(plain(m["content"]) for m in messages if m["role"] in ("system", "developer"))
                text = "ok"
                if last.strip().strip('"').endswith("Continue."):
                    outer.requests.append(messages)
                elif "title generator" not in system:
                    outer.summaries += 1
                    text = client.chat(writer, system or "You summarize conversations.", shown(messages))
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for delta, finish in (({"role": "assistant", "content": text}, None), ({}, "stop")):
                    chunk = {"id": "x", "object": "chat.completion.chunk", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                             "usage": {"prompt_tokens": 9, "completion_tokens": 9, "total_tokens": 18}}
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def clean_env(home: Path, **more: str) -> Dict[str, str]:
    keep = {k: v for k, v in os.environ.items() if not k.startswith(("PI_", "OPENCODE", "CLAUDE", "ANTHROPIC", "OPENAI", "XDG_", "FLASHFOLD"))}
    return {**keep, "HOME": str(home), **{f"XDG_{k}_HOME": str(home / k.lower()) for k in ("CONFIG", "DATA", "CACHE", "STATE")}, **more}


def run_pi(binary: str, work: Path, history: List[Dict[str, Any]], model: StandIn, flashfold: bool) -> Dict[str, Any]:
    home, cwd = work / "home", work / "cwd"
    agent = home / ".pi" / "agent"
    agent.mkdir(parents=True, exist_ok=True), cwd.mkdir(exist_ok=True)
    (agent / "models.json").write_text(json.dumps({"providers": {"bench": {"baseUrl": model.url, "api": "openai-completions", "apiKey": "x", "models": [{"id": "m", "contextWindow": 200000}]}}}))
    session = work / "session.jsonl"
    entries = for_pi(history, str(cwd))
    session.write_text("".join(json.dumps(e) + "\n" for e in entries))
    env = clean_env(home, PI_CODING_AGENT_DIR=str(agent), PI_OFFLINE="1")
    argv = [binary, "--mode", "rpc", "--provider", "bench", "--model", "m", "--session", str(session), *(["-e", str(ROOT / "pi" / "flashfold.js")] if flashfold else [])]
    p = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    assert p.stdin and p.stdout
    compacted: Dict[str, Any] = {}
    for ask in ({"type": "compact"}, {"type": "prompt", "message": "Continue."}):
        p.stdin.write(json.dumps(ask) + "\n")
        p.stdin.flush()
        for line in p.stdout:
            e = json.loads(line)
            if e.get("type") == "response" and e.get("success") is False:
                raise RuntimeError(f"pi: {e.get('error')}")
            if ask["type"] == "compact" and e.get("type") == "response" and e.get("command") == "compact":
                compacted = e["data"]
                break
            if e.get("type") == "agent_settled":
                break
    p.stdin.close()
    p.wait(20)
    by_flashfold = (compacted.get("details") or {}).get("by") == "flashfold"
    assert by_flashfold == flashfold, "the wrong side compacted"
    return {"context": shown(model.requests[-1][:-1]), "summary": compacted["summary"], "first": compacted["firstKeptEntryId"], "entries": entries}


def run_opencode(binary: str, work: Path, history: List[Dict[str, Any]], model: StandIn, flashfold: bool) -> Dict[str, Any]:
    home, cwd = work / "home", work / "cwd"
    cwd.mkdir(exist_ok=True)
    # Shared by all runs, because OpenCode installs a package there on its first start.
    shared = work.parent / "opencode-shared"
    (shared / "config" / "opencode").mkdir(parents=True, exist_ok=True)
    config = {"autoupdate": False, "share": "disabled", "model": "bench/m", "small_model": "bench/m",
              "provider": {"bench": {"npm": "@ai-sdk/openai-compatible", "options": {"baseURL": model.url, "apiKey": "x"}, "models": {"m": {"limit": {"context": 200000, "output": 8000}}}}},
              "plugin": [str(ROOT / "opencode" / "flashfold.js")] if flashfold else []}
    env = {**clean_env(home), "XDG_CONFIG_HOME": str(shared / "config"), "XDG_CACHE_HOME": str(shared / "cache"), "OPENCODE_CONFIG_CONTENT": json.dumps(config)}
    log = open(work / "opencode.log", "w")

    sid = "ses_000000000001bench000000000"
    messages = for_opencode(history, str(cwd), sid)
    info = {"id": sid, "slug": "bench", "projectID": "global", "directory": str(cwd), "title": "bench", "version": "1.18.30", "time": {"created": 1796119200000, "updated": 1796119200000}}
    (work / "import.json").write_text(json.dumps({"info": info, "messages": messages}))
    r = subprocess.run([binary, "import", str(work / "import.json")], env=env, cwd=cwd, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise RuntimeError("opencode import: " + (r.stdout + r.stderr)[-600:])
    with subprocess.Popen([binary, "serve", "--port", "0"], env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=log, text=True) as p:
        try:
            assert p.stdout
            url = next(line.split()[-1] for line in p.stdout if "listening on" in line)

            def api(path: str, body: Any = None) -> Any:
                req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(), headers={"content-type": "application/json"})
                with urllib.request.urlopen(req, timeout=400) as a:
                    return json.loads(a.read() or b"null")

            assert len(api(f"/session/{sid}/message")) == len(messages)
            if not flashfold:
                api(f"/session/{sid}/summarize", {"providerID": "bench", "modelID": "m"})
            api(f"/session/{sid}/message", {"model": {"providerID": "bench", "modelID": "m"}, "parts": [{"type": "text", "text": "Continue."}]})
        finally:
            p.terminate()
    context = shown(model.requests[-1][:-1])
    assert ("folded by flashfold" in context[:200]) == flashfold, "the wrong side compacted"
    return {"context": context, "messages": messages}


# ------------------------------------------------------------- one stretch


def by_number(client: Client, model: str, system: str, user: str, n: int, kind: str) -> List[Any]:
    """A reply with one value for each of n items. In a plain list one skipped item would shift all that follow."""
    system = system.split(" Reply with")[0] + f" Reply with one JSON object that has every item's number as a key and {kind} as its value, like {{\"1\": ..., \"2\": ...}}."
    for again in range(4):
        reply = client.chat(model, system, user + "\n" * again)
        try:
            found = json.loads(reply[reply.index("{") : reply.rindex("}") + 1])
        except ValueError:
            continue
        if isinstance(found, dict) and set(found) == {str(i + 1) for i in range(n)}:
            return [found[str(i + 1)] for i in range(n)]
    raise RuntimeError("no reply covers every item")


def answer(client: Client, model: str, context: str, qs: List[Dict[str, Any]]) -> List[str]:
    listing = "\n".join(f"{i + 1}. {q['question']}" for i, q in enumerate(qs))
    return [str(x) for x in by_number(client, model, live.A_SYSTEM, f"Questions:\n{listing}\n\n<context>\n{context}", len(qs), "a short answer")]


def judge(client: Client, model: str, qs: List[Dict[str, Any]], answers: List[str], seed: str) -> List[bool]:
    order = list(range(len(qs)))
    random.Random(seed).shuffle(order)
    listing = "\n".join(f"{k + 1}. question: {qs[i]['question']}\n   reference: {qs[i]['answer']}\n   candidate: {answers[i]}" for k, i in enumerate(order))
    marks = [False] * len(qs)
    for i, mark in zip(order, by_number(client, model, live.J_SYSTEM, listing, len(qs), "true or false")):
        marks[i] = mark is True
    return marks


def look_up(client: Client, model: str, context: str, archive: Archive, qs: List[Dict[str, Any]], lookups: int = 8) -> str:
    """The context with what the model asked `recall` for."""
    listing = "\n".join(f"{i + 1}. {q['question']}" for i, q in enumerate(qs))
    calls = live._calls(client.chat(model, live.R_SYSTEM.replace("LOOKUPS", str(lookups)), f"Questions:\n{listing}\n\n<context>\n{context}")) or []
    return context + "\n\n" + "\n\n".join(f"recall({json.dumps(c)}):\n{recall(archive, c)}" for c in calls[:lookups])


def contexts(a: argparse.Namespace, client: Client, case: Dict[str, Any], out: Path) -> Dict[str, Any]:
    saved = out / "contexts" / f"{case['id']}.json"
    if saved.exists():
        return json.loads(saved.read_text())
    got: Dict[str, Any] = {}
    for app, runs, binary in (("pi", run_pi, a.pi), ("opencode", run_opencode, a.opencode)):
        for flashfold in (False, True):
            work = out / "work" / f"{case['id']}-{app}-{int(flashfold)}"
            shutil.rmtree(work, ignore_errors=True)  # what a stopped run left
            work.mkdir(parents=True)
            model = StandIn(client, a.writer)
            r = runs(binary, work, case["history"], model, flashfold)
            assert model.summaries > 0 or flashfold
            got[app + ("_flashfold" if flashfold else "")] = r["context"]
            if app == "pi" and not flashfold:
                size = len(r["summary"]) // 4
            elif app == "pi":
                smaller = pi.answer_compact(json.dumps({"entries": r["entries"][1:], "firstKeptEntryId": r["first"]}).encode(), budget=size)
                assert r["summary"] in r["context"]
                got["pi_same_size"] = r["context"].replace(r["summary"], smaller["digest"])
            elif flashfold:
                asked = [*r["messages"], {"info": {"role": "user", "id": "msg_next"}, "parts": [{"type": "text", "text": "Continue."}]}]
                f = oc.answer_fold(json.dumps({"messages": asked}).encode(), budget=len(got["opencode"]) // 4)
                kept = [c for m in r["messages"][f["keep"] :] for c in oc._convert(m)]
                got["opencode_same_size"] = f["digest"] + "\n" + messages_text(kept)
    saved.parent.mkdir(exist_ok=True)
    saved.write_text(json.dumps(got))
    return got


def one(a: argparse.Namespace, client: Client, case: Dict[str, Any], out: Path) -> Dict[str, Any]:
    t = time.time()
    texts = contexts(a, client, case, out)
    row: Dict[str, Any] = {"id": case["id"], "tokens": {arm: len(texts[arm]) // 4 for arm in ARMS}}
    if a.capture_only:
        print(case["id"], f"{time.time() - t:.0f}s", row["tokens"], flush=True)
        return row
    full = messages_text(case["history"])
    qs: List[Dict[str, Any]] = []
    for part, source in (("recent", full[-60000:]), ("old", full[: int(len(full) * 0.6)][-60000:])):
        qs += [{**q, "part": part} for q in live.questions(client, a.model, source, 8) or []]
    random.Random(case["id"]).shuffle(qs)
    archives = {"pi": [m for e in for_pi(case["history"], "")[1:] for m in pi._messages(e, {})], "opencode": [c for m in for_opencode(case["history"], "", "s") for c in oc._convert(m)]}
    for arm in ARMS:
        text = texts[arm]
        if "_" in arm:
            text = look_up(client, a.model, text, Archive(format="anthropic", messages=archives[arm.split("_")[0]]), qs)
        answers = answer(client, a.model, text, qs)
        marks = judge(client, a.judge, qs, answers, case["id"])
        for q, x, ok in zip(qs, answers, marks):
            q[arm] = {"answer": x, "right": ok}
    row["questions"] = qs
    print(case["id"], {arm: f"{sum(q[arm]['right'] for q in qs)}/{len(qs)}" for arm in ARMS}, row["tokens"], flush=True)
    return row


class Careful(Client):
    """Stops everything at a usage limit. The replies so far are cached, so the same command goes on from there."""

    def chat(self, model: str, system: str, user: str) -> str:
        try:
            return super().chat(model, system, user)
        except RuntimeError as e:
            print("STOPPED", e, flush=True)
            os._exit(3)


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--projects", default=os.path.expanduser("~/.claude/projects"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--pi", default="pi")
    ap.add_argument("--opencode", default="opencode")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--shard", default="0/1", help="do only every n-th stretch, to run several at once")
    ap.add_argument("--model", default="haiku", help="writes the questions and answers them")
    ap.add_argument("--writer", default="sonnet", help="writes the apps' own summaries")
    ap.add_argument("--judge", default="sonnet")
    ap.add_argument("--capture-only", action="store_true", help="stop once the apps have compacted")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    client = Careful(out)
    k, n = map(int, a.shard.split("/"))
    found = stretches(Path(a.projects))[: a.limit]
    print(f"{len(found)} stretches from {len({c['id'][:8] for c in found})} sessions", flush=True)
    rows = []
    for case in found[k::n]:
        try:
            rows.append(one(a, client, case, out))
        except Exception as e:  # noqa: BLE001 - one stretch that fails is counted, not hidden
            print(case["id"], "FAILED", type(e).__name__, str(e)[:700], flush=True)
    (out / f"result-{k}of{n}.json").write_text(json.dumps(rows, indent=1))
    for part in ("recent", "old", "all"):
        qs = [q for r in rows for q in r.get("questions", ()) if part in ("all", q["part"])]
        if qs:
            print(part, len(qs), {arm: f"{100 * sum(q[arm]['right'] for q in qs) / len(qs):.1f}%" for arm in ARMS})


if __name__ == "__main__":
    main()

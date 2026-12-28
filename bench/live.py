"""Live-model test: can a model answer what it needs to keep working from each compacted version?

This is the question-and-answer test of foldback's bench/live.ts, in Python,
for any OpenAI-compatible chat API. It runs on the recorded compactions (the
ones where the agent's own model wrote a summary), held-out split by default.

For each case a model writes questions from the conversation before the cut,
each with a short answer and a quote that must appear word for word in that
text (questions whose quote is not there are dropped). The model under test
then answers the questions from each version, and a judge that is not told
which version an answer came from marks each answer against the reference.

Versions:
  llm        the summary the agent's model wrote, plus the messages it kept
  flashfold  flashfold at the same size
  foldback   flashfold with profile="foldback" (byte-identical to foldback)
  tail       the last characters of the conversation, same size
  none       no context at all (how much the model guesses)
  recall     flashfold at the same size, and the model may call `recall` once,
             with up to --lookups requests, before it answers
  llm_recall the agent model's summary, with the same `recall` over the same
             archive: shows how much of the recall arm's lead comes from the
             digest and how much from being able to look things up

THIS SENDS TRANSCRIPT TEXT TO THE MODEL PROVIDER. The cases are built from
public transcripts (see the README). Point it at your own only if you are
happy for them to leave your machine.

    LIVE_API_KEY=... python bench/live.py cases.jsonl \
        [--base-url https://api.openai.com/v1] [--model gpt-4.1-mini] [--judge-model ...] \
        [--split test] [--limit 20] [--questions 12] [--out live.json] [--cache .live-cache] \
        [--dry-run] [--fake]

Every reply is cached on disk, so a rerun costs nothing and an interrupted run
picks up where it stopped. --dry-run sends nothing and prints how many requests
and roughly how many input tokens a run would take. --fake answers locally with
canned replies, to check the pipeline without a key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

from flashfold import compact, recall  # noqa: E402
from flashfold.recall import DESCRIPTION  # noqa: E402
from flashfold._js import stringify  # noqa: E402
from cases import messages_text  # noqa: E402

SOURCE_CHARS = 60_000
ARMS = ("llm", "llm_recall", "flashfold", "recall", "foldback", "tail", "none")
RECALL_ARMS = ("recall", "llm_recall")


# ------------------------------------------------------------------ model calls

class Client:
    def __init__(self, base_url: str, key: str, cache: Path, dry: bool, fake: bool) -> None:
        self.base_url = base_url.rstrip("/")
        self.key = key
        self.cache = cache
        self.dry = dry
        self.fake = fake
        self.sent = 0
        self.cached = 0
        self.tokens_in = 0
        cache.mkdir(parents=True, exist_ok=True)

    def chat(self, model: str, system: str, user: str) -> Optional[str]:
        body = {"model": model, "temperature": 0, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8", "surrogatepass")).hexdigest()
        path = self.cache / f"{key}.json"
        if path.exists():
            self.cached += 1
            return json.loads(path.read_text(encoding="utf-8"))["text"]
        self.tokens_in += (len(system) + len(user)) // 4
        if self.dry:
            return None
        if self.fake:
            text = _fake_reply(system, user)
        else:
            text = self._post(body)
        self.sent += 1
        path.write_text(json.dumps({"text": text}), encoding="utf-8")
        return text

    def _post(self, body: Dict[str, Any]) -> str:
        data = json.dumps(body).encode("utf-8", "surrogatepass")
        for attempt in range(6):
            req = urllib.request.Request(
                self.base_url + "/chat/completions",
                data=data,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
            )
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    return json.loads(r.read())["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                    time.sleep(2 ** attempt)
                    continue
                raise SystemExit(f"live.py: the API answered {e.code}: {e.read()[:300]!r}")
            except (urllib.error.URLError, TimeoutError):
                if attempt < 5:
                    time.sleep(2 ** attempt)
                    continue
                raise
        raise SystemExit("live.py: the API did not answer")


def _fake_reply(system: str, user: str) -> str:
    """Canned replies that exercise every step: real quotes, answers, verdicts."""
    if system.startswith("You write questions"):
        src = user.split("<conversation>\n", 1)[-1]
        words = re.findall(r"[A-Za-z_][A-Za-z0-9_./-]{5,}", src)
        qs = [{"question": f"Which name was used near {w}?", "answer": w, "quote": w} for w in words[-8:]]
        return json.dumps(qs)
    if system.startswith("You answer"):
        n = len(re.findall(r"^\d+\. ", user, re.M))
        ctx = user.split("<context>\n", 1)[-1]
        return json.dumps([ctx.split()[min(i, len(ctx.split()) - 1)] if ctx.split() else "unknown" for i in range(n)])
    if system.startswith("You mark"):
        n = len(re.findall(r"^\d+\. ", user, re.M))
        return json.dumps([("reference" in user) and i % 2 == 0 for i in range(n)])
    return "[]"


def _json_list(text: Optional[str]) -> Optional[list]:
    if text is None:
        return None
    m = re.search(r"\[[\s\S]*\]", text)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
    except ValueError:
        return None
    return v if isinstance(v, list) else None


# ------------------------------------------------------------------ the steps

Q_SYSTEM = (
    "You write questions that test whether someone can carry on this coding session. Ask about concrete things the "
    "session will need next: file paths, function and variable names, commands, errors, decisions, numbers. "
    "Reply with a JSON list only, each item {\"question\": ..., \"answer\": a short exact answer, \"quote\": a short "
    "quote copied word for word from the conversation that holds the answer}."
)
A_SYSTEM = (
    "You answer questions about a coding session using only the context given. If the context does not say, answer "
    "\"unknown\". Reply with a JSON list of short answers, one per question, in order."
)
R_SYSTEM = (
    "You will have to answer questions about a coding session. The context is a compacted version of it, and you can look "
    "things up first with a tool called `recall`. " + DESCRIPTION + " Reply with a JSON list of the calls to make now, each "
    "{\"query\": ...} or {\"ref\": ...}, at most LOOKUPS, for the questions the context does not already answer. "
    "Reply [] if it answers them all."
)
J_SYSTEM = (
    "You mark answers. For each numbered item, say whether the candidate answer means the same as the reference answer "
    "(names and numbers must match exactly; extra words are fine). Reply with a JSON list of true or false, in order."
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def questions(client: Client, model: str, source: str, n: int) -> Optional[List[dict]]:
    text = client.chat(model, Q_SYSTEM, f"Write {n} questions.\n\n<conversation>\n{source}")
    items = _json_list(text)
    if items is None:
        return None
    flat = _norm(source)
    keep = []
    for it in items:
        if not isinstance(it, dict):
            continue
        q, a, quote = it.get("question"), it.get("answer"), it.get("quote")
        if isinstance(q, str) and isinstance(a, str) and isinstance(quote, str) and len(_norm(quote)) >= 4 and _norm(quote) in flat:
            keep.append({"question": q, "answer": a})
    return keep[:n]


def answer(client: Client, model: str, context: str, qs: List[dict]) -> Optional[List[str]]:
    listing = "\n".join(f"{i + 1}. {q['question']}" for i, q in enumerate(qs))
    text = client.chat(model, A_SYSTEM, f"Questions:\n{listing}\n\n<context>\n{context or '(nothing)'}")
    items = _json_list(text)
    if items is None:
        return None
    return [str(x) for x in items][: len(qs)] + ["unknown"] * max(0, len(qs) - len(items))


_CALL = re.compile(r'\{\s*"(?:query|ref)"\s*:\s*"(?:[^"\\]|\\.)*"[^{}]*\}|<parameter name="(query|ref)">([^<]*)</parameter>')


def _calls(text: Optional[str]) -> Optional[List[dict]]:
    """The recall requests in a reply, as JSON or in the tool-call markup some models write instead."""
    if text is None:
        return None
    out = []
    for m in _CALL.finditer(text):
        try:
            out.append({m.group(1): m.group(2)} if m.group(1) else json.loads(m.group(0)))
        except ValueError:
            continue
    return out


def answer_with_recall(client: Client, model: str, context: str, archive: Any, qs: List[dict], lookups: int) -> Optional[List[str]]:
    """The model asks ``recall`` for what it is missing, then answers from the context and what came back."""
    listing = "\n".join(f"{i + 1}. {q['question']}" for i, q in enumerate(qs))
    calls = _calls(client.chat(model, R_SYSTEM.replace("LOOKUPS", str(lookups)), f"Questions:\n{listing}\n\n<context>\n{context}"))
    if calls is None:
        return None
    got = [f"recall({json.dumps(c)}):\n{recall(archive, c)}" for c in calls[:lookups]]
    return answer(client, model, context + "\n\n" + "\n\n".join(got), qs)


def judge(client: Client, model: str, qs: List[dict], answers: List[str], seed: str) -> Optional[List[bool]]:
    order = list(range(len(qs)))
    random.Random(seed).shuffle(order)
    listing = "\n".join(
        f"{k + 1}. question: {qs[i]['question']}\n   reference: {qs[i]['answer']}\n   candidate: {answers[i]}" for k, i in enumerate(order)
    )
    items = _json_list(client.chat(model, J_SYSTEM, listing))
    if items is None:
        return None
    marks = [False] * len(qs)
    for k, i in enumerate(order):
        marks[i] = bool(items[k]) if k < len(items) else False
    return marks


_BASE64 = re.compile(r'"data":"[A-Za-z0-9+/=]{100,}"')


def shown(messages: List[Any]) -> str:
    """Compacted messages as text. The model under test reads text only, so image data becomes a marker."""
    return _BASE64.sub('"data":"[image]"', stringify(messages))


def versions(case: dict, share: float = 0.0) -> Tuple[Dict[str, str], Any]:
    budget = case["budget"]
    h = case["history"]
    if share:
        budget = max(budget, int(share * compact(h, budget=budget, force=True).stats.input_tokens))
    full = messages_text(h)
    folded = compact(h, budget=budget, force=True)
    out = {
        "llm": case.get("llmText") or case.get("summary", ""),
        "llm_recall": case.get("llmText") or case.get("summary", ""),
        "flashfold": shown(folded.messages),
        "recall": shown(folded.messages),
        "foldback": shown(compact(h, budget=budget, force=True, profile="foldback").messages),
        "tail": full[-budget * 4:],
        "none": "",
    }
    return out, folded.archive


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cases", help="recorded cases from bench/cases.py")
    ap.add_argument("--base-url", default=os.environ.get("LIVE_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--model", default=os.environ.get("LIVE_MODEL", "gpt-4.1-mini"))
    ap.add_argument("--judge-model", default=os.environ.get("LIVE_JUDGE_MODEL"))
    ap.add_argument("--split", default="test", choices=("all", "dev", "test"))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--questions", type=int, default=12)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--part", default="recent", choices=("recent", "old"), help="ask about the last 60,000 characters, or the last 60,000 of the first 60%%")
    ap.add_argument("--share", type=float, default=0.0, help="compact to this share of the history instead of the summary's size (fold() uses 0.4 of the window)")
    ap.add_argument("--lookups", type=int, default=6, help="recall requests each recall arm may make")
    ap.add_argument("--out", default="live.json")
    ap.add_argument("--cache", default=".live-cache")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args(argv)
    key = os.environ.get("LIVE_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if not key and not (a.dry_run or a.fake):
        raise SystemExit("live.py: set LIVE_API_KEY (or OPENAI_API_KEY), or pass --dry-run or --fake")
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    judge_model = a.judge_model or a.model
    client = Client(a.base_url, key, Path(a.cache), a.dry_run, a.fake)

    cases = [json.loads(l) for l in open(a.cases, encoding="utf-8") if l.strip()]
    if a.split != "all":
        cases = [c for c in cases if c.get("split") == a.split]
    cases = [c for c in cases if c.get("summary")][: a.limit]

    right = {k: 0 for k in arms}
    asked = 0
    per_case = []
    for n, c in enumerate(cases):
        source = messages_text(c["history"])
        if a.part == "old":  # the part a recent-messages window has mostly lost
            source = source[: int(len(source) * 0.6)]
        source = source[-SOURCE_CHARS:]
        qs = questions(client, a.model, source, a.questions)
        if not qs:
            continue
        vs, archive = versions(c, a.share)
        row = {"file": c["file"], "k": c["k"], "questions": len(qs), "right": {}}
        for arm in arms:
            if arm in RECALL_ARMS:
                ans = answer_with_recall(client, a.model, vs[arm], archive, qs, a.lookups)
            else:
                ans = answer(client, a.model, vs[arm], qs)
            if ans is None:
                continue
            marks = judge(client, judge_model, qs, ans, f"{c['file']}:{c['k']}:{arm}")
            if marks is None:
                continue
            row["right"][arm] = sum(marks)
            right[arm] += sum(marks)
        asked += len(qs)
        per_case.append(row)
        print(f"[{n + 1}/{len(cases)}] {len(qs)} questions  " + "  ".join(f"{k}={row['right'].get(k, '-')}" for k in arms), flush=True)

    if a.dry_run:
        print(f"dry run: {client.cached} replies already cached; about {client.tokens_in:,} input tokens to send for the question step "
              f"(the answer and judge steps follow once questions exist)")
        return
    result = {
        "model": a.model,
        "judge": judge_model,
        "cases": len(per_case),
        "questions": asked,
        "accuracy": {k: (right[k] / asked if asked else 0.0) for k in arms},
        "perCase": per_case,
        "requests": {"sent": client.sent, "cached": client.cached},
    }
    Path(a.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: round(v, 3) for k, v in result["accuracy"].items()}), f"over {asked} questions in {len(per_case)} cases")


if __name__ == "__main__":
    main()

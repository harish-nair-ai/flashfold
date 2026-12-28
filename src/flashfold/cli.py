"""The ``flashfold`` command.

    flashfold compact history.json --budget 8000 [--out folded.json] [--archive run.archive.gz]
    flashfold compact ~/.claude/projects/x/session.jsonl --budget 8000 --digest
    flashfold recall run.archive.gz --query "parseConfig"      (or --ref m340)
    flashfold store save runs.db my-session history.json
    flashfold store search runs.db "migration error" [--session my-session]
    flashfold store recall runs.db my-session --query "token"
    flashfold store list runs.db
    flashfold mcp                                               (an MCP server for Claude Code)
    flashfold proxy --window 200000                              (fold every request on its way to the API)
    flashfold report                                            (what Claude Code's compaction cost you)

A history is a JSON list of messages (Anthropic, OpenAI chat or Responses
format), a JSON lines file of messages, or a Claude Code transcript (.jsonl).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sqlite3
import sys
from typing import Any, List, Optional, Sequence

from . import __version__
from .archive import load_archive, save_archive
from .claude_code import parse_claude_code
from .compact import PROFILES, compact
from .recall import recall
from .store import Store


def _read_history(path: str) -> List[Any]:
    if path == "-":
        data = sys.stdin.read()
    else:
        with open(path, encoding="utf-8", errors="surrogateescape") as f:
            data = f.read()
    whole: Any = None
    try:
        whole = json.loads(data)
    except ValueError:
        if data.lstrip().startswith("["):
            raise
    if isinstance(whole, dict) and isinstance(whole.get("messages"), list):
        whole = whole["messages"]
    if isinstance(whole, list):
        return whole
    rows = []
    bad = 0
    for line in data.split("\n"):  # not splitlines(): a JSON string may hold other line separators as they are
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                bad += 1
    if bad:
        print(f"flashfold: skipped {bad} line{'' if bad == 1 else 's'} of {path} that {'is' if bad == 1 else 'are'} not valid JSON", file=sys.stderr)
    if any(isinstance(r, dict) and ("sessionId" in r or "parentUuid" in r) and "message" in r for r in rows[:50]):
        return parse_claude_code(data)
    if rows and all(isinstance(r, dict) for r in rows):
        return rows
    raise SystemExit(f"flashfold: could not read messages from {path}")


def _write_file(path: str, data: bytes) -> None:
    """All of the file or none of it: a run that fails leaves what was there."""
    real = os.path.realpath(path)
    if os.path.exists(real) and not os.path.isfile(real):  # /dev/stdout, a pipe
        with open(real, "wb") as f:
            f.write(data)
        return
    part = f"{real}.{os.getpid()}.part"
    try:
        with open(part, "wb") as f:
            f.write(data)
        if os.path.exists(real):
            shutil.copymode(real, part)
        os.replace(part, real)
    except BaseException:
        if os.path.exists(part):
            os.remove(part)
        raise


def _write(text: str, out: Optional[str]) -> None:
    # Half of an emoji cannot be written as UTF-8. As a backslash escape it still reads back from JSON.
    data = text.encode("utf-8", "backslashreplace")
    if out:
        _write_file(out, data)
    else:
        text = data.decode("utf-8")
        sys.stdout.write(text if text.endswith("\n") else text + "\n")


def _cmd_compact(a: argparse.Namespace) -> None:
    history = _read_history(a.history)
    r = compact(history, budget=a.budget, tail_share=a.tail_share, force=a.force, profile=a.profile, format=a.format, _digest_only=a.digest)
    if a.archive:
        data = save_archive(r.archive, gzip=a.archive.endswith(".gz"))
        _write_file(a.archive, data if isinstance(data, bytes) else data.encode("utf-8"))
    if a.digest:
        _write(r.digest or "(the conversation fits the budget; nothing was folded)", a.out)
    else:
        _write(json.dumps(r.messages, ensure_ascii=False, indent=1), a.out)
    if a.stats:
        print(json.dumps(r.stats.to_dict()), file=sys.stderr)


def _request(a: argparse.Namespace) -> dict:
    req: dict = {}
    if a.query:
        req["query"] = a.query
    if a.ref:
        req["ref"] = a.ref
    if a.max_chars:
        req["maxChars"] = a.max_chars
    return req


def _cmd_recall(a: argparse.Namespace) -> None:
    with open(a.archive, "rb") as f:
        archive = load_archive(f.read())
    _write(recall(archive, _request(a)), None)


def _cmd_mcp(a: argparse.Namespace) -> None:
    from pathlib import Path

    from .mcp import Sessions, serve

    serve(sessions=Sessions(root=Path(a.projects).expanduser() if a.projects else None, db=Path(a.db).expanduser() if a.db else None))


def _cmd_proxy(a: argparse.Namespace) -> None:
    from .proxy import serve

    serve(window=int(a.window), upstream=a.upstream, host=a.host, port=a.port,
          recall_tool="" if a.no_recall else a.recall_tool, db=a.db)


def _cmd_report(a: argparse.Namespace) -> None:
    from pathlib import Path

    from .report import build_report, render, to_json

    rep = build_report(Path(a.path).expanduser() if a.path else None)
    print(to_json(rep) if a.json else render(rep))


def _cmd_store(a: argparse.Namespace) -> None:
    with Store(a.db) as s:
        if a.action == "save":
            n = s.save(a.session, _read_history(a.history))
            print(f"saved {n} new messages to {a.session}")
        elif a.action == "search":
            for h in s.search(a.query, session=a.session, limit=a.limit):
                print(f"{h.session}  [{h.ref}] {h.label}: {h.snippet}")
        elif a.action == "recall":
            _write(s.recall(a.session, _request(a)), None)
        elif a.action == "list":
            for i in s.sessions():
                print(f"{i.id}\t{i.format}\t{i.messages} messages")
        elif a.action == "delete":
            print("deleted" if s.delete(a.session) else "no such session")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="flashfold", description="Compact AI agent chat histories by rule, with no model call.")
    ap.add_argument("--version", action="version", version=f"flashfold {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compact", help="compact a history to a token budget")
    c.add_argument("history", help="messages as JSON or JSON lines, a Claude Code transcript, or - for stdin")
    c.add_argument("--budget", type=float, default=8000, help="target size in tokens (default 8000)")
    c.add_argument("--tail-share", type=float, default=0.25, help="share of the budget kept word for word (default 0.25)")
    c.add_argument("--profile", choices=PROFILES, default="flashfold", help="foldback gives output identical to foldback v0.3.1")
    c.add_argument("--format", choices=("anthropic", "openai", "responses"), help="message format (detected if left out)")
    c.add_argument("--force", action="store_true", help="fold even when the history fits")
    c.add_argument("--digest", action="store_true", help="print only the digest text")
    c.add_argument("--archive", help="also save what was cut here (.gz to compress)")
    c.add_argument("--stats", action="store_true", help="print sizes to stderr")
    c.add_argument("--out", help="write the compacted messages here as JSON (default: stdout)")
    c.set_defaults(fn=_cmd_compact)

    r = sub.add_parser("recall", help="read back from a saved archive")
    r.add_argument("archive", help="an archive saved with compact --archive")
    r.add_argument("--query", help="keywords to search for")
    r.add_argument("--ref", help="a ref from the digest, such as t12, m340 or m340.2")
    r.add_argument("--max-chars", type=int, help="the most characters to print")
    r.set_defaults(fn=_cmd_recall)

    s = sub.add_parser("store", help="a SQLite store of archives")
    ss = s.add_subparsers(dest="action", required=True)
    db_help = "the SQLite file (made if missing)"
    x = ss.add_parser("save", help="save a history under a session name")
    x.add_argument("db", help=db_help)
    x.add_argument("session", help="a name for this session")
    x.add_argument("history", help="messages as JSON or JSON lines, a Claude Code transcript, or - for stdin")
    x = ss.add_parser("search", help="search every session (or one)")
    x.add_argument("db", help=db_help)
    x.add_argument("query", help="keywords to search for")
    x.add_argument("--session", help="search this session only")
    x.add_argument("--limit", type=int, default=10, help="the most results to show (default 10)")
    x = ss.add_parser("recall", help="read back from one session")
    x.add_argument("db", help=db_help)
    x.add_argument("session")
    x.add_argument("--query", help="keywords to search for")
    x.add_argument("--ref", help="a ref from the digest, such as t12, m340 or m340.2")
    x.add_argument("--max-chars", type=int, help="the most characters to print")
    x = ss.add_parser("list", help="list the stored sessions")
    x.add_argument("db", help=db_help)
    x = ss.add_parser("delete", help="delete a session")
    x.add_argument("db", help=db_help)
    x.add_argument("session")
    s.set_defaults(fn=_cmd_store)

    m = sub.add_parser("mcp", help="an MCP server that searches and reads your past Claude Code sessions")
    m.add_argument("--projects", help="the Claude Code projects folder (default ~/.claude/projects)")
    m.add_argument("--db", help="where to keep the index (default ~/.cache/flashfold/claude-code.db)")
    m.set_defaults(fn=_cmd_mcp)

    p = sub.add_parser("proxy", help="a local proxy that folds every request on its way to the model API")
    p.add_argument("--window", type=float, default=200_000, help="fold for this many tokens of context (default 200000)")
    p.add_argument("--upstream", default="https://api.anthropic.com", help="where requests go next (default https://api.anthropic.com)")
    p.add_argument("--port", type=int, default=8788, help="port to listen on (default 8788)")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1, this machine only)")
    p.add_argument("--recall-tool", default="mcp__flashfold__recall", help="the recall tool the digest names (default: the flashfold MCP server's)")
    p.add_argument("--no-recall", action="store_true", help="save nothing and leave recall refs out of the digest")
    p.add_argument("--db", help="where folded conversations are saved for recall (default: the flashfold mcp index)")
    p.set_defaults(fn=_cmd_proxy)

    rp = sub.add_parser("report", help="what Claude Code's own compaction cost you, read from your transcripts")
    rp.add_argument("path", nargs="?", help="a transcript or a folder of them (default ~/.claude/projects)")
    rp.add_argument("--json", action="store_true", help="print the numbers as JSON")
    rp.set_defaults(fn=_cmd_report)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    a = build_parser().parse_args(argv)
    for stream in (sys.stdin, sys.stdout, sys.stderr):  # UTF-8 on every system, Windows consoles and pipes too
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="surrogateescape" if stream is sys.stdin else "backslashreplace")
    try:
        a.fn(a)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as e:
        raise SystemExit(f"flashfold: {str(e).removeprefix('flashfold: ')}") from None


if __name__ == "__main__":  # pragma: no cover
    main()

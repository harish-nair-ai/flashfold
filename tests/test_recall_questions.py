"""Questions in plain words: repeats shown once, code names found by their words, up to 12 different blocks."""
import copy
import hashlib
import json
import os
import re
import subprocess
import sys

import pytest

from flashfold import Archive, recall, save_archive
from flashfold.cli import main
from test_budget_and_recall import noisy_archive, prose, top_ref

FORMATS = ("anthropic", "openai")
SHOWN = re.compile(r"^\[(m\d+\.\d+)\] [^\n]* \(\d+ chars\):\n", re.M)
HEADER = re.compile(r'^(\d+) blocks? match "[^\n]*"\. Best (\d+):\n')


def chat(outputs, fmt="anthropic", tool="Bash"):
    """One tool call and its result per output. Returns the archive and the ref of each output."""
    msgs = [{"role": "user", "content": "Please carry on."}]
    for i, text in enumerate(outputs):
        if fmt == "anthropic":
            msgs.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"c{i}", "name": tool, "input": {"command": "make"}}]})
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"c{i}", "content": text}]})
        else:
            call = {"id": f"c{i}", "type": "function", "function": {"name": tool, "arguments": '{"command": "make"}'}}
            msgs.append({"role": "assistant", "content": None, "tool_calls": [call]})
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": text})
    return Archive(format=fmt, messages=msgs), [f"m{2 + 2 * i}.0" for i in range(len(outputs))]


def ask(archive, query, **kw):
    """The reply, its match count and the refs shown, after checking the header against the excerpts."""
    out = recall(archive, {"query": query, **kw})
    head = HEADER.match(out)
    assert head, out[:300]
    refs = SHOWN.findall(out)
    assert int(head.group(2)) == len(refs) == len(set(refs)), out[:300]
    return out, int(head.group(1)), refs


def status(i):
    return f"Nightly status report {i}: ledger import finished, {i * 37} rows copied in {i * 1.7:.2f}s, no warnings."


def run_output(i, failed=False):
    lines = [f"tests/test_{n}.py ........ [{p}%]" for n, p in (("cart", 20), ("ledger", 40), ("login", 60), ("search", 80), ("upload", 100))]
    if failed:
        lines += ["FAILED tests/test_ledger.py::test_rounding - AssertionError: totals differ", f"= 1 failed, {40 + i} passed in {i}.31s ="]
    else:
        lines += [f"= {41 + i} passed in {i}.31s ="]
    return "\n".join(["=== test session starts ===", "collected items", *lines])


# ------------------------------------------------ repeats


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("make,query", [(status, "What did the nightly status report say?"), (run_output, "Which tests passed in the test session?")])
def test_repeats_with_only_numbers_changed_are_shown_once_and_the_latest_wins(fmt, make, query):
    archive, refs = chat([make(i) for i in range(1, 41)], fmt)
    out, count, shown = ask(archive, query)
    assert count == 40
    assert shown == [refs[-1]]
    assert make(40) in out


@pytest.mark.parametrize("fmt", FORMATS)
def test_identical_repeats_leave_room_for_the_different_blocks(fmt):
    other = "The nightly import was slow because the ledger table had no index.\n" + prose(1, 2000)
    answer = "Marco turned the nightly report off for the ledger on Friday."
    archive, refs = chat([other, answer] + [status(7)] * 30, fmt)
    out, count, shown = ask(archive, "Is the nightly ledger status report still on?")
    assert count == 32
    assert set(shown) == {refs[0], refs[1], refs[-1]}
    assert answer in out and other in out  # three excerpts share the room, so the long one fits whole


def test_a_very_long_output_printed_again_is_shown_once():
    body = prose(2, 30_000)
    archive, refs = chat([f"settlement summary, attempt {i}\n{body}" for i in range(1, 11)])
    _, count, shown = ask(archive, "Where is the settlement summary?")
    assert count == 10 and shown == [refs[-1]]


def test_an_older_repeat_that_answers_better_is_the_one_shown():
    archive, refs = chat([status(i) for i in range(1, 41)])
    out, count, shown = ask(archive, "nightly status report 17")
    assert count == 40
    assert shown[0] == refs[16] and status(17) in out


def test_a_failed_run_is_not_taken_for_a_repeat_of_the_passing_ones():
    archive, refs = chat([run_output(i, failed=i == 5) for i in range(1, 31)])
    out, count, shown = ask(archive, "What happened in the test session?")
    assert count == 30
    assert set(shown) == {refs[4], refs[-1]}
    assert "totals differ" in out


DIFFERENT = {
    "one word apart": [f"Deploy approved by {n}." for n in ("Priya", "Marco", "Aiko", "Jonas", "Leila")],
    "same start": [f"Deploy stopped on the gateway: {r}." for r in ("disk quota exceeded", "certificate expired", "image not found", "health check timed out")],
    "very short": ["deploy", "deploy ok", "deploy failed", "no deploy", "deploy?? why"],
    "japanese": ["deploy: 東京の設定を変更しました", "deploy: 証明書の期限が切れています", "deploy: ディスクの空きがありません"],
    "russian": ["deploy: сервер перезапущен", "deploy: сертификат истёк", "deploy: диск переполнен"],
    "hindi": ["deploy: मंजूरी प्रिया ने दी", "deploy: सर्वर बंद है", "deploy: डिस्क भर गई"],
    "long": ["deploy log\n" + prose(20 + i, 9000) for i in range(5)],
}


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("name", DIFFERENT)
def test_different_blocks_are_all_shown(name, fmt):
    archive, refs = chat(DIFFERENT[name], fmt)
    _, count, shown = ask(archive, "deploy")
    assert count == len(refs) and set(shown) == set(refs)


# ------------------------------------------------ code names

QUESTION = "what is the first insurance surcharge rate?"
MENTIONS = [
    "First we call the insurance desk, then the surcharge page is checked and the rate is read out.",
    "The rate team met first. Insurance was on the agenda, and so was the fuel surcharge.",
    "A surcharge came up in the insurance call; the first caller asked about the exchange rate.",
    "Insurance people rate the new form highly. The first draft had no surcharge field.",
    "At first the surcharge looked wrong, but insurance said the rate was old.",
]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    "question,line",
    [
        (QUESTION, "FIRST_INSURANCE_SURCHARGE_RATE = 0.1"),
        (QUESTION, "first_insurance_surcharge_rate: 0.1"),
        (QUESTION, "    SURCHARGE_RATE_V2 = Decimal('0.1')"),
        (QUESTION, "def get_insurance_rate(order): return 0.1"),
        ("What are the insurance surcharge rates?", "INSURANCE_SURCHARGE_RATE = 0.1"),
    ],
)
def test_a_question_finds_the_code_name_made_of_its_words(question, line, fmt):
    code = f"import os\n\n{line}\n\ndef total(order):\n    return order.net"
    archive, refs = chat([code] + MENTIONS, fmt)
    out, count, shown = ask(archive, question)
    assert count == 6
    assert shown[0] == refs[0], out
    assert line in out


def test_a_code_name_deep_in_a_long_file_is_found_and_shown():
    line = "FIRST_INSURANCE_SURCHARGE_RATE = 0.1"
    archive, refs = chat([prose(3, 20_000) + f"\n{line}\n" + prose(4, 20_000)] + MENTIONS)
    out, _, shown = ask(archive, QUESTION)
    assert shown[0] == refs[0] and line in out


@pytest.mark.parametrize(
    "line",
    [
        "INSURANCE_ID = 0.1",
        "surcharge_total = 0.1",
        "first_name, insurance_id = row",  # two names with one word each
        "rate_by_rate = 0.1",  # one word twice
        "corporate_firsthand_log = 0.1",  # rate and first only as parts of other words
        "what_is_the_rate = 0.1",  # the other words are not what the question is about
    ],
)
def test_a_code_name_with_only_one_of_the_words_gets_no_boost(line):
    archive, refs = chat(MENTIONS + [line])
    _, count, shown = ask(archive, QUESTION)
    assert count == 6 and shown[-1] == refs[-1]


# ------------------------------------------------ twelve blocks, inside max_chars


def many(n, size=1500):
    return ["settlement delay noted\n" + prose(100 + i, size) for i in range(n)]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("n,expected", [(3, 3), (8, 8), (10, 10), (12, 12), (25, 12)])
def test_up_to_twelve_different_blocks_are_shown(n, expected, fmt):
    archive, refs = chat(many(n), fmt)
    out, count, shown = ask(archive, "Why was the settlement delayed?")
    assert count == n and len(out) <= 6000
    assert shown == refs[::-1][:expected]  # equally good, so the latest first


@pytest.mark.parametrize("tool", ["Bash", "mcp__claude_in_chrome__read_console_messages"])
@pytest.mark.parametrize("max_chars", [200, 300, 600, 1000, 2500, 6000, 20_000])
def test_the_reply_stays_inside_max_chars_and_every_ref_works(max_chars, tool):
    archive, refs = chat(many(25), tool=tool)
    out, count, shown = ask(archive, "settlement delay", max_chars=max_chars)
    assert len(out) <= max_chars
    assert count == 25 and 1 <= len(shown) <= 12
    parts = SHOWN.split(HEADER.sub("", out))[1:]
    for ref, text in zip(parts[::2], parts[1::2]):
        text = text.strip("\n").strip("…")
        assert text and text in recall(archive, {"ref": ref, "max_chars": 50_000})


def test_the_command_line_search_shows_repeats_once(tmp_path, capsys):
    archive, refs = chat([status(i) for i in range(1, 21)] + many(1))
    path = tmp_path / "a.json"
    path.write_text(save_archive(archive), encoding="utf-8")
    main(["recall", str(path), "--query", "nightly status report"])
    out = capsys.readouterr().out
    assert out.startswith("20 blocks match") and SHOWN.findall(out) == [refs[19]]


# ------------------------------------------------ what must not change


def test_an_exact_phrase_or_name_still_comes_first():
    texts = ["FIRST_INSURANCE_SURCHARGE_RATE = 0.1", "The first insurance surcharge rate is set by law.", "SURCHARGE_RATE = 0.2"]
    archive, refs = chat(texts + MENTIONS)
    for query, i in (("first insurance surcharge rate", 1), ("FIRST_INSURANCE_SURCHARGE_RATE", 0), ("surcharge_rate", 2), ("SURCHARGE_RATE = 0.2", 2)):
        assert ask(archive, query)[2][0] == refs[i], query


def test_an_exact_name_comes_first_among_names_that_differ_by_a_number():
    archive, refs = chat([f"calls apply_rule_{i} once" for i in range(1, 41)])
    for i in (4, 7, 40):
        assert ask(archive, f"apply_rule_{i}")[2][0] == refs[i - 1]


def test_no_match_and_empty_queries_answer_as_before():
    archive, _ = chat(MENTIONS)
    assert recall(archive, {"query": "zebra crossing"}) == 'Nothing in the archive matches "zebra crossing".'
    assert recall(archive, {"query": "?"}) == "Give a search query of at least two characters."
    for query in ("", "  "):
        assert recall(archive, {"query": query}) == "Give a ref from the digest (t12, m340 or m340.2) or a search query."
    assert recall(Archive(format="anthropic", messages=[]), {"query": "rate"}) == 'Nothing in the archive matches "rate".'


def test_one_word_queries_rank_whole_words_first_then_the_latest():
    archive, at = noisy_archive(["The surcharge is agreed.", "Two surcharges were dropped.", "see surcharge_table", "A surcharge applies to Oslo."])
    _, count, shown = ask(archive, "surcharge")
    order = ["A surcharge applies to Oslo.", "The surcharge is agreed.", "Two surcharges were dropped.", "see surcharge_table"]
    assert count == 4 and shown == [f"m{at[t]}.0" for t in order]
    assert top_ref(recall(archive, "surcharge")) == at[order[0]]


def mixed(fmt):
    return chat([status(i) for i in range(1, 15)] + ["FIRST_INSURANCE_SURCHARGE_RATE = 0.1"] + MENTIONS + many(14) + DIFFERENT["japanese"], fmt)[0]


ASKS = [QUESTION, "nightly status report", "settlement delay", "deploy", "証明書の期限", "zzz"]
FROZEN = "95818108fb0efa609f2e2e84"  # the same for both formats


@pytest.mark.parametrize("fmt", FORMATS)
def test_foldback_search_is_frozen(fmt):
    out = [recall(mixed(fmt), {"query": q, "max_chars": n}, profile="foldback") for q in ASKS for n in (500, 6000)]
    assert hashlib.sha256(json.dumps(out).encode()).hexdigest()[:24] == FROZEN


def test_same_input_same_output_in_any_process(tmp_path):
    archive = mixed("anthropic")
    path = tmp_path / "a.json"
    path.write_text(save_archive(archive), encoding="utf-8")
    for query in (QUESTION, "nightly settlement status delay"):
        want = recall(archive, {"query": query})
        assert recall(copy.deepcopy(archive), {"query": query}) == want
        for seed in ("1", "2"):
            env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": os.pathsep.join(sys.path), "PYTHONIOENCODING": "utf-8"}
            r = subprocess.run([sys.executable, "-m", "flashfold", "recall", str(path), "--query", query], capture_output=True, env=env, check=True)
            assert r.stdout.decode("utf-8").replace("\r\n", "\n").rstrip("\n") == want.rstrip("\n")


def test_a_long_run_of_letters_does_not_slow_the_search(tmp_path):
    """Base64 and minified text come as one unbroken run. The search runs in a process that can be stopped."""
    path = tmp_path / "a.json"
    archive, refs = chat(["surcharge rate " + "ab12" * 100_000 + "\nSURCHARGE_RATE = 0.1"])
    path.write_text(save_archive(archive), encoding="utf-8")
    code = f"from flashfold import load_archive, recall; print(recall(load_archive(open({str(path)!r}, encoding='utf-8').read()), {{'query': 'what is the surcharge rate?'}}))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert done.returncode == 0, done.stderr
    assert "SURCHARGE_RATE = 0.1" in done.stdout


def test_the_name_made_of_most_of_the_words_is_the_part_shown():
    best = "FIRST_INSURANCE_SURCHARGE_RATE = 0.1"
    archive, _ = chat([prose(5, 9000) + f"\n{best}\n" + prose(6, 9000) + "\nSURCHARGE_RATE = 0.5\n" + prose(7, 9000)])
    assert best in recall(archive, {"query": QUESTION, "max_chars": 400})

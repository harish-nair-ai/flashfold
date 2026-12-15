"""flashfold's ``profile="foldback"`` must write exactly what foldback writes.

The golden file holds the original TypeScript package's outputs (hashed) for a
seeded generated corpus, made with verify/ts_runner.ts. The corpus is rebuilt
here from the same seed, so the test needs no Node and no network.
"""
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "data" / "foldback_golden_seed5_n10.jsonl.gz"


@pytest.mark.slow
def test_foldback_profile_matches_the_original(tmp_path):
    corpus = tmp_path / "corpus.json"
    out = tmp_path / "py.jsonl"
    ts = tmp_path / "ts.jsonl"
    env = {"PYTHONPATH": str(ROOT / "src")}
    subprocess.run([sys.executable, str(ROOT / "verify" / "gen_corpus.py"), "--cases", "10", "--seed", "5", "--out", str(corpus)], check=True)
    subprocess.run([sys.executable, str(ROOT / "verify" / "py_runner.py"), str(corpus), str(out)], check=True, env=env)
    ts.write_bytes(gzip.decompress(GOLDEN.read_bytes()))
    r = subprocess.run([sys.executable, str(ROOT / "verify" / "compare.py"), str(ts), str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
    assert "with differences: 0" in r.stdout

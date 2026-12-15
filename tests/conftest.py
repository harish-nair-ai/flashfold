import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "src", ROOT / "verify"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def agent_history(turns: int = 40, seed: int = 0, filler: int = 400):
    """A coding-agent conversation in Anthropic format: asks, tool calls, results, answers."""
    rng = random.Random(seed)
    files = ["src/app/server.py", "src/app/models.py", "tests/test_server.py", "README.md", "docs/setup.md"]
    names = ["parseConfig", "load_settings", "UserRepository", "MAX_RETRIES", "handleRequest", "build_index"]
    out = [{"role": "system", "content": "You are a coding agent."}]
    for t in range(turns):
        f = rng.choice(files)
        n = rng.choice(names)
        out.append({"role": "user", "content": f"Turn {t}: please fix {n} in {f}, and keep the tests green."})
        out.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": f"Looking at {f} for {n}."},
                    {"type": "tool_use", "id": f"call{t}", "name": "Read", "input": {"file_path": "/repo/" + f}},
                ],
            }
        )
        body = "\n".join(f"{i:4d}  def {rng.choice(names)}_{i}(x): return x  # {'pad ' * 8}" for i in range(filler // 40))
        out.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"call{t}", "content": body}]})
        out.append({"role": "assistant", "content": f"Fixed {n} in {f}. Ran pytest: 12 passed."})
    return out

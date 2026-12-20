"""flashfold: compaction of AI agent chat histories by rule, with no model call.

Inspired by foldback by parratt-labs (MIT,
https://github.com/parratt-labs/foldback). Its foldback-compatible profile writes
the same digest as foldback on the same input. flashfold adds a SQLite store for recall, LangChain and OpenAI
Agents SDK middleware, a command line tool and a public benchmark.
"""

from .archive import load_archive, save_archive
from .brief import rebrief
from .claude_code import from_claude_code, parse_claude_code, read_claude_code
from .compact import compact
from .fold import FoldCache, fold
from .normalize import default_human_text, detect_format
from .recall import DESCRIPTION as RECALL_DESCRIPTION
from .recall import SCHEMA as RECALL_SCHEMA
from .recall import recall, recall_tool
from .store import Hit, SessionInfo, Store
from .render import DEFAULT_WEIGHTS
from .tokens import chars_per_token, estimate_fold_tokens, estimate_tokens, tiktoken_counter
from .types import Archive, CompactResult, CompactStats, FoldResult

__version__ = "0.1.3"

__all__ = [
    "Hit",
    "SessionInfo",
    "Store",
    "Archive",
    "CompactResult",
    "CompactStats",
    "DEFAULT_WEIGHTS",
    "FoldCache",
    "FoldResult",
    "RECALL_DESCRIPTION",
    "RECALL_SCHEMA",
    "chars_per_token",
    "compact",
    "default_human_text",
    "detect_format",
    "estimate_fold_tokens",
    "estimate_tokens",
    "fold",
    "from_claude_code",
    "load_archive",
    "parse_claude_code",
    "read_claude_code",
    "rebrief",
    "recall",
    "recall_tool",
    "save_archive",
    "tiktoken_counter",
]

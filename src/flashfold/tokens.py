"""Token counters."""

from __future__ import annotations

import math
from typing import Callable, Optional

TokenCounter = Callable[[str], int]


def estimate_tokens(text: str) -> int:
    """The default counter of ``compact`` and ``rebrief``: one token per four characters."""
    return math.ceil(len(text) / 4)


def estimate_fold_tokens(text: str) -> int:
    """``fold``'s default counter: one token per three characters, on the safe side for code and JSON."""
    return math.ceil(len(text) / 3)


def tiktoken_counter(model_or_encoding: str = "o200k_base") -> TokenCounter:
    """A counter backed by ``tiktoken`` (``pip install flashfold[tiktoken]``).

    Pass a model name (``"gpt-4o"``) or an encoding name (``"cl100k_base"``).
    Special-token text in the conversation is counted as plain text.
    """
    try:
        import tiktoken
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("tiktoken_counter needs tiktoken: pip install 'flashfold[tiktoken]'") from e
    try:
        enc = tiktoken.encoding_for_model(model_or_encoding)
    except KeyError:
        enc = tiktoken.get_encoding(model_or_encoding)

    def count(text: str) -> int:
        return len(enc.encode(text, disallowed_special=()))

    count.__name__ = f"tiktoken_{enc.name}"
    return count


def chars_per_token(ratio: float) -> TokenCounter:
    """A counter of ``ceil(len(text) / ratio)``, for a model whose ratio you measured."""
    if ratio <= 0:
        raise ValueError("ratio must be positive")

    def count(text: str) -> int:
        return math.ceil(len(text) / ratio)

    return count


def resolve_counter(c: Optional[TokenCounter], default: TokenCounter) -> TokenCounter:
    return default if c is None else c

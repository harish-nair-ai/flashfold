"""Asking many times whether one long text contains a short one."""

from __future__ import annotations

import re

_WORDS = re.compile(r"\w+")


class Finder:
    """``t in Finder(text)`` gives the same answer as ``t in text``, much faster over many questions.

    A name made of word characters can only sit inside one word of the text, so
    it is looked up in the text's distinct words. Anything else is looked for in
    the whole text, but only once its longest word was found there.
    """

    __slots__ = ("text", "words")

    def __init__(self, text: str) -> None:
        self.text = text
        self.words = "\n".join(dict.fromkeys(_WORDS.findall(text)))

    def __contains__(self, t: str) -> bool:
        parts = _WORDS.findall(t)
        if not parts:
            return t in self.text
        longest = max(parts, key=len)
        if longest not in self.words:
            return False
        return longest == t or t in self.text

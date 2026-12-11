"""Dependency-free tokenizer for Korean BM25.

Whitespace tokenization performs poorly on Korean because particles are attached to
nouns ("삼성전자의", "삼성전자는"). We emit the raw token plus character bi-grams of
Hangul tokens so that "삼성전자의" and "삼성전자는" share most of their terms.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[가-힣]+|[a-zA-Z]+|\d+")


def tokenize_ko(text: str, ngram: int = 2) -> list[str]:
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        if "가" <= tok[0] <= "힣" and len(tok) > ngram:
            tokens.extend(tok[i : i + ngram] for i in range(len(tok) - ngram + 1))
    return tokens

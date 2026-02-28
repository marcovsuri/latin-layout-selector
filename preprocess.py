"""Corpus preprocessing helpers."""

from __future__ import annotations

import string
from pathlib import Path


def load_corpus_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")
    return path.read_text(encoding="utf-8")


def _letters_only(word: str) -> str:
    return "".join(ch for ch in word if ch.isalpha())


def tokenize_text(text: str, split_que: bool) -> list[str]:
    tokens: list[str] = []
    cleaned = text.lower().translate(
        str.maketrans({c: " " for c in string.punctuation}))
    for raw in cleaned.split():
        token = _letters_only(raw)
        if not token:
            continue
        if split_que and token.endswith("que") and token != "que":
            stem = token[:-3]
            if len(stem) >= 2:
                tokens.append(stem)
                tokens.append("que")
            else:
                tokens.append(token)
        else:
            tokens.append(token)
    return tokens


def repeat_token_stream(token_stream: list[str], repeat_corpus: int) -> list[str]:
    return token_stream * max(int(repeat_corpus), 1)


def build_token_counts(token_stream: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in token_stream:
        counts[token] = counts.get(token, 0) + 1
    return counts


def build_prefix_counts(token_counts: dict[str, int], min_len: int = 2, max_len: int = 4) -> dict[str, int]:
    prefix_counts: dict[str, int] = {}
    for token, count in token_counts.items():
        upper = min(max_len, len(token))
        for size in range(min_len, upper + 1):
            prefix = token[:size]
            prefix_counts[prefix] = prefix_counts.get(prefix, 0) + count
    return prefix_counts


def build_prefix_unique_key_counts(token_counts: dict[str, int], min_len: int = 2, max_len: int = 4) -> dict[str, int]:
    prefix_unique_counts: dict[str, int] = {}
    for token in token_counts:
        upper = min(max_len, len(token))
        for size in range(min_len, upper + 1):
            prefix = token[:size]
            prefix_unique_counts[prefix] = prefix_unique_counts.get(
                prefix, 0) + 1
    return prefix_unique_counts

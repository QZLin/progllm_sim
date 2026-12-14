"""Explainable string, token, and corpus character TF-IDF similarity."""

from __future__ import annotations

import math
import re
from collections import Counter
from difflib import SequenceMatcher


def tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))


def ngrams(text: str) -> Counter:
    text = " ".join(text.casefold().split())
    return Counter(text[i : i + n] for n in (2, 3, 4) for i in range(max(0, len(text) - n + 1)))


class Similarity:
    def __init__(self, corpus: list[str]):
        documents = [set(ngrams(x)) for x in corpus]
        self.count = len(documents)
        self.df = Counter(term for doc in documents for term in doc)

    def score(self, text: str, target: str) -> dict[str, float]:
        a, b = tokens(text), tokens(target)
        token = len(a & b) / len(a | b) if a or b else 1.0
        left, right = ngrams(text), ngrams(target)
        terms = set(left) | set(right)
        idf = {t: math.log((1 + self.count) / (1 + self.df[t])) + 1 for t in terms}
        left_vector = {t: (1 + math.log(c)) * idf[t] for t, c in left.items()}
        right_vector = {t: (1 + math.log(c)) * idf[t] for t, c in right.items()}
        denom = math.sqrt(
            sum(v * v for v in left_vector.values()) * sum(v * v for v in right_vector.values())
        )
        cosine = (
            sum(v * right_vector.get(t, 0) for t, v in left_vector.items()) / denom
            if denom
            else float(text.casefold() == target.casefold())
        )
        string = SequenceMatcher(None, text.casefold(), target.casefold(), autojunk=False).ratio()
        return {
            "string": round(string, 6),
            "tokens": round(token, 6),
            "ngram_tfidf": round(cosine, 6),
            "combined": round(0.4 * string + 0.25 * token + 0.35 * cosine, 6),
        }

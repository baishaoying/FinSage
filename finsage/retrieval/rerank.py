"""重排序：面向财报问答的规则精排（关键词覆盖 + 表格优先 + 数值命中）。

LLM 不可用时也能给出稳定排序；如需语义精排可在此接入 BGE-Reranker。
"""
from __future__ import annotations

import re

from ..models import RetrievedItem
from .bm25 import tokenize


def _matched_terms(query: str, text: str) -> float:
    q = set(tokenize(query))
    t = set(tokenize(text))
    return len(q & t) / len(q) if q else 0.0


def _has_number(text: str) -> bool:
    return bool(re.search(r"\d", text))


def rerank(query: str, items: list[RetrievedItem], top_k: int = 8) -> list[RetrievedItem]:
    """对 RRF 结果精排，表格块与含数字块适度加权。"""
    q_has_number = _has_number(query)
    for item in items:
        ch = item.chunk
        cov = _matched_terms(query, ch.text)
        score = 0.55 * (item.rrf_score / (item.rrf_score + 0.02)) + 0.45 * cov
        if ch.kind == "table":
            score += 0.08
        if q_has_number and _has_number(ch.text):
            score += 0.05
        item.rerank_score = round(score, 6)
    items.sort(key=lambda x: x.rerank_score, reverse=True)
    return items[:top_k]

"""重排序：规则精排（默认，零依赖）或本地 BGE-Reranker（语义精排）。

RERANKER：
- rule : 关键词覆盖 + 表格优先 + 数值命中的规则打分
- bge  : 本地 BGE-Reranker（默认 BAAI/bge-reranker-base，需安装 [local] 依赖）
- none : 不做精排，直接截断
"""
from __future__ import annotations

import re
import threading

from ..config import settings
from ..models import RetrievedItem
from .bm25 import tokenize

_RERANKER_CACHE: dict[str, tuple] = {}
_RERANKER_LOCK = threading.Lock()


def _matched_terms(query: str, text: str) -> float:
    q = set(tokenize(query))
    t = set(tokenize(text))
    return len(q & t) / len(q) if q else 0.0


def _has_number(text: str) -> bool:
    return bool(re.search(r"\d", text))


def _rule_rerank(query: str, items: list[RetrievedItem], top_k: int) -> list[RetrievedItem]:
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


def _load_bge_reranker(model_name: str):
    if model_name in _RERANKER_CACHE:
        return _RERANKER_CACHE[model_name]
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - 取决于本地依赖
        raise RuntimeError(
            "RERANKER=bge 需要本地依赖：pip install -e '.[local]'（transformers + torch）"
        ) from exc
    with _RERANKER_LOCK:
        if model_name not in _RERANKER_CACHE:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name)
            model.eval()
            _RERANKER_CACHE[model_name] = (tokenizer, model)
    return _RERANKER_CACHE[model_name]


def _bge_rerank(query: str, items: list[RetrievedItem], top_k: int) -> list[RetrievedItem]:
    tokenizer, model = _load_bge_reranker(settings.bge_reranker_model)
    import torch

    pairs = [(query, it.chunk.text[:512]) for it in items]
    enc = tokenizer(pairs, padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits.view(-1)
    scores = torch.sigmoid(logits).cpu().tolist()
    for item, score in zip(items, scores):
        item.rerank_score = round(float(score), 6)
    items.sort(key=lambda x: x.rerank_score, reverse=True)
    return items[:top_k]


def rerank(query: str, items: list[RetrievedItem], top_k: int = 8, backend: str | None = None) -> list[RetrievedItem]:
    """对候选结果精排并截断 top_k。"""
    if not items:
        return []
    name = (backend or settings.reranker or "rule").lower()
    if name == "none":
        return items[:top_k]
    if name == "rule":
        return _rule_rerank(query, items, top_k)
    if name == "bge":
        return _bge_rerank(query, items, top_k)
    raise ValueError(f"未知 RERANKER: {backend!r}（可选 rule/bge/none）")

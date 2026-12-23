"""RRF（Reciprocal Rank Fusion）倒数排序融合，合并多路召回结果。"""
from __future__ import annotations

from collections import defaultdict

from ..config import settings
from ..models import Chunk, RetrievedItem


def rrf_fuse(
    ranked_lists: dict[str, list[tuple[Chunk, float]]],
    k: int | None = None,
) -> list[RetrievedItem]:
    """对多路有序召回结果做 RRF 融合。

    ranked_lists: {"bm25": [...], "vector": [...]}，每个列表按分数降序。
    score(d) = Σ 1 / (k + rank(d))，rank 从 1 开始。
    """
    k = k if k is not None else settings.rrf_k
    acc: dict[str, RetrievedItem] = {}
    score_acc: dict[str, float] = defaultdict(float)
    for channel, rlist in ranked_lists.items():
        for rank, (chunk, sc) in enumerate(rlist, start=1):
            if chunk.chunk_id not in acc:
                acc[chunk.chunk_id] = RetrievedItem(chunk=chunk)
            item = acc[chunk.chunk_id]
            if channel == "bm25":
                item.bm25_score = max(item.bm25_score, sc)
            elif channel == "vector":
                item.vector_score = max(item.vector_score, sc)
            score_acc[chunk.chunk_id] += 1.0 / (k + rank)
    for cid, item in acc.items():
        item.rrf_score = score_acc[cid]
    return sorted(acc.values(), key=lambda x: x.rrf_score, reverse=True)

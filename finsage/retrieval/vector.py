"""可插拔向量检索：默认零依赖哈希向量，配置 API Key 后自动切换 OpenAI 兼容嵌入。"""
from __future__ import annotations

import hashlib
import math
import re

from ..config import settings
from ..models import Chunk
from .bm25 import tokenize

_DIM = 256


def hash_embed(text: str, dim: int = _DIM) -> list[float]:
    """确定性哈希向量（字符 n-gram 投影），无需模型即可跑通向量通道。"""
    vec = [0.0] * dim
    for tok in tokenize(text):
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h >> 8) & 1 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class VectorIndex:
    def __init__(self, embed_fn=None):
        self.embed_fn = embed_fn or self._default_embed
        self.chunks: list[Chunk] = []

    @staticmethod
    def _default_embed(texts: list[str]) -> list[list[float]]:
        if not settings.llm_enabled:
            return [hash_embed(t) for t in texts]
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_api_base)
            resp = client.embeddings.create(model=settings.embedding_model, input=texts)
            vecs = [d.embedding for d in resp.data]
            return [VectorIndex._normalize(v) for v in vecs]
        except Exception:
            return [hash_embed(t) for t in texts]

    @staticmethod
    def _normalize(v: list[float]) -> list[float]:
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def build(self, chunks: list[Chunk]) -> "VectorIndex":
        self.chunks = list(chunks)
        if not chunks:
            return self
        vecs = self.embed_fn([c.text for c in chunks])
        for ch, v in zip(self.chunks, vecs):
            ch.vector = v
        return self

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        qv = self.embed_fn([query])[0]
        scored = [(_cosine(qv, ch.vector), ch) for ch in self.chunks]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(ch, s) for s, ch in scored[:top_k] if s > 0]

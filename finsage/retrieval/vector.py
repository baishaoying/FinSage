"""可插拔向量检索。

后端（EMBEDDING_BACKEND）：
- hash : 零依赖 256 维哈希向量（字符 n-gram 投影），clone 下来即可跑通
- bge  : 本地中文语义模型（默认 BAAI/bge-small-zh-v1.5，需安装 [local] 依赖）
- api  : OpenAI 兼容 embedding 接口（配置 OPENAI_API_KEY 后可用）
- auto : 有 Key 走 api，否则走 hash
"""
from __future__ import annotations

import hashlib
import math
import threading

from ..config import settings
from ..models import Chunk
from .bm25 import tokenize

_DIM = 256

_MODEL_CACHE: dict[str, tuple] = {}
_MODEL_LOCK = threading.Lock()
# 词项 → (投影维度, 符号) 的记忆化缓存：同一词项在 1.7 万切片里反复出现，
# 缓存后冷启动构建哈希向量无需对每个词重复做 md5
_TOKEN_PROJ: dict[str, tuple[int, float]] = {}
_TOKEN_PROJ_LOCK = threading.Lock()
_TOKEN_PROJ_MAX = 500_000


def _token_projection(tok: str, dim: int) -> tuple[int, float]:
    if dim == _DIM:
        hit = _TOKEN_PROJ.get(tok)
        if hit is not None:
            return hit
    h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
    proj = (h % dim, 1.0 if (h >> 8) & 1 else -1.0)
    if dim == _DIM and len(_TOKEN_PROJ) < _TOKEN_PROJ_MAX:
        with _TOKEN_PROJ_LOCK:
            _TOKEN_PROJ.setdefault(tok, proj)
    return proj


def hash_embed(text: str, dim: int = _DIM) -> list[float]:
    """确定性哈希向量（字符 n-gram 投影），无需模型即可跑通向量通道。"""
    vec = [0.0] * dim
    for tok in tokenize(text):
        idx, sign = _token_projection(tok, dim)
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _normalize(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def _load_bge(model_name: str):
    """延迟加载本地 BGE 模型（transformers + torch）。"""
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - 取决于本地依赖
        raise RuntimeError(
            "EMBEDDING_BACKEND=bge 需要本地依赖：pip install -e '.[local]'（transformers + torch）"
        ) from exc
    with _MODEL_LOCK:
        if model_name not in _MODEL_CACHE:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            model.eval()
            _MODEL_CACHE[model_name] = (tokenizer, model)
    return _MODEL_CACHE[model_name]


class BgeEmbedder:
    """本地 BGE 中文向量：mean pooling + L2 归一化。"""

    def __init__(self, model_name: str | None = None, batch_size: int = 32):
        self.model_name = model_name or settings.bge_embedding_model
        self.batch_size = batch_size

    def __call__(self, texts: list[str]) -> list[list[float]]:
        tokenizer, model = _load_bge(self.model_name)
        import torch

        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            with torch.no_grad():
                hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            out.extend(pooled.cpu().tolist())
        return out


class ApiEmbedder:
    """OpenAI 兼容 embedding 接口；调用失败时回退哈希向量，保证流程不中断。"""

    def __init__(self):
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
        return self._client

    def __call__(self, texts: list[str]) -> list[list[float]]:
        try:
            client = self._get_client()
            resp = client.embeddings.create(model=settings.embedding_model, input=texts)
            return [_normalize(d.embedding) for d in resp.data]
        except Exception:
            return [hash_embed(t) for t in texts]


def make_embedder(backend: str | None = None):
    """按后端名返回嵌入函数：texts -> vectors。"""
    name = (backend or settings.embedding_backend or "auto").lower()
    if name == "auto":
        name = "api" if settings.llm_enabled else "hash"
    if name == "hash":
        return lambda texts: [hash_embed(t) for t in texts]
    if name == "bge":
        return BgeEmbedder(settings.bge_embedding_model)
    if name == "api":
        return ApiEmbedder()
    raise ValueError(f"未知 EMBEDDING_BACKEND: {backend!r}（可选 auto/hash/bge/api）")


class VectorIndex:
    def __init__(self, embed_fn=None, backend: str | None = None):
        self.embed_fn = embed_fn or make_embedder(backend)
        self.chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> "VectorIndex":
        self.chunks = list(chunks)
        if not chunks:
            return self
        vecs = self.embed_fn([c.text for c in chunks])
        for ch, v in zip(self.chunks, vecs):
            ch.vector = v
        return self

    def search(self, query: str, top_k: int = 10, source: str | None = None) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        qv = self.embed_fn([query])[0]
        scored = [
            (_cosine(qv, ch.vector), ch)
            for ch in self.chunks
            if source is None or ch.source == source
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(ch, s) for s, ch in scored[:top_k] if s > 0]

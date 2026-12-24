"""纯 Python BM25 稀疏检索，中文采用字符 bigram + 词元混合分词。"""
from __future__ import annotations

import math
import re
from collections import Counter

from ..models import Chunk

_STOP = set("的了和与及在是为对中将并或等把被从到按以于其这那一个不含")


def tokenize(text: str) -> list[str]:
    """中文字符 bigram + 连续数字/英文词，零依赖且对财报术语友好。"""
    s = text.lower()
    tokens: list[str] = []
    for m in re.finditer(r"[a-z0-9._%]+|[\u4e00-\u9fff]+", s):
        seg = m.group(0)
        if re.match(r"[a-z0-9]", seg):
            tokens.append(seg)
        else:
            # 中文：单字 + bigram，过滤停用字
            chars = [c for c in seg if c not in _STOP]
            tokens.extend(chars)
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []
        self.doc_tf: list[Counter] = []
        self.doc_len: list[int] = []
        self.df: Counter = Counter()
        self.avg_len: float = 0.0

    def build(self, chunks: list[Chunk]) -> "BM25Index":
        self.chunks = list(chunks)
        self.doc_tf, self.doc_len, self.df = [], [], Counter()
        for ch in self.chunks:
            tf = Counter(tokenize(ch.text))
            self.doc_tf.append(tf)
            self.doc_len.append(sum(tf.values()))
            for term in tf:
                self.df[term] += 1
        n = len(self.chunks)
        self.avg_len = sum(self.doc_len) / n if n else 0.0
        return self

    def search(self, query: str, top_k: int = 10, source: str | None = None) -> list[tuple[Chunk, float]]:
        """检索 top_k；source 不为空时只在该来源文档内检索（多文档语料的来源过滤）。"""
        if not self.chunks:
            return []
        q_terms = tokenize(query)
        n = len(self.chunks)
        scores: list[float] = []
        for i in range(n):
            if source is not None and self.chunks[i].source != source:
                scores.append(0.0)
                continue
            tf = self.doc_tf[i]
            dl = self.doc_len[i]
            score = 0.0
            for t in q_terms:
                if t not in tf:
                    continue
                idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                denom = tf[t] + self.k1 * (1 - self.b + self.b * dl / (self.avg_len or 1))
                score += idf * (tf[t] * (self.k1 + 1)) / denom
            scores.append(score)
        ranked = sorted(range(n), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self.chunks[i], scores[i]) for i in ranked if scores[i] > 0]

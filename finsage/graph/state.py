"""两张工作流的状态定义。"""
from __future__ import annotations

from typing import Any, TypedDict

from ..models import Answer, Chunk, RetrievedItem


class ImportState(TypedDict, total=False):
    file_path: str
    source: str
    chunks: list[Chunk]
    n_chunks: int
    error: str


class QueryState(TypedDict, total=False):
    question: str
    chunks: list[Chunk]
    bm25_hits: list[tuple[Chunk, float]]
    vector_hits: list[tuple[Chunk, float]]
    retrieved: list[RetrievedItem]
    calculation: str
    answer: Answer
    error: str

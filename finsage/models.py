"""核心数据结构：引用、表格、切片、问答、评测结果。"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Citation:
    """引用溯源坐标：可定位到 文件 / 页码 / 表名 / 行列。"""

    source: str                 # 文件名或公告标题
    page: int | None = None     # PDF 页码（从 1 开始）
    table_name: str | None = None
    row: int | None = None
    col: str | None = None
    snippet: str = ""           # 原文片段，便于人工核对

    def format(self) -> str:
        parts = [self.source]
        if self.page is not None:
            parts.append(f"第{self.page}页")
        if self.table_name:
            parts.append(f"表《{self.table_name}》")
        if self.row is not None and self.col:
            parts.append(f"{self.col}列第{self.row}行")
        elif self.col:
            parts.append(f"{self.col}列")
        return " · ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TableBlock:
    """结构化表格：表头 + 行数据 + 每个单元格的引用坐标。"""

    name: str
    source: str
    page: int | None = None
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    unit: str = ""              # 单位，如「元」「万元」
    section: str = ""           # 所在小节标题（如「按中国企业会计准则编制的主要财务数据」）

    def get_cell(self, row_idx: int, col_name: str) -> str | None:
        if col_name not in self.headers:
            return None
        c = self.headers.index(col_name)
        if 0 <= row_idx < len(self.rows) and c < len(self.rows[row_idx]):
            return self.rows[row_idx][c]
        return None

    def citation_for(self, row_idx: int, col_name: str, snippet: str = "") -> Citation:
        return Citation(
            source=self.source,
            page=self.page,
            table_name=self.name,
            row=row_idx + 1,
            col=col_name,
            snippet=snippet or (self.get_cell(row_idx, col_name) or ""),
        )


@dataclass
class Chunk:
    """检索单元：文本块或表格块，携带引用元数据。"""

    chunk_id: str
    text: str
    source: str
    page: int | None = None
    table_name: str | None = None
    kind: str = "text"          # text | table
    meta: dict[str, Any] = field(default_factory=dict)
    vector: list[float] = field(default_factory=list)

    @property
    def citation(self) -> Citation:
        return Citation(source=self.source, page=self.page, table_name=self.table_name, snippet=self.text[:120])

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("vector", None)   # 索引序列化时按需另存
        return d


@dataclass
class RetrievedItem:
    """召回结果：切片 + 各路分数 + 融合分。"""

    chunk: Chunk
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0

    @property
    def final_score(self) -> float:
        return self.rerank_score or self.rrf_score


@dataclass
class Answer:
    """最终答案：文本 + 结构化答案值 + 计算过程 + 引用列表。"""

    text: str
    citations: list[Citation] = field(default_factory=list)
    calculations: list[str] = field(default_factory=list)
    mode: str = "extractive"    # extractive | llm | abstain
    answer_value: float | None = None   # 数值/计算题的精确答案值（比率类为小数，如 25% -> 0.25）
    answer_unit: str = ""               # 答案单位：% / 元 / 元/股 ...

    @property
    def abstained(self) -> bool:
        return self.mode == "abstain"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "citations": [c.to_dict() for c in self.citations],
            "calculations": self.calculations,
            "mode": self.mode,
            "answer_value": self.answer_value,
            "answer_unit": self.answer_unit,
        }


@dataclass
class QAGold:
    """评测集单条标准答案。"""

    id: str
    question: str
    answer: str                 # 标准答案文本（含数字）
    answer_value: float | None = None   # 若为核心数值题，给出可比对的数字
    unit: str = ""
    citations: list[dict[str, Any]] = field(default_factory=list)
    category: str = "numeric"   # numeric（查表）| calc（计算）| factual（事实）| unanswerable（拒答）
    tolerance: float = 0.01     # 数值相对误差容忍度
    aliases: list[str] = field(default_factory=list)   # 事实题可接受的等价答案
    meta: dict[str, Any] = field(default_factory=dict)  # 题目元信息（kind/source/year/metric 等）

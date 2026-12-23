"""引用溯源：把答案中的数值回溯到「文件 / 页码 / 表名 / 行列」。

这是金融问答的核心：答案里每个关键数字都必须能指出处，否则视为不可信。
"""
from __future__ import annotations

import re

from ..models import Chunk, Citation, RetrievedItem
from ..numeric.parser import parse_number


def extract_numeric_values(text: str) -> list[float]:
    """抽取答案文本中的数值（保留一定精度用于匹配）。"""
    out: list[float] = []
    for m in re.finditer(r"[+-]?\d[\d,]*(?:\.\d+)?%?", text):
        v = parse_number(m.group(0))
        if v is not None:
            out.append(v)
    return out


def locate_citations(
    answer_text: str,
    items: list[RetrievedItem],
    tol: float = 1e-6,
) -> list[Citation]:
    """在召回切片中查找答案数字对应的原始出处。

    优先匹配表格单元格（可精确到行列），其次回退到切片级引用。
    """
    answer_nums = extract_numeric_values(answer_text)
    citations: list[Citation] = []
    seen: set[tuple] = set()

    for item in items:
        ch: Chunk = item.chunk
        if ch.kind == "table":
            # 从表格文本里还原行列，定位命中的单元格
            lines = ch.text.splitlines()[1:]  # 跳过标题行
            if not lines:
                continue
            headers = [h.strip() for h in lines[0].split("|")]
            for r_i, line in enumerate(lines[1:], start=1):
                cells = [c.strip() for c in line.split("|")]
                for c_i, cell in enumerate(cells):
                    val = parse_number(cell)
                    if val is None:
                        continue
                    if any(_close(val, a, tol) for a in answer_nums):
                        col = headers[c_i] if c_i < len(headers) else f"列{c_i+1}"
                        cit = Citation(
                            source=ch.source,
                            page=ch.page,
                            table_name=ch.table_name,
                            row=r_i,
                            col=col,
                            snippet=cell,
                        )
                        key = (cit.source, cit.page, cit.table_name, cit.row, cit.col)
                        if key not in seen:
                            seen.add(key)
                            citations.append(cit)
        else:
            if any(_close(val, a, tol) for val in extract_numeric_values(ch.text) for a in answer_nums):
                cit = ch.citation
                key = (cit.source, cit.page, cit.table_name, "text")
                if key not in seen:
                    seen.add(key)
                    citations.append(cit)

    # 若答案无数字或只涉及文字事实，回退到 top-1 召回出处
    if not citations and items:
        citations.append(items[0].chunk.citation)
    return citations[:8]


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= max(tol, abs(b) * tol)

"""表格结构化：单位识别、行标签定位、表格转检索文本。"""
from __future__ import annotations

import re

from ..models import TableBlock
from ..numeric.parser import parse_number

_UNIT_HINTS = [
    ("亿元", "亿元"), ("万元", "万元"), ("元", "元"),
    ("百万", "百万"), ("千元", "千元"), ("%", "%"),
]


def detect_unit(text: str) -> str:
    """从标题或表头中识别金额单位。"""
    for kw, unit in _UNIT_HINTS:
        if kw in text:
            return unit
    return ""


def structure_table(table: TableBlock, title_hint: str = "") -> TableBlock:
    """规范化表头、补充单位信息。"""
    hint = title_hint or table.name
    table.unit = detect_unit(" ".join(table.headers) + " " + hint)
    table.headers = [re.sub(r"\s+", "", h) for h in table.headers]
    return table


def find_row_by_label(table: TableBlock, label: str) -> int | None:
    """在首列（项目名列）中模糊匹配行标签，返回行下标。"""
    key = label.replace(" ", "")
    for idx, row in enumerate(table.rows):
        if not row:
            continue
        first = row[0].replace(" ", "")
        if key == first or key in first:
            return idx
    return None


def find_column_by_header(table: TableBlock, header: str) -> str | None:
    """按表头模糊匹配列名。"""
    key = header.replace(" ", "")
    for h in table.headers:
        if key == h or key in h:
            return h
    return None


def table_to_text(table: TableBlock) -> str:
    """把表格转为适合检索与 LLM 阅读的文本（含单位与行标签）。"""
    lines = [f"[{table.name}] 单位：{table.unit or '未标注'}"]
    lines.append(" | ".join(table.headers))
    for row in table.rows:
        lines.append(" | ".join(row))
    return "\n".join(lines)


def numeric_cells(table: TableBlock) -> list[tuple[int, str, float]]:
    """列出所有可解析为数值的单元格：(行下标, 列名, 数值)。"""
    out: list[tuple[int, str, float]] = []
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row):
            if c_idx >= len(table.headers):
                continue
            val = parse_number(cell)
            if val is not None:
                out.append((r_idx, table.headers[c_idx], val))
    return out

"""表格结构化：单位识别、行标签定位、表格转检索文本。"""
from __future__ import annotations

import re

from ..models import TableBlock
from ..numeric.parser import parse_number

_UNIT_HINTS = [
    ("百万元", "百万元"), ("千万元", "千万元"), ("十亿元", "十亿元"),
    ("亿元", "亿元"), ("万元", "万元"), ("千元", "千元"),
    ("百万", "百万"), ("元", "元"), ("万", "万"), ("%", "%"),
]
_UNIT_EXPLICIT = re.compile(r"单位\s*[：:]\s*([^\s，,。；;（(]+)")
# 金额单位说明的其他常见写法：「单位为人民币百万元」「（除另有标明外，人民币百万元）」
_UNIT_STATEMENT_RES = (
    re.compile(r"单位\s*[：:]\s*([^\s，,。；;（(]+)"),
    re.compile(r"单位(?:为|是)?\s*(?:人民币)?\s*(百万元|千万元|十亿元|亿元|万元|千元|元)"),
    re.compile(
        r"[（(][^（）()]{0,16}?(?:人民币|单位|除|金额)[^（）()]{0,12}?"
        r"(百万元|千万元|十亿元|亿元|万元|千元|元)[^（）()]{0,16}[)）]"
    ),
)
# 增减/同比/占比类表头里的「%」不是金额单位，识别单位时先剔除
_CHANGE_HEADER_RE = re.compile(r"(增减|同比|变动|变化|增长|下降|比例|占比|收益率|百分|百分点|\bpp\b)")


def detect_unit(text: str) -> str:
    """从标题或表头中识别金额单位（优先「单位：X」显式说明，长单位优先）。"""
    text = text or ""
    m = _UNIT_EXPLICIT.search(text)
    if m:
        token = m.group(1)
        for kw, unit in _UNIT_HINTS:
            if kw in token:
                return unit
        return ""
    for kw, unit in _UNIT_HINTS:
        if kw in text:
            return unit
    return ""


def _explicit_unit(text: str) -> str | None:
    """解析「单位：千元」这类显式说明；未出现「单位：」返回 None。"""
    m = _UNIT_EXPLICIT.search(text or "")
    if not m:
        return None
    token = m.group(1)
    for kw, unit in _UNIT_HINTS:
        if kw in token:
            return unit
    return ""


def _unit_from_text(text: str) -> str:
    """从一段文字里识别金额单位说明（「单位：万元」「单位为人民币元」「（除另有标明外，人民币百万元）」）。"""
    for rx in _UNIT_STATEMENT_RES:
        m = rx.search(text or "")
        if not m:
            continue
        token = m.group(1)
        if "元" not in token:
            continue
        if rx is _UNIT_STATEMENT_RES[0]:
            return detect_unit("单位：" + token)
        return token
    return ""


def structure_table(table: TableBlock, title_hint: str = "") -> TableBlock:
    """规范化表头、补充单位信息；解析阶段已显式给出单位（如文本行表格）时保留该单位。"""
    unit = table.unit or ""
    if not unit:
        hint = _explicit_unit(title_hint)
        if hint is None:
            # 页面/表格行里的其他单位说明写法
            hint = _unit_from_text(title_hint) or None
        if hint is not None:
            unit = hint
        else:
            # 表头里的「增减(%)」「同比变化」等列名不代表整张表的金额单位
            plain_headers = [h for h in table.headers if not _CHANGE_HEADER_RE.search(h or "")]
            unit = detect_unit(" ".join(plain_headers) + " " + (table.name or ""))
    if not unit:
        # 单位说明可能作为表格首行出现（如「全年业绩（除另有标明外，人民币百万元）」）
        for row in table.rows[:3]:
            if row and row[0]:
                u = _unit_from_text(row[0])
                if u:
                    unit = u
                    break
    if not unit:
        # 兼容表内「单位」列（如示例 Markdown 表格的最后一列）
        for i, h in enumerate(table.headers):
            if h.replace(" ", "") in ("单位", "币种", "计量单位"):
                for row in table.rows:
                    if i < len(row):
                        unit = detect_unit(row[i])
                        if unit:
                            break
                if unit:
                    break
    table.unit = unit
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

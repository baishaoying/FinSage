"""中文财报数值解析。

支持：千分位逗号、括号负数、中文单位（万/亿/百万/十亿）、百分比、"元/万元/亿元"、
全角字符、以及财报常见的 "—" / "-" 空值占位。
"""
from __future__ import annotations

import re

_UNIT_MULTIPLIER = {
    "十亿": 1e9,
    "亿": 1e8,
    "百万": 1e6,
    "万": 1e4,
    "千": 1e3,
    "百": 1e2,
}

_EMPTY_TOKENS = {"", "-", "—", "--", "－", "N/A", "n/a", "无", "/", "不适用"}

_NUM_RE = re.compile(
    r"(?P<neg1>\(|（)?\s*"
    r"(?P<sign>[+\-＋－−])?\s*"
    r"(?P<digits>\d[\d,]*(?:\.\d+)?(?:[eE][+\-]?\d+)?)"
    r"\s*(?P<unit>十亿|亿|百万|万|千|百)?"
    r"\s*(?P<pct>%)?"
    r"\s*(?P<neg2>\)|）)?"
)


def normalize_number_text(text: str) -> str:
    """全角转半角、去空格与千分位逗号（含数学减号 U+2212）。"""
    table = str.maketrans("０１２３４５６７８９．，＋－（）％−", "0123456789.,+-()%-")
    s = text.translate(table).replace(",", "").replace(" ", "")
    return s


def parse_number(text: str | float | int | None) -> float | None:
    """把财报中的数值文本解析为 float。

    示例：
        "1,234.56"      -> 1234.56
        "(1,234.56)"    -> -1234.56
        "12.3亿"        -> 1230000000.0
        "35.6%"         -> 35.6   （百分比保留原值，便于直接比较百分点）
        "4.56452e+08"   -> 456452000.0（科学计数法，算式里常见）
        "－3.2万"       -> -32000.0
        "—"             -> None
    """
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    s = re.sub(r"\s+", "", str(text))
    if s in _EMPTY_TOKENS:
        return None
    s = s.replace(",", "")
    m = _NUM_RE.search(s)
    if not m:
        return None
    digits = m.group("digits").replace(",", "")
    try:
        val = float(digits)
    except ValueError:
        return None
    if m.group("sign") in ("-", "－", "−") or (m.group("neg1") and m.group("neg2")):
        # 会计负数必须成对括号包裹，如 "(1,234.56)"；避免把 "(1,250 − 1,000)" 里的数字误判为负
        val = -val
    unit = m.group("unit")
    if unit and not m.group("pct"):
        val *= _UNIT_MULTIPLIER.get(unit, 1.0)
    return val


def extract_numbers(text: str) -> list[float]:
    """按顺序抽取文本中出现的所有数值。"""
    s = normalize_number_text(text)
    out: list[float] = []
    for m in _NUM_RE.finditer(s):
        v = parse_number(m.group(0))
        if v is not None:
            out.append(v)
    return out

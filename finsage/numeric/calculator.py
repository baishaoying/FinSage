"""财报精确计算：同比增长率、占比、差额。

所有计算基于解析后的 float，避免 LLM 心算出错；返回可读的计算过程字符串，
便于在答案里展示「可核验的算式」。
"""
from __future__ import annotations

from .parser import parse_number


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _fmt_num(x: float) -> str:
    """算式里的数字：整数加千分位，小数最多保留 4 位，避免出现 4.56452e+08 这类科学计数法。"""
    if abs(x - round(x)) < 1e-6 and abs(x) < 1e15:
        return f"{x:,.0f}"
    return f"{x:,.4f}".rstrip("0").rstrip(".")


def compute_yoy(current: str | float | int, previous: str | float | int) -> tuple[float | None, str]:
    """同比增长率 = (本期 - 上期) / |上期|。"""
    a, b = parse_number(current), parse_number(previous)
    if a is None or b is None or b == 0:
        return None, "上期值为 0 或缺失，无法计算同比"
    ratio = (a - b) / abs(b)
    expr = f"({_fmt_num(a)} - {_fmt_num(b)}) / |{_fmt_num(b)}| = {_fmt_pct(ratio)}"
    return ratio, expr


def compute_ratio(part: str | float | int, total: str | float | int) -> tuple[float | None, str]:
    """占比 = 部分 / 整体。"""
    a, b = parse_number(part), parse_number(total)
    if a is None or b is None or b == 0:
        return None, "整体为 0 或缺失，无法计算占比"
    ratio = a / b
    expr = f"{_fmt_num(a)} / {_fmt_num(b)} = {_fmt_pct(ratio)}"
    return ratio, expr


def compute_delta(current: str | float | int, previous: str | float | int) -> tuple[float | None, str]:
    """差额 = 本期 - 上期。"""
    a, b = parse_number(current), parse_number(previous)
    if a is None or b is None:
        return None, "数值缺失，无法计算差额"
    d = a - b
    expr = f"{_fmt_num(a)} - {_fmt_num(b)} = {_fmt_num(d)}"
    return d, expr


def safe_calc(operation: str, *args: str | float | int) -> tuple[float | None, str]:
    """按操作名分派计算。"""
    ops = {
        "yoy": compute_yoy,
        "ratio": compute_ratio,
        "delta": compute_delta,
    }
    fn = ops.get(operation)
    if fn is None:
        return None, f"未知计算类型：{operation}"
    return fn(*args)

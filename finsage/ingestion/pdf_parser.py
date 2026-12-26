"""PDF / Markdown 解析，保留页码与表格结构。

PDF 解析依赖 pdfplumber；Markdown 解析零依赖，便于无 PDF 时快速跑通流程。
扫描件 / 图片型页面：默认只检测并记录日志；设置 OCR_BACKEND=tesseract 且安装
pytesseract + 系统 tesseract 后可对无文本层的页面做 OCR 兜底。
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from ..config import settings
from ..models import TableBlock
from ..numeric.parser import parse_number
from .table_extractor import detect_unit

logger = logging.getLogger(__name__)

# 期间型表头：首列为空、其余列大多是年份/季度等期间标签（如 2025年 / 2025年末 / 第一季度）
_PERIOD_LABEL_RE = re.compile(r"(20\d{2}\s*年|年末|期末|季度|^[Qq][1-4]\b|1-\d{1,2}月份|4-\d{1,2}月份)")
_YEAR_TOKEN_RE = re.compile(r"(?<![\d.])(20\d{2})(?!\d)")
_TEXT_FOOTNOTE_RE = re.compile(r"^(?:注\s*\d*|[（(]\s*\d{1,2}\s*[)）]|[①-⑩])$")
_TEXT_PLACEHOLDERS = ("-", "—", "–", "不适用", "两期为负")
# 文本表格里的合法数值单元格：纯数字（可带千分位/括号负数/百分号/单位后缀），
# 用来挡住把叙述性句子（如「3,949.73亿元，同比下降」）当成表格数据的误解析
_TEXT_NUM_TOKEN_RE = re.compile(
    r"^[（(]?[+\-＋－−]?[\d,]+(?:\.\d+)?(?:[)）][%％]?|[%％][)）]?)?"
    r"(?:个百分点|亿元|百万元|千万元|十亿元|万元|千元|元/股|元|亿股|万股|股|倍|个|人|家|户)?$"
)
_CHANGE_HEADER_HINTS = ("增减", "变动", "变化", "同比", "比上年", "比年初", "比上期", "增长", "下降", "增幅", "减幅")
# 年报里的「按…会计准则编制」小节标题（同一页可能出现国际/中国两套准则的同名指标）
_SECTION_HEADING_RE = re.compile(r"会计准则|准则编制")
_TEXT_UNIT_RES = (
    re.compile(r"单位\s*[：:]\s*([^\s，,。；;（(]+)"),
    re.compile(r"单位(?:为|是)?\s*(?:人民币)?\s*(百万元|千万元|十亿元|亿元|万元|千元|元)"),
    re.compile(r"(?:以|按)?(?:人民币)?\s*(百万元|千万元|十亿元|亿元|万元|千元|元)\s*(?:列示|为单位|计)"),
    re.compile(
        r"[（(][^（）()]{0,16}?(?:人民币|单位|除|金额)[^（）()]{0,12}?"
        r"(百万元|千万元|十亿元|亿元|万元|千元|元)[^（）()]{0,16}[)）]"
    ),
)
_FRAGMENT_STOP = ("增减", "变动", "变化", "增长", "上年", "单位", "人民币", "百分比", "季度",
                  "年度报告", "其中：", "主要", "项目", "经营", "业绩", "指标")
# 被换行截断的行标签：续接行常见的首字 / 前半段常见的尾字（用于把「归属于上市公」+「司股东的净资」拼回去）
_LABEL_CONT_START = ("的", "司", "产", "润", "益", "额", "率", "金", "量", "份", "东", "公", "性", "后", "前", "计", "值", "期")
_LABEL_CONT_END = ("的", "公", "司", "东", "性", "后", "前", "及", "和", "与", "于", "在", "为", "按", "从", "对", "中", "内", "外", "股", "每")


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


_STRICT_NUM_RE = re.compile(r"^[（(]?[-+＋－−]?\d[\d,]*(?:\.\d+)?(?:[eE][+\-]?\d+)?[%％]?[)）]?$")


def _is_numeric_cell(cell: str) -> bool:
    """判断单元格是否数值（年份/季度等期间标签、含中文说明的文本不算数值）。"""
    s = re.sub(r"\s+", "", cell or "")
    if not s or _PERIOD_LABEL_RE.search(s) and not re.search(r"\d,\d{3}|\.\d", s):
        return False
    if not _STRICT_NUM_RE.match(s):
        return False
    return parse_number(s) is not None


def _is_period_header(row: list[str]) -> bool:
    """是否为期间型表头行：首列为空（或「项目」类文字），其余非空单元格大多是期间标签。

    一张表内可能先列资产（2025年末列）再列利润（2025年列），第二段表头首列常写着「项目」。
    """
    if not row:
        return False
    first = (row[0] or "").strip()
    rest = [c for c in row[1:] if c]
    if len(rest) < 2:
        return False
    period = sum(1 for c in rest if _PERIOD_LABEL_RE.search(c))
    if period < max(2, (len(rest) + 1) // 2):
        return False
    if first:
        # 首列有文字时：首列不能是数值，且其余非期间列（如「本年比上年增减」）也不能是数值
        if _is_numeric_cell(first):
            return False
        non_period = [c for c in rest if not _PERIOD_LABEL_RE.search(c)]
        if any(_is_numeric_cell(c) for c in non_period):
            return False
    return True


def _is_general_header(row: list[str]) -> bool:
    """是否为普通表头行：至少两个非空单元格，且非首列单元格大多不是数值。"""
    cells = [c for c in row if c]
    if len(cells) < 2:
        return False
    rest = [c for c in row[1:] if c]
    if not rest:
        return False
    numeric = sum(1 for c in rest if _is_numeric_cell(c))
    return numeric <= len(rest) / 2


_HEADER_CHANGE_RE = re.compile(r"(增减|变动|同比|比上年|比年初|比上期|增长|下降|增幅|减幅|[（(]减[)）])")
_HEADER_QUALIFIERS = ("调整前", "调整后", "重述前", "重述后", "追溯前", "追溯后", "合并前", "合并后")


def _is_subheader_row(row: list[str]) -> bool:
    """是否为表头下的二级说明行（如「调整前 / 调整后 / 重述后 / 重述前」）。"""
    if not row or (row[0] or "").strip():
        return False
    rest = [c for c in row[1:] if c]
    if len(rest) < 2:
        return False
    return all(not _is_numeric_cell(c) for c in rest)


def _row_has_number(row: list[str]) -> bool:
    """数据行：除标签列外至少有一个可解析数值（期间标签如「2021年」不算）。"""
    return any(_is_numeric_cell(c) for c in row[1:] if c)


def _cell_kind(cell: str) -> str:
    """表头单元格分类：empty / change（增减变动列）/ year（年度列）/ qual（调整前后口径）/ base（普通文字）。"""
    s = re.sub(r"\s+", "", cell or "")
    if not s:
        return "empty"
    if s in ("增", "减", "增减") or _HEADER_CHANGE_RE.search(s):
        return "change"
    if _YEAR_HEADER_RE.search(s):
        return "year"
    if any(q in s for q in _HEADER_QUALIFIERS) and len(s) <= 12:
        return "qual"
    return "base"


_YEAR_HEADER_RE = re.compile(r"20\d{2}\s*年?")


_REL_HEADER_CURRENT = ("本报告期", "本期", "报告期", "本年", "本年度", "年初至报告期末")
_REL_HEADER_PREV = ("上年同期", "上期", "上年", "上年度", "去年同期")
_REL_HEADER_CURRENT_END = ("本报告期末", "本期末", "期末", "本年末", "报告期末")
_REL_HEADER_PREV_END = ("上年度末", "上年末", "上期末", "上年期末")


def _resolve_relative_header(label: str, doc_year: int | None) -> str:
    """把「本报告期 / 上年同期 / 本报告期末 / 上年度末」换算成具体年份（依据文档年度）。"""
    if not doc_year or not label:
        return label
    s = re.sub(r"\s+", "", label)
    if s in _REL_HEADER_CURRENT_END:
        return f"{doc_year}年末"
    if s in _REL_HEADER_PREV_END:
        return f"{doc_year - 1}年末"
    if s in _REL_HEADER_CURRENT:
        return f"{doc_year}年"
    if s in _REL_HEADER_PREV:
        return f"{doc_year - 1}年"
    return label


def _reconstruct_band(
    hrows: list[list[str]], rows: list[list[str]], doc_year: int | None = None
) -> tuple[list[str], list[list[str]], dict[str, Any]] | None:
    """从多行表头 + 稀疏数据列重建逻辑表（表头与数据列一一对应）。

    旧年度年报摘要常见版式：表头被 pdfplumber 拆成多行（年份单独成行、增减列分两行写
    「本年比上年增」/「减」、调整前/调整后写在合并列上），且数值列稀疏（合并单元格导致
    很多空列）。这里以「数据行里真正出现数值的列」为准，逐列吸附表头：
    - 年份：优先取该列上的精确年份，否则取最近的年份单元格（≤3 列，左侧优先）；
    - 变动列：精确命中「增减/比上年/同比」等，或从相邻合并列表头吸附；
    - 口径（调整前/调整后/重述）：精确命中或从相邻合并列吸附（≤2 列）；
    - 标签列：非数值列中中文文本最多的列（部分公司标签在第二列）。
    """
    ncols = max([len(r) for r in hrows + rows] or [0])
    if not ncols or not rows:
        return None

    def pad(r: list[str]) -> list[str]:
        return [((r[c] if c < len(r) else "") or "").strip() for c in range(ncols)]

    hrows = [pad(r) for r in hrows]
    rows = [pad(r) for r in rows]
    data_cols = [c for c in range(ncols) if any(_is_numeric_cell(r[c]) for r in rows)]
    if not data_cols:
        return None
    data_set = set(data_cols)

    def nearest_data_col(i: int) -> int | None:
        """非数值列 i 归属的数值列：距离最近且唯一（并列时不属于任何列）。"""
        ranked = sorted((abs(i - d), d) for d in data_cols)
        if not ranked:
            return None
        if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            return None
        return ranked[0][1]

    snap_cols: dict[int, list[int]] = {c: [] for c in data_cols}
    for i in range(ncols):
        if i in data_set:
            continue
        d = nearest_data_col(i)
        if d is not None:
            snap_cols[d].append(i)
    label_scores = []
    for c in range(ncols):
        if c in data_set:
            continue
        score = sum(len(re.findall(r"[\u4e00-\u9fff]", r[c])) for r in rows)
        label_scores.append((score, -c, c))
    best_label = max(label_scores) if label_scores else (0, 0, 0)
    label_col = best_label[2] if best_label[0] > 0 else 0

    headers = [""] * (1 + len(data_cols))
    for hr in hrows:
        if hr[label_col]:
            headers[0] = hr[label_col]
            break
    for j, c in enumerate(data_cols):
        exacts = [(hr[c], _cell_kind(hr[c])) for hr in hrows if hr[c]]
        has_change_exact = any(k == "change" for _, k in exacts)
        change_parts: list[str] = []
        qual_parts: list[str] = []
        base_parts: list[str] = []
        year_cell = ""
        for x, k in exacts:
            if k == "change":
                change_parts.append(x)
            elif k == "qual":
                qual_parts.append(x)
            elif k == "base":
                base_parts.append(x)
            elif k == "year" and not year_cell:
                year_cell = x
        # 从写在合并列上的表头单元格吸附（该列本身没有精确表头时才吸附）
        for hr in hrows:
            if hr[c]:
                continue
            for i, cell in enumerate(hr):
                if not cell or i in data_set or i not in snap_cols[c]:
                    continue
                k = _cell_kind(cell)
                if k == "change" and not has_change_exact:
                    change_parts.append(cell)
                elif k == "qual" and cell not in qual_parts:
                    qual_parts.append(cell)
        if not year_cell and not has_change_exact and not change_parts:
            # 先看吸附到本列的合并单元格上的年份（如「2022年末」写在非数值列 5 上）
            for hr in hrows:
                for i in snap_cols[c]:
                    cell = hr[i] if i < len(hr) else ""
                    if cell and _cell_kind(cell) == "year":
                        year_cell = cell
                        break
                if year_cell:
                    break
        if not year_cell and not has_change_exact and not change_parts:
            best: tuple[tuple[int, int], str] | None = None
            for hr in hrows:
                for i, cell in enumerate(hr):
                    if not cell or _cell_kind(cell) != "year":
                        continue
                    key = (abs(i - c), 0 if i <= c else 1)
                    if best is None or key < best[0]:
                        best = (key, cell)
            if best and best[0][0] <= 3:
                year_cell = best[1]
        label = year_cell
        if change_parts:
            ct = ""
            for p in change_parts:
                if p not in ct:
                    ct += p
            label += ct
        if qual_parts:
            qs: list[str] = []
            for q in qual_parts:
                m = re.search(r"调整前|调整后|重述前|重述后|追溯前|追溯后|合并前|合并后", q)
                qn = m.group(0) if m else q
                if qn not in qs and qn not in label:
                    qs.append(qn)
            if qs:
                label = f"{label}（{'、'.join(qs)}）" if label else "、".join(qs)
        if not label and base_parts:
            label = base_parts[0]
        label = _resolve_relative_header(label, doc_year)
        headers[j + 1] = label

    out_rows: list[list[str]] = []
    for r in rows:
        prefix = ""
        for c in range(label_col):
            if c not in data_set and r[c] and re.search(r"[\u4e00-\u9fff]", r[c]):
                prefix += r[c]  # 行首单字被拆到前一列（如「营」+「业收入（元）」）
        lab = prefix + r[label_col]
        vals = [r[c] for c in data_cols]
        if not lab and not any(vals):
            continue
        out_rows.append([lab] + vals)
    meta = {"width": ncols, "label_col": label_col, "data_cols": data_cols}
    return headers, out_rows, meta


_COMPLETE_LABEL_ENDS = (
    "净利润", "净额", "净资产", "净资", "收益", "总额", "资产", "收入", "利润", "现金流",
    "比率", "率", "额", "权益", "元）", "股）", "）", ")", "%", "％", "合计", "收益率", "回报率",
)


def _label_incomplete(label: str) -> bool:
    """行标签是否像被换行截断的前半段（如「归属于上市公司股东的净利」）。"""
    s = re.sub(r"\s+", "", label or "")
    if not s or len(s) < 3:
        return False
    return not s.endswith(_COMPLETE_LABEL_ENDS)


def _is_label_continuation(text: str, allow_short: bool = False) -> bool:
    """是否为换行截断的标签片段（「股东的净利润」「润（千元）」「归属于上市公司」）。"""
    s = re.sub(r"\s+", "", text or "")
    if not s or len(s) > 30:
        return False
    if re.fullmatch(r"[\u4e00-\u9fff]{0,3}[)）]", s):
        return True  # 单位括号被换行拆开的后半段，如「元）」「股）」
    core = re.sub(r"[（(][^（）()]{0,12}[)）]$", "", s)
    if not core or re.search(r"\d", core):
        return False
    if re.search(r"[，。；：、,.;%（）()]", core):
        return False
    if any(k in core for k in ("主要会计数据", "主要财务数据", "经营业绩", "分季度", "报告期", "项目", "单位", "注")):
        return False
    n = len(re.findall(r"[\u4e00-\u9fff]", core))
    return n >= (1 if allow_short else 2)


def _label_of_row(row: list[str]) -> str:
    """行标签：前两列中第一个含中文的单元格（部分公司标签在第二列）。"""
    for i in range(min(2, len(row))):
        c = (row[i] or "").strip()
        if c and re.search(r"[\u4e00-\u9fff]", c):
            return c
    return ""


def _merge_split_rows(raw: list[list[str]]) -> list[list[str]]:
    """合并被版面垂直错位拆成两行的同一数据行。

    如美的集团 2022：一行是 ['', '343,917,531', '341,233,208', '', '']（只有部分数值），
    下一行是 ['营业收入（千元）', '', '', '0.79%', '284,221,249']（行标签 + 其余数值列）。
    两行都含数值、恰好一行有行标签、且数值列互不重叠时合并为一行。
    """
    out: list[list[str]] = []
    i = 0
    while i < len(raw):
        row = list(raw[i])
        if i + 1 < len(raw):
            nxt = list(raw[i + 1])
            w = max(len(row), len(nxt))
            a = [((row[c] if c < len(row) else "") or "").strip() for c in range(w)]
            b = [((nxt[c] if c < len(nxt) else "") or "").strip() for c in range(w)]
            if _row_has_number(a) and _row_has_number(b) and bool(_label_of_row(a)) != bool(_label_of_row(b)):
                overlap = any(
                    a[c] and b[c] and (_is_numeric_cell(a[c]) or _is_numeric_cell(b[c]))
                    for c in range(1, w)
                )
                if not overlap:
                    out.append([b[c] if b[c] else a[c] for c in range(w)])
                    i += 2
                    continue
        out.append(row)
        i += 1
    return out


def _infer_headerless(
    rows: list[list[str]], doc_year: int | None
) -> tuple[list[str], list[list[str]], dict[str, Any]] | None:
    """无表头数值表（表头年份在版面外/未进表格）按文档年度推断常见年报摘要列版式。

    仅当列数符合 3–6 列且其中一列明显是「增减(%)」列（数值多为小百分比）时启用，
    避免把分季度表（4 个季度值）误判成年度列。
    """
    if not doc_year or len(rows) < 2:
        return None
    ncols = max(len(r) for r in rows)
    pad = [[((r[c] if c < len(r) else "") or "").strip() for c in range(ncols)] for r in rows]
    data_cols = [c for c in range(ncols) if any(_is_numeric_cell(r[c]) for r in pad)]
    if len(data_cols) not in (3, 4, 5, 6):
        return None
    data_set = set(data_cols)
    label_scores = []
    for c in range(ncols):
        if c in data_set:
            continue
        score = sum(len(re.findall(r"[\u4e00-\u9fff]", r[c])) for r in pad)
        label_scores.append((score, -c, c))
    if not label_scores or max(label_scores)[0] <= 0:
        return None
    label_col = max(label_scores)[2]
    k = len(data_cols)
    ci = 2 if k <= 4 else 3
    change_vals = [parse_number(r[data_cols[ci]]) for r in pad if r[data_cols[ci]]]
    parsed = [v for v in change_vals if v is not None]
    if not parsed or sum(1 for v in parsed if abs(v) < 1000) < 0.6 * len(parsed):
        return None
    for j, c in enumerate(data_cols):
        if j == ci:
            continue
        vals = [parse_number(r[c]) for r in pad if r[c]]
        nums = [abs(v) for v in vals if v is not None]
        if not nums or sum(1 for v in nums if v >= 1000) < 0.5 * len(nums):
            return None
    y0, y1, y2 = doc_year, doc_year - 1, doc_year - 2
    # 5/6 列版式是「本年 + 上年（调整前/调整后双列）+ 增减 + 上上年」：披露的增减(%) 按调整后口径计算，
    # 用「本年相对哪一列的同比更接近增减列」判断两列口径顺序（大多数公司调整后列在前，不能写死）
    q_first, q_second = "调整后", "调整前"
    if k >= 5:
        errs: list[float | None] = []
        for col in (data_cols[1], data_cols[2]):
            err = 0.0
            cnt = 0
            for r in pad:
                v0 = parse_number(r[data_cols[0]])
                v1 = parse_number(r[col])
                ch = parse_number(r[data_cols[ci]])
                if v0 is None or v1 is None or ch is None or not v1:
                    continue
                err += abs((v0 / v1 - 1) * 100 - ch)
                cnt += 1
            errs.append(err / cnt if cnt else None)
        if errs[0] is not None and errs[1] is not None and errs[0] > errs[1]:
            q_first, q_second = "调整前", "调整后"
    patterns = {
        3: [f"{y0}年", f"{y1}年", "增减(%)"],
        4: [f"{y0}年", f"{y1}年", "增减(%)", f"{y2}年"],
        5: [f"{y0}年", f"{y1}年（{q_first}）", f"{y1}年（{q_second}）", "增减(%)", f"{y2}年"],
        6: [f"{y0}年", f"{y1}年（{q_first}）", f"{y1}年（{q_second}）", "增减(%)",
            f"{y2}年（{q_first}）", f"{y2}年（{q_second}）"],
    }
    headers = [""] + patterns[k]
    out_rows = []
    for r in pad:
        prefix = "".join(r[c] for c in range(label_col) if c not in data_set and r[c] and re.search(r"[\u4e00-\u9fff]", r[c]))
        out_rows.append([prefix + r[label_col]] + [r[c] for c in data_cols])
    meta = {"width": ncols, "label_col": label_col, "data_cols": data_cols}
    return headers, out_rows, meta


def _split_logical_tables(
    raw: list[list[str]],
    inherited: dict[int, tuple[list[str], int, list[int]]],
    doc_year: int | None = None,
) -> list[tuple[list[str], list[list[str]]]]:
    """把 pdfplumber 的原始表格拆成逻辑表（表头 + 数据行）。

    处理真实年报里常见的版式：
    1. 一张表内有多段表头（如资产用「2025年末」列、利润用「2025年」列，或分段列示不同指标）；
    2. 多行表头（年份拆多行、增减列分两行、调整前/调整后写在合并列上）与稀疏数值列，
       由 _reconstruct_band 逐列吸附重建；
    3. 换行截断的行标签（「归属于上市公司」/ 数值行 /「股东的净利润」）拼接回同一行；
    4. 跨页续表没有表头：按列数继承上一张表的表头与列映射。
    """
    raw = _merge_split_rows(raw)
    bands: list[dict[str, Any]] = []  # {"headers": [...], "rows": [...]}
    pending: list[str] = []

    def append_label(row: list[str], frag: str, suffix: bool = False) -> None:
        """把标签片段拼到行里已有的中文标签上（标签列可能在第二列）。"""
        for i, cell in enumerate(row):
            if (cell or "").strip() and re.search(r"[\u4e00-\u9fff]", cell or ""):
                row[i] = (cell + frag) if suffix else (frag + cell)
                return
        row[0] = (row[0] + frag) if suffix else (frag + (row[0] or ""))

    for row in raw:
        if not row or not any((c or "").strip() for c in row):
            continue
        row = list(row)
        if _row_has_number(row):
            if not bands:
                bands.append({"headers": [], "rows": []})
            if pending:
                lab = "".join(pending)
                append_label(row, lab)
                pending = []
            bands[-1]["rows"].append(row)
            continue
        text_cells = [(i, (c or "").strip()) for i, c in enumerate(row) if (c or "").strip()]
        has_year = any(_YEAR_HEADER_RE.search(c) for _, c in text_cells)
        if bands and bands[-1]["rows"]:
            label_only = len(text_cells) == 1 and text_cells[0][0] <= 1
            frag = text_cells[0][1] if text_cells else ""
            if label_only and not has_year and frag != "项目" and _cell_kind(frag) == "base":
                prev_row = bands[-1]["rows"][-1]
                prev_label = next(
                    (c for c in prev_row if c and re.search(r"[\u4e00-\u9fff]", c)), "",
                )
                if not pending and _label_incomplete(prev_label) and _is_label_continuation(frag, allow_short=True):
                    append_label(prev_row, frag, suffix=True)  # 上一行标签的换行后半段
                elif _is_label_continuation(frag):
                    pending.append(frag)  # 下一行数据标签的换行前半段
                continue
            if has_year or _is_period_header(row) or _is_subheader_row(row):
                bands.append({"headers": [row], "rows": []})  # 表内分段新表头
                pending = []
            else:
                bands[-1]["rows"].append(row)
            continue
        if not bands:
            bands.append({"headers": [], "rows": []})
        bands[-1]["headers"].append(row)

    out: list[tuple[list[str], list[list[str]]]] = []
    for band in bands:
        hrows, rows = band["headers"], band["rows"]
        if not rows:
            continue
        if hrows:
            rec = _reconstruct_band(hrows, rows, doc_year=doc_year)
            if rec is not None:
                headers, nrows, meta = rec
                if doc_year and not any(_YEAR_HEADER_RE.search(h) for h in headers[1:]):
                    inferred = _infer_headerless(rows, doc_year)  # 表头行只有「增减(%)」、年份在表外
                    if inferred is not None:
                        headers, nrows, meta = inferred
                inherited[meta["width"]] = (headers, meta["label_col"], meta["data_cols"])
                out.append((headers, nrows))
                continue
            out.append((hrows[0], rows))
            continue
        width = max(len(r) for r in rows)
        inferred = _infer_headerless(rows, doc_year)
        if inferred is not None:
            headers, nrows, meta = inferred
            inherited[meta["width"]] = (headers, meta["label_col"], meta["data_cols"])
            out.append((headers, nrows))
            continue
        if width in inherited:
            info = inherited[width]
            if isinstance(info, list):  # 兼容旧调用：{列数: 表头列表}
                headers = info
                label_col, data_cols = 0, list(range(1, len(headers)))
            else:
                headers, label_col, data_cols = info
            nrows = []
            for r in rows:
                rr = [((r[c] if c < len(r) else "") or "").strip() for c in range(width)]
                nrows.append([rr[label_col]] + [rr[c] for c in data_cols if c < width])
            out.append((headers, nrows))
        elif len(rows) >= 2:
            out.append((rows[0], rows[1:]))
        elif rows:
            out.append((rows[0], []))
    return out


def _line_unit(text: str) -> str:
    """从单行文字里识别金额单位说明（如「单位：万元」「（除另有标明外，人民币百万元）」「单位为人民币元」）。"""
    # 数据行里的「（人民币元）」是行标签单位，不是整张表的金额单位；
    # 但表头行的单位说明常与年份同行（如「（人民币百万元，特别注明除外） 2021年 2020年」），年份不计入数字
    nums = [t for t in re.findall(r"\d[\d,]*\.?\d*%?", text or "") if not re.fullmatch(r"20\d{2}", t)]
    if len(nums) >= 2:
        return ""
    # 「每股计（人民币元）」「每股净资产（人民币元）」是每股指标的分段/行单位，不是整张表的金额单位
    if "每股" in (text or "") and not any(k in (text or "") for k in ("百万元", "千万元", "十亿元", "亿元", "万元", "千元")):
        return ""
    for rx in _TEXT_UNIT_RES:
        m = rx.search(text or "")
        if not m:
            continue
        token = m.group(1)
        if "元" not in token:
            continue  # 「单位：万台」这类非金额单位不参与
        if rx is _TEXT_UNIT_RES[0]:
            return detect_unit("单位：" + token)
        return token
    return ""


def _text_unit(lines: list[str]) -> str:
    """从文本表格上方的说明行识别金额单位（如「（人民币百万元）」「单位：万元」）。"""
    for ln in reversed(lines):
        u = _line_unit(ln)
        if u:
            return u
    return ""


def _unit_for_table(lines_meta: list[tuple[float, float, str]], top: float, prev_bottom: float | None) -> str:
    """按版面位置给表格找单位说明：优先该表上方最近的显式「单位：X」（整节通用，可跨过上一张表），
    否则取上一张表之后、本表上方最近的金额单位说明行。"""
    if not lines_meta:
        return ""
    cands = [(t, b, txt) for (t, b, txt) in lines_meta if b <= top + 2]
    for _t, _b, txt in reversed(cands):
        if re.search(r"单位\s*[：:]", txt):
            u = _line_unit(txt)
            if u:
                return u
    lo = (prev_bottom - 2) if prev_bottom is not None else float("-inf")
    for t, _b, txt in reversed(cands):
        if t < lo:
            continue
        u = _line_unit(txt)
        if u:
            return u
    return ""


_FRAGMENT_UNIT_PAREN_RE = re.compile(r"[（(][^（）()]{0,10}[)）]$")


def _is_label_fragment(line: str) -> bool:
    """判断一行是否为被换行截断的行标签片段（如「归属于本行股东的净利」「净利润（元）」「基本每股收益（元／」）。"""
    s = (line or "").strip()
    if not s or len(s) > 24:
        return False
    s = re.sub(r"[（(]\d+[)）]$", "", s)  # 脚注编号，如「基本每股收益(1)」
    while True:
        m = _FRAGMENT_UNIT_PAREN_RE.search(s)
        if not m:
            break
        if any(k in m.group(0) for k in ("元", "股", "%", "人民币", "币种")):
            s = s[:m.start()]
        else:
            return False
    # 被换行截断的单位括号，如「基本每股收益（元／」+ 下一行「股）」
    m = re.search(r"[（(][^（）()]{0,10}$", s)
    if m and any(k in m.group(0) for k in ("元", "股", "%", "人民币", "币种")):
        s = s[:m.start()]
    if not s or re.search(r"\d", s) or re.search(r"[，。；：、,.%（）()]", s):
        return False
    if any(k in s for k in _FRAGMENT_STOP):
        return False
    return len(re.findall(r"[\u4e00-\u9fff]", s)) >= 2


def _is_text_value(tok: str) -> bool:
    if _TEXT_FOOTNOTE_RE.match(tok) or tok == "注":
        return False
    if tok in _TEXT_PLACEHOLDERS:
        return True
    if not _TEXT_NUM_TOKEN_RE.match(tok):
        return False
    return parse_number(tok) is not None


def _unit_from_split_lines(lines: list[str], idx: int) -> str:
    """识别被换行拆成两行的金额单位说明（如「…以人民币百万」/「元列示） 2021年…」）。"""
    best = ""
    for j in (idx - 1, idx):
        if not (0 <= j < len(lines) - 1):
            continue
        joined = re.sub(r"\s+", "", lines[j] + lines[j + 1])
        if not re.search(r"单位|列示", joined):
            continue
        for rx in _TEXT_UNIT_RES[:3]:
            m = rx.search(joined)
            if m and "元" in m.group(1):
                tok = detect_unit("单位：" + m.group(1)) if rx is _TEXT_UNIT_RES[0] else m.group(1)
                if len(tok) > len(best):
                    best = tok
    return best


def _text_unit_near(lines: list[str], idx: int) -> str:
    """在表头行前后几行内识别金额单位（单位说明可能排在表头行上方或下方）。"""
    unit = _unit_from_split_lines(lines, idx)
    if unit:
        return unit
    unit = _text_unit(lines[max(0, idx - 8):idx + 1])
    if not unit:
        unit = _text_unit(lines[idx + 1:idx + 5][::-1])
    return unit


def _text_header_block(lines: list[str], i: int) -> list[str]:
    """收集文本表格的跨行表头（年份/增减/口径说明可能拆在相邻 2–3 行）。"""
    def headerish(ln: str) -> bool:
        s = (ln or "").strip()
        if not s or len(s) > 70:
            return False
        toks = s.split()
        big = 0
        for t in toks:
            v = parse_number(t)
            if v is not None and ("," in t or abs(v) >= 1000) and _is_text_value(t):
                big += 1
        return big <= 1

    block = [lines[i]]
    for j in range(i - 1, max(-1, i - 3), -1):
        ln = lines[j]
        if not headerish(ln):
            break
        if _YEAR_TOKEN_RE.search(ln) or any(
            k in ln for k in ("增减", "增长", "比上年", "调整前", "调整后", "追溯", "重述", "本报告期", "同期")
        ):
            block.insert(0, ln)
        else:
            break
    for j in range(i + 1, min(len(lines), i + 4)):
        ln = lines[j]
        if not headerish(ln):
            break
        if _YEAR_TOKEN_RE.search(ln) or any(
            k in ln for k in ("增减", "增长", "比上年", "同期", "调整前", "调整后", "追溯", "重述")
        ):
            block.append(ln)
        else:
            break
    return block


def _text_change_index(
    vals_mat: list[list[str]],
    k: int,
    years_count: int | None = None,
    header_text: str = "",
) -> int | None:
    """文本表格里「增减(%)」列位置。

    判定顺序（避免把每股收益/比率这类数值本身就很小的年份列误当成增减列）：
    1. 表头已列出 ≥k 个不同年份 → 列数正好由年份占满，不存在增减列；
    2. 某一列多数单元格带 % / 百分点 → 该列是增减列；
    3. 没有百分比线索时，仅在表头出现增减/变动/同比等字样时，取「数值量级明显偏小」的列里
       平均绝对值最小的一列（如建设银行「变化+/(-)」列全是 ±0.0x 的小数）。
    """
    if k < 3:
        return None
    if years_count is not None and years_count >= k:
        return None
    # 1) 百分比形态的列优先
    best_p, best_pct = None, 0.0
    for p in range(k):
        tot = pct = 0
        for vals in vals_mat:
            if p >= len(vals):
                continue
            v = vals[p]
            if v in _TEXT_PLACEHOLDERS:
                continue
            tot += 1
            if "%" in v or "％" in v or "百分点" in v:
                pct += 1
        if tot and pct / tot > best_pct:
            best_p, best_pct = p, pct / tot
    if best_p is not None and best_pct >= 0.5:
        return best_p
    # 2) 无百分比线索：表头必须明确提示有增减/变化列
    if not any(h in (header_text or "") for h in _CHANGE_HEADER_HINTS):
        return None
    scored: list[tuple[int, float, float]] = []  # (列号, 小值占比, 平均绝对值)
    for p in range(k):
        tot = small = 0
        sabs = 0.0
        for vals in vals_mat:
            if p >= len(vals):
                continue
            v = vals[p]
            if v in _TEXT_PLACEHOLDERS:
                continue
            tot += 1
            num = parse_number(v)
            if num is not None:
                sabs += abs(num)
            if num is None or abs(num) < 1000:
                small += 1
        if tot:
            scored.append((p, small / tot, sabs / tot))
    cand = [s for s in scored if s[1] >= 0.6]
    if not cand:
        return None
    return min(cand, key=lambda s: (s[2], s[0]))[0]


_TEXT_QUAL_RE = re.compile(r"(调整前|调整后|重述前|重述后|追溯前|追溯后|合并前|合并后)")


def _build_text_cols(
    block_text: str, k: int, doc_year: int | None, vals_mat: list[list[str]],
    forced_change_idx: int | None = None,
) -> list[str] | None:
    """按表头文本 + 数据行值个数 k 生成文本表格列名（含增减列位置与调整前/后口径）。

    forced_change_idx 用于跨页续表：沿用上一页同一张表已识别出的增减列位置，
    避免只剩「基本每股收益」这类数值都很小的行时把年份列误判成增减列。
    """
    years_all = [int(y) for y in _YEAR_TOKEN_RE.findall(block_text)]
    if forced_change_idx is not None and 0 <= forced_change_idx < k:
        change_idx = forced_change_idx
    else:
        change_idx = _text_change_index(vals_mat, k, years_count=len(set(years_all)), header_text=block_text)
    year_slots = k - (1 if change_idx is not None else 0)
    if not years_all and doc_year:
        if any(w in block_text for w in ("本报告期", "本期", "报告期")):
            years_all = [doc_year, doc_year - 1]
        elif any(w in block_text for w in ("上年同期", "上期")):
            years_all = [doc_year - 1]
    if not years_all or year_slots <= 0:
        return None
    from collections import Counter
    cnt = Counter(years_all)
    order: list[int] = []
    if doc_year in cnt:
        order.append(doc_year)
    for y in sorted(cnt, reverse=True):
        if y == doc_year:
            continue
        for _ in range(cnt[y]):
            order.append(y)
    extra = year_slots - len(order)
    if extra > 0:
        for y in sorted((y for y in cnt if y != doc_year), reverse=True):
            while extra > 0 and order.count(y) < 2:
                order.append(y)
                extra -= 1
            if extra <= 0:
                break
        while extra > 0:
            order.append(min(cnt))
            extra -= 1
    if len(order) > year_slots:
        order = order[:year_slots]
    order.sort(key=lambda y: -y)  # 同一年度的调整前/后列相邻
    quals = _TEXT_QUAL_RE.findall(block_text)
    suffix = "年末" if ("年末" in block_text or "期末" in block_text) else "年"
    year_cols: list[str] = []
    qi = 0
    for y in order:
        dup = order.count(y) > 1
        q = ""
        if qi < len(quals) and (dup or y != doc_year):
            q = quals[qi]
            qi += 1
        year_cols.append(f"{y}{suffix}" + (f"（{q}）" if q else ""))
    if change_idx is None:
        return year_cols
    if change_idx > len(year_cols):
        return None
    return year_cols[:change_idx] + ["增减(%)"] + year_cols[change_idx:]


def _parse_text_tables(
    text: str,
    page_no: int,
    source: str,
    start_no: int,
    existing_labels: set[str] | None = None,
    carry: dict[str, object] | None = None,
    doc_year: int | None = None,
) -> list[TableBlock]:
    """无边框文本行表格兜底解析。

    银行 / 保险 / 央企年报摘要的财务数据常以「标签 本期 上期 增减% 上上年」的纯文本行排版
    （没有表格线），pdfplumber 抽不出表格。这里按行首标签 + 连续数值切列，从上方（或紧随其后）
    含多个年份的表头行（含跨多行拆分的年份、调整前/调整后口径、追溯调整）推断列名；
    增减列位置按数据行里「数值明显偏小（百分比）」的列自动识别。
    carry 用于跨页延续表头（如第 3 页的财务数据表跨到第 4 页继续列示）。
    """
    lines = [re.sub(r"[ \t\u3000]+", " ", ln).strip() for ln in (text or "").splitlines()]
    existing = existing_labels or set()
    tables: list[TableBlock] = []
    table_no = start_no
    block_text: str | None = carry.get("block_text") if carry is not None else None  # type: ignore[assignment]
    unit: str = (carry.get("unit") or "") if carry is not None else ""  # type: ignore[assignment]
    section: str = (carry.get("section") or "") if carry is not None else ""  # type: ignore[assignment]
    last_unit: str = unit  # 本页最近一次显式单位说明（同一小节多张表共用，如「单位：人民币百万元」）
    carried: bool = block_text is not None  # 本页开头的表头是否由上一页跨页延续而来
    change_col: int | None = None  # 当前 block_text 下已确定的增减列下标（跨页续表沿用）
    rows: list[list[str]] = []
    k_cur = 0

    def flush() -> None:
        nonlocal table_no, rows, k_cur, carried, change_col
        if block_text and len(rows) >= (1 if carried else 2):
            k = len(rows[0]) - 1
            vals_mat = [r[1:] for r in rows]
            forced = change_col
            if forced is None and carry is not None:
                saved = carry.get("change_idx")
                if isinstance(saved, dict) and saved.get("k") == k:
                    forced = saved.get("idx")
            cols = _build_text_cols(block_text, k, doc_year, vals_mat, forced_change_idx=forced)
            if cols is not None:
                table_no += 1
                tables.append(
                    TableBlock(
                        name=f"表{table_no}",
                        source=source,
                        page=page_no,
                        headers=["项目"] + cols,
                        rows=rows,
                        unit=unit,
                        section=section,
                    )
                )
                if "增减(%)" in cols:
                    change_col = cols.index("增减(%)")
                    if carry is not None:
                        carry["change_idx"] = {"k": k, "idx": change_col}
                else:
                    change_col = None
        rows, k_cur, carried = [], 0, False

    def parse_row(line: str, i: int) -> list[str] | None:
        toks = line.split()
        if len(toks) < 3:
            return None
        label, raw_vals = toks[0], toks[1:]
        if not re.search(r"[\u4e00-\u9fff]", label):
            if parse_number(label) is None or label in _TEXT_PLACEHOLDERS:
                return None
            # 行首是数值：标签被换行拆成上下两半（「归属于上市公司股东的」/ 数值行 /「净利润（元）」，
            # 或「归属于本行普通股股东的基本每股收益(1)」/ 数值行）
            if i <= 0:
                return None
            prev = lines[i - 1]
            if not _is_label_fragment(prev):
                return None
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            label = prev + (nxt if _is_label_fragment(nxt) else "")
            # 标签跨 3 行时（「归属于上市公」/「司股东的扣除」/ 数值行 /「非经常性损益」）再向上拼一行
            if i >= 2 and prev and prev[0] in _LABEL_CONT_START and _is_label_fragment(lines[i - 2]):
                label = lines[i - 2] + label
            raw_vals = toks
        if label in _TEXT_PLACEHOLDERS:
            return None
        vals = [v for v in raw_vals if not _TEXT_FOOTNOTE_RE.match(v) and v != "注"]
        if len(vals) < 2 or len(vals) > 9 or not all(_is_text_value(v) for v in vals):
            return None
        if sum(1 for v in vals if parse_number(v) is not None) < 2:
            return None
        # 行标签被换行截断：上一行是前半段（「归属于上市公」）且当前标签以续接字开头（「司股东的净资」）
        if (i > 0 and _is_label_fragment(lines[i - 1]) and not label.startswith(lines[i - 1])
                and (label[0] in _LABEL_CONT_START or lines[i - 1][-1] in _LABEL_CONT_END)):
            label = lines[i - 1] + label
        elif len(re.findall(r"[\u4e00-\u9fff]", label)) <= 2 and i > 0 and _is_label_fragment(lines[i - 1]):
            label = lines[i - 1] + label
        if re.sub(r"\s+", "", label) in existing:
            return None
        return [label] + vals

    for i, line in enumerate(lines):
        if not line:
            continue
        # 编号小节标题（如「2.1 按国际财务报告会计准则编制的主要财务数据」）：记录/清空准则标签，
        # 供引擎在同页存在国际/中国两套准则的同名指标时优先取中国准则口径
        if len(line) <= 40 and re.match(r"^\d+(?:\.\d+)*\s*[\u4e00-\u9fff]", line) and not re.search(r"\d[\d,]{3,}", line):
            flush()
            section = line.strip() if _SECTION_HEADING_RE.search(line) else ""
            if carry is not None:
                carry["section"] = section
        if re.search(r"单位\s*[：:]|列示", line):
            u = _line_unit(line) or _unit_from_split_lines(lines, i)
            if u:
                last_unit = u
        distinct: list[str] = []
        for y in _YEAR_TOKEN_RE.findall(line):
            if y not in distinct:
                distinct.append(y)
        if len(distinct) >= 2:
            flush()
            block_text = "\n".join(_text_header_block(lines, i))
            unit = _text_unit_near(lines, i) or last_unit or _text_unit(lines)
            change_col = None
            if carry is not None:
                carry["block_text"], carry["unit"] = block_text, unit
                carry["change_idx"] = None
            continue
        if "季度" in line or "分季度" in line:
            flush()
            block_text = None
            change_col = None
            if carry is not None:
                carry["block_text"] = None
                carry["change_idx"] = None
            continue
        if block_text is None:
            # 版式异常时表头可能排在数据行下方：向前找几行内的年份表头
            toks = line.split()
            if len(toks) >= 3 and re.search(r"[\u4e00-\u9fff]", toks[0]):
                for j in range(i + 1, min(len(lines), i + 7)):
                    ahead: list[str] = []
                    for y in _YEAR_TOKEN_RE.findall(lines[j]):
                        if y not in ahead:
                            ahead.append(y)
                    if len(ahead) >= 2:
                        block_text = "\n".join(_text_header_block(lines, j))
                        unit = _text_unit_near(lines, j) or _text_unit(lines)
                        if carry is not None:
                            carry["block_text"], carry["unit"] = block_text, unit
                        break
            if block_text is None:
                continue
        row = parse_row(line, i)
        if row is None:
            # 行标签被换行拆断时，末尾 1–2 字残片（如「产」「润」「额」）拼回上一行标签
            if (rows and len(line) <= 2 and re.fullmatch(r"[\u4e00-\u9fff]+", line)
                    and line not in _FRAGMENT_STOP and line != "注"):
                rows[-1][0] = rows[-1][0] + line
            continue
        k = len(row) - 1
        if rows and k != k_cur:
            flush()
        k_cur = k
        rows.append(row)
    flush()
    return tables


def _page_needs_ocr(text: str, tables: list) -> bool:
    """页面几乎没有可提取文字且没有表格 → 疑似扫描件 / 纯图片页。"""
    return len(re.sub(r"\s+", "", text or "")) < settings.ocr_min_chars and not tables


def _ocr_page(page: Any, lang: str | None = None) -> str:
    """可选的 OCR 兜底：OCR_BACKEND=tesseract 且已安装 pytesseract 时识别整页图片文字。

    未启用、未安装依赖或识别失败时返回空串（只记录警告，不影响其余页面解析）。
    """
    backend = (settings.ocr_backend or "none").strip().lower()
    if backend != "tesseract":
        return ""
    try:
        import pytesseract  # type: ignore
    except ImportError:
        logger.warning("OCR_BACKEND=tesseract 但未安装 pytesseract，跳过 OCR（pip install pytesseract 并安装系统 tesseract）")
        return ""
    try:
        image = page.to_image(resolution=200).original
        text = pytesseract.image_to_string(image, lang=lang or settings.ocr_lang)
        return (text or "").strip()
    except Exception as exc:  # 缺 tesseract 可执行文件 / 语言包等
        logger.warning("OCR 识别失败，跳过该页：%s", exc)
        return ""


_QUARTER_COL_RE = re.compile(r"(季度|\d{1,2}\s*[-–—至]\s*\d{1,2}\s*月|^[Qq][1-4])")


def _doc_year(source: str) -> int | None:
    """从文件名（如「美的集团2022年年度报告摘要.pdf」）取报告年度。"""
    m = re.search(r"(20\d{2})\s*年", Path(source).stem)
    return int(m.group(1)) if m else None


def _stitch_cross_page(raw: list[list[str]], last_table: TableBlock | None) -> list[list[str]]:
    """跨页续表：新页表格首行是上一页最后一个数据行标签的换行后半段时拼回上一行。"""
    if last_table is None or not raw or not last_table.rows:
        return raw
    row = raw[0]
    non_empty = [(i, _clean_cell(c)) for i, c in enumerate(row) if (c or "").strip()]
    if len(non_empty) != 1 or non_empty[0][0] > 1:
        return raw
    frag = non_empty[0][1]
    prev = last_table.rows[-1]
    if not prev or len(prev) != len(row) or not _is_label_continuation(frag, allow_short=True):
        return raw
    lab_idx = next((i for i, c in enumerate(prev) if c and re.search(r"[\u4e00-\u9fff]", c)), None)
    if lab_idx is None or not _label_incomplete(prev[lab_idx]):
        return raw
    new_prev = list(prev)
    new_prev[lab_idx] = prev[lab_idx] + frag
    last_table.rows[-1] = new_prev
    return raw[1:]


def parse_pdf(path: str | Path) -> dict[str, Any]:
    """解析 PDF，返回 {'source':..., 'pages':[{page,text,tables}]}。"""
    import pdfplumber  # 延迟导入，保证核心包轻量

    path = Path(path)
    source = path.name
    doc_year = _doc_year(source)
    pages: list[dict[str, Any]] = []
    inherited_headers: dict[int, tuple[list[str], int, list[int]]] = {}
    text_carry: dict[str, object] = {"block_text": None, "unit": "", "section": ""}
    last_table: TableBlock | None = None
    with pdfplumber.open(str(path)) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            # 优先用 find_tables 拿到每张表的 bbox，按版面位置找它上方最近的一条金额单位说明
            try:
                lines_meta = [(ln["top"], ln["bottom"], ln["text"]) for ln in page.extract_text_lines()]
            except Exception:  # pragma: no cover - 旧版 pdfplumber 无 extract_text_lines
                lines_meta = []
            raw_list: list[tuple[list, tuple | None]] = []
            try:
                for t in page.find_tables():
                    raw = t.extract()
                    if raw:
                        raw_list.append((raw, t.bbox))
            except Exception:  # pragma: no cover - find_tables 失败时退回 extract_tables
                raw_list = []
            if not raw_list:
                raw_list = [(raw, None) for raw in (page.extract_tables() or []) if raw]
            # 扫描件 / 图片型页面：没有文本层也没有表格 → 尝试 OCR 兜底，否则记录疑似扫描页
            if _page_needs_ocr(text, raw_list):
                ocr_text = _ocr_page(page)
                if ocr_text:
                    text = ocr_text
                    logger.info("%s 第 %d 页无文本层，已用 OCR 识别 %d 字", source, idx, len(ocr_text))
                else:
                    logger.warning(
                        "%s 第 %d 页未检测到可提取文字（疑似扫描件；可设置 OCR_BACKEND=tesseract 启用 OCR）",
                        source, idx,
                    )
            tables: list[TableBlock] = []
            table_no = 0
            prev_bottom: float | None = None
            for raw, bbox in raw_list:
                top = bbox[1] if bbox else None
                unit_hint = _unit_for_table(lines_meta, top, prev_bottom) if (bbox and lines_meta) else ""
                if bbox:
                    prev_bottom = bbox[3]
                raw = _stitch_cross_page(raw, last_table)
                if not raw:
                    continue
                for headers_raw, rows_raw in _split_logical_tables(raw, inherited_headers, doc_year=doc_year):
                    headers = [_clean_cell(c) for c in headers_raw]
                    rows = [[_clean_cell(c) for c in row] for row in rows_raw]
                    if not rows:
                        continue
                    table_no += 1
                    tb = TableBlock(
                        name=f"表{table_no}",
                        source=source,
                        page=idx,
                        headers=headers,
                        rows=rows,
                        unit=unit_hint,
                    )
                    tables.append(tb)
                    last_table = tb
            existing = {
                re.sub(r"\s+", "", row[0])
                for tb in tables for row in tb.rows
                if row and row[0] and any(parse_number(c) is not None for c in row[1:])
                and not any(_QUARTER_COL_RE.search(h or "") for h in tb.headers)
            }
            tables.extend(_parse_text_tables(text, idx, source, len(tables), existing, text_carry, doc_year=doc_year))
            pages.append({"page": idx, "text": text, "tables": tables})
    # 文档级单位兜底：个别表格上方没有单位说明（跨页/表格贴页顶）时沿用文档顺序上最近一张有单位的表，
    # 避免同一摘要不同章节混用「元」与「万元」时按全文众数选错
    all_tables = [tb for pg in pages for tb in pg["tables"]]
    units = [tb.unit for tb in all_tables]
    for i, tb in enumerate(all_tables):
        if tb.unit:
            continue
        prev = next((units[j] for j in range(i - 1, -1, -1) if units[j]), "")
        nxt = next((units[j] for j in range(i + 1, len(units)) if units[j]), "")
        tb.unit = prev or nxt or ""
    return {"source": source, "pages": pages}


def parse_markdown(path: str | Path) -> dict[str, Any]:
    """解析 Markdown/纯文本中的表格与段落，按空行分页模拟页码。

    支持 GitHub 风格管道表格：
        | 项目 | 2025年 | 2024年 |
        | --- | --- | --- |
        | 营业收入 | 1,000 | 800 |
    """
    path = Path(path)
    source = path.name
    lines = path.read_text(encoding="utf-8").splitlines()
    pages: list[dict[str, Any]] = []
    cur_text: list[str] = []
    cur_table: list[list[str]] = []
    page_no = 1
    table_no = 0

    def flush_table() -> TableBlock | None:
        nonlocal table_no
        if len(cur_table) < 2:
            cur_table.clear()
            return None
        table_no += 1
        headers = [_clean_cell(c) for c in cur_table[0]]
        rows = [[_clean_cell(c) for c in r] for r in cur_table[1:] if not _is_sep(r)]
        cur_table.clear()
        return TableBlock(name=f"表{table_no}", source=source, page=page_no, headers=headers, rows=rows)

    def flush_page() -> None:
        nonlocal cur_text, page_no
        tables = []
        t = flush_table()
        if t:
            tables.append(t)
        pages.append({"page": page_no, "text": "\n".join(cur_text).strip(), "tables": tables})
        cur_text = []
        page_no += 1

    # 先 flush 当前表格，保证表格文本与标题同页
    def flush_all() -> None:
        flush_page()

    for line in lines:
        stripped = line.strip()
        # 按二级标题（##）分页，使"章节 ≈ 页"，标题与其后的表格/正文同页
        if stripped.startswith("## ") and (cur_text or cur_table):
            flush_all()
            cur_text.append(line)
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if _is_sep(cells):
                continue
            cur_table.append(cells)
        elif stripped:
            cur_text.append(line)
    flush_all()
    # 重新编号表格，保证全局连续
    counter = 0
    for pg in pages:
        for tb in pg["tables"]:
            counter += 1
            tb.name = f"表{counter}"
    return {"source": source, "pages": pages}


def _is_sep(cells: list[str]) -> bool:
    return all(re.fullmatch(r":?-{2,}:?", c.strip()) for c in cells if c.strip()) and any(cells)

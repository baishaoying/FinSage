"""独立抽取模块：只依赖 pdfplumber，不调用 FinSage 的解析/引擎/工具链。

用途：
1. 构建「独立对照原 PDF 标注」的留出评测集（scripts/build_independent_set.py）；
2. 对自动生成的评测集做第二路径交叉校验（scripts/verify_dataset.py）。

抽取内容：
- 5 个核心指标（营业收入 / 归母净利润 / 总资产 / 归母净资产 / 基本每股收益）各年度的数值、单位、
  页码、原始单元格文本（页码从 1 开始）；
- 每份 PDF 的全文文本（用于拒答题的关键词是否存在校验）。

与 FinSage 解析器的区别：
- 完全独立实现表头年份识别（含跨页续表继承、两行表头合并、合并单元格年份向右继承、
  调整后/重述后列优先）、单位识别、数值解析；
- 不做任何行标签归一/模糊匹配，只按正则严格匹配标准行标签；
- 不依赖 FinSage 的 chunk/table 结构，直接用 pdfplumber 的 extract_tables()。
"""
from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# (标准指标名, 行标签正则列表, 必须排除的关键词)
METRIC_PATTERNS: list[tuple[str, list[re.Pattern], tuple[str, ...]]] = [
    ("营业收入", [re.compile(r"^营业收入(?:[（(].*)?$")], ("扣除", "少数股东")),
    ("归属于上市公司股东的净利润", [
        re.compile(r"归属于(?:上市公司|母公司|本行)(?:普通股)?股东(?:的)?净利(?:润)?"),
    ], ("扣除", "少数股东")),
    ("总资产", [re.compile(r"^(?:总资产|资产总额)(?:[（(].*)?$")], ()),
    ("归属于上市公司股东的净资产", [
        re.compile(r"归属于(?:上市公司|母公司|本行)(?:普通股)?股东(?:的)?(?:净资产|权益)"),
    ], ("每股", "收益", "负债", "少数股东")),
    ("基本每股收益", [re.compile(r"基本每股收益")], ("扣除",)),
]

_UNIT_RE = re.compile(r"(?:金额)?单位\s*[:：]\s*(?:人民币)?\s*(百万元|千万元|十亿元|亿元|万元|千元|元)")
_UNIT_RE2 = re.compile(r"人民币\s*(百万元|千万元|十亿元|亿元|万元|千元|元)")
_LABEL_UNIT_RE = re.compile(r"[（(]\s*(?:人民币)?\s*(百万元|千万元|十亿元|亿元|万元|千元|元)(?:\s*[/／]\s*股)?\s*[）)]")
_ADJUST_HINTS = ("调整后", "重述后")
_YEAR_RE = re.compile(r"(20\d{2})")
# 分季度列（如「2021年10-12月」「第一季度」「Q4」）不能当作年度列
_QUARTER_HDR_RE = re.compile(r"季度|\d{1,2}\s*[-–—至]\s*\d{1,2}\s*月|^[Qq][1-4]\b")


def parse_number(raw: str | None) -> float | None:
    """独立数值解析：支持千分位、括号负数、尾部单位/星号。"""
    s = (raw or "").strip().replace(",", "").replace("，", "").replace(" ", "").replace("\n", "")
    if not s or s in ("-", "—", "--", "/", "不适用", "N/A", "—"):
        return None
    neg = False
    if s.startswith(("(", "（")) and s.endswith((")", "）")):
        neg = True
        s = s[1:-1]
    s = s.strip("()（）")
    m = re.match(r"^-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    v = float(m.group(0))
    return -v if neg else v


_STANDALONE_UNIT_RE = re.compile(r"^\s*[（(]\s*(?:人民币)?\s*(百万元|千万元|十亿元|亿元|万元|千元|元)\s*[）)]\s*$")


def _detect_page_unit(text: str) -> str:
    for line in (text or "").splitlines():
        m = _UNIT_RE.search(line)
        if m:
            return m.group(1)
    m = _UNIT_RE2.search(text or "")
    if m:
        return m.group(1)
    for line in (text or "").splitlines():
        m = _STANDALONE_UNIT_RE.match(line)
        if m:
            return m.group(1)
    return ""


def _is_year_cell(c: str) -> bool:
    return bool(re.fullmatch(r"20\d{2}\s*年?[末度]?", (c or "").strip()))


def _cell_unit(metric: str, label: str, raw: str, page_unit: str) -> str:
    if metric == "基本每股收益" or re.search(r"元[/／]股", label):
        return "元/股"
    m = _LABEL_UNIT_RE.search(label)
    if m:
        u = m.group(1)
        if "元/股" in label or re.search(r"元[/／]股", label):
            return "元/股"
        return u
    if "%" in (raw or "") or "%" in label:
        return "%"
    return page_unit or ""


def _match_metric(label: str) -> str | None:
    for name, pats, excludes in METRIC_PATTERNS:
        if any(x in label for x in excludes):
            continue
        if any(p.search(label) for p in pats):
            return name
    return None


def _header_year(cell: str) -> int | None:
    s = cell or ""
    if _QUARTER_HDR_RE.search(s):
        return None
    m = _YEAR_RE.search(s)
    return int(m.group(1)) if m else None


def _header_slots(line: str) -> list[int | None] | None:
    """从表头文本行提取列槽位：年份 → int，增减/变动/变化/上年末列 → None。

    要求至少 2 个不同年份（分季度表常出现 4 个相同年份，会被过滤）。
    兼容年份不带「年」字的表头（如银行摘要的「2021 2020 2019」）。
    """
    tokens = list(re.finditer(
        r"(20\d{2})\s*年?|同比增减|增减变动|增减|变动|变化|同比|增长率|增长|下降|上年末", line))
    slots: list[int | None] = []
    for m in tokens:
        if m.group(1):
            slots.append(int(m.group(1)))
        else:
            slots.append(None)
    years = [s for s in slots if s is not None]
    if len(slots) < 2 or len(set(years)) < 2:
        return None
    return slots


def _extract_text_rows(text: str, pno: int, page_unit: str, out: dict,
                       slots_in: list[int | None] | None = None) -> list[int | None] | None:
    """无边框文本行表格兜底：按「表头年份槽位 + 行尾数字」解析（银行/保险摘要常见）。

    slots_in 为上一页继承的表头槽位（表格跨页时本页可能没有表头）；返回本页结束后的槽位。
    """
    slots: list[int | None] | None = slots_in
    pending = ""
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            pending = ""
            continue
        clean = re.sub(r"[(（]\d+[)）]", "", line).strip()
        hdr = _header_slots(clean)
        if hdr is not None:
            slots = hdr
            pending = ""
            continue
        # 分季度文本表（「第一季度 第二季度 第三季度 第四季度」）没有年份表头：清空继承的年度槽位，
        # 避免把季度值当成年度值
        if re.search(r"季度|[Qq][1-4](?![0-9])", clean):
            slots = None
            pending = ""
            continue
        if slots is None:
            continue
        tokens = line.split()
        nums: list[float] = []
        while tokens:
            v = parse_number(tokens[-1])
            if v is None:
                break
            nums.insert(0, v)
            tokens.pop()
        if not nums:
            # 可能是被换行拆开的行标签：只累积含指标相关词的片段（避免把标题/栏目名拼进来）
            if len(clean) <= 50 and not any(k in clean for k in ("：", ":")):
                if any(k in clean for k in ("归属于", "股东", "扣除", "每股", "净利", "净资产", "权益")):
                    pending = (pending + clean) if (pending and len(pending) <= 60) else clean
                else:
                    pending = ""
            continue
        label = " ".join(tokens).strip()
        if pending:
            label = pending + label
        pending = ""
        label = re.sub(r"\s+", "", label)
        if not label:
            continue
        metric = _match_metric(label)
        if metric is None:
            continue
        # 表头行没写出「增减/同比」列（或增减说明在另一行）时，数值比年份槽位多 1 列：
        # 常见版式为 [本年, 上年, 增减(%), 前年]，按该位置补一个非年份槽位
        if len(nums) == len(slots) + 1 and all(s is not None for s in slots):
            ins = 2 if len(slots) >= 2 else len(slots)
            slots = slots[:ins] + [None] + slots[ins:]
        year_slots = [(i, y) for i, y in enumerate(slots) if y is not None]
        pairs: list[tuple[int, float]] = []
        if len(nums) == len(slots):
            pairs = [(y, nums[i]) for i, y in enumerate(slots) if y is not None]
        elif len(nums) == len(year_slots):
            pairs = [(y, nums[k]) for k, (_, y) in enumerate(year_slots)]
        else:
            continue
        for y, val in pairs:
            bucket = out["metrics"].setdefault(metric, {})
            if str(y) in bucket:
                continue
            bucket[str(y)] = {
                "value": val,
                "unit": _cell_unit(metric, label, "", page_unit),
                "page": pno,
                "raw": str(val),
                "label": label,
                "header": f"{y}年",
                "via": "text",
            }
    return slots


def _raw_label(row: list[str]) -> str:
    """取数据行前几列中的文本标签（兼容标签不在第 0 列、被换行截断的表格）。"""
    for ci in range(min(4, len(row))):
        cell = re.sub(r"\s+", "", row[ci] or "")
        if not cell or parse_number(cell) is not None:
            continue
        if cell in ("项目", "调整前", "调整后", "重述前", "重述后"):
            continue
        if "%" in cell:
            continue
        return cell
    return ""


def _row_numbers(row: list[str]) -> list[tuple[int, float, str]]:
    out = []
    for ci, c in enumerate(row):
        if not c or "%" in c or _is_year_cell(c):
            continue
        v = parse_number(c)
        if v is not None:
            out.append((ci, v, c))
    return out


def _is_data_row(row: list[str]) -> bool:
    raw = _raw_label(row)
    return bool(raw) and _match_metric(raw) is not None and bool(_row_numbers(row))


def _snap_col(ci: int, numeric_cols: list[int], claimed: set[int]) -> int:
    """表头年份列与数据列错位时（合并单元格导致），就近吸附到未被占用的数值列。"""
    if ci in numeric_cols:
        return ci
    cands = [c for c in numeric_cols if c not in claimed and abs(c - ci) <= 2]
    if not cands:
        return ci
    return min(cands, key=lambda c: (abs(c - ci), c))


def _build_year_map(header_rows: list[list[str]], ncols: int, numeric_cols: list[int]):
    merged: list[str] = []
    for ci in range(ncols):
        parts: list[str] = []
        for hr in header_rows:
            v = re.sub(r"\s+", "", hr[ci] if ci < len(hr) else "")
            if v and v not in parts:
                parts.append(v)
        merged.append("".join(parts))
    raw_year: list[int | None] = [None] * ncols
    raw_adj: list[bool] = [False] * ncols
    cur: int | None = None
    for ci, h in enumerate(merged):
        y = _header_year(h)
        if y is not None:
            cur = y
        if any(k in h for k in ("增减", "变动", "同比")):
            raw_year[ci] = None
            continue
        if y is not None:
            raw_year[ci] = y
        elif cur is not None and any(k in h for k in ("调整", "重述")):
            raw_year[ci] = cur
        raw_adj[ci] = any(k in h for k in _ADJUST_HINTS)
    claimed = {ci for ci, y in enumerate(raw_year) if y is not None and ci in numeric_cols}
    cols_by_year: dict[int, list[tuple[int, int]]] = {}
    for ci, y in enumerate(raw_year):
        if y is None:
            continue
        sc = _snap_col(ci, numeric_cols, claimed)
        cols_by_year.setdefault(y, []).append((sc, 0 if raw_adj[ci] else 1))
    out: dict[int, list[tuple[int, int]]] = {}
    for y, lst in cols_by_year.items():
        seen: dict[int, int] = {}
        for sc, adj in sorted(lst, key=lambda t: (t[1], t[0])):
            seen.setdefault(sc, adj)
        out[y] = list(seen.items())
    return merged, out


def extract_pdf(path: str | Path) -> dict:
    """独立抽取单份 PDF：返回 {source, metrics: {指标: {年份: {...}}}, text}。"""
    import pdfplumber  # 延迟导入，避免主进程无用加载

    path = Path(path)
    source = path.name
    out: dict = {"source": source, "metrics": {}, "text": "", "pages": 0}
    texts: list[str] = []
    last_header: tuple[int, list[int | None]] | None = None
    text_slots: list[int | None] | None = None
    page_units: list[str] = []

    with pdfplumber.open(str(path)) as pdf:
        out["pages"] = len(pdf.pages)
        for pno, page in enumerate(pdf.pages, 1):
            txt = page.extract_text() or ""
            texts.append(txt)
            page_unit = _detect_page_unit(txt)
            if page_unit:
                page_units.append(page_unit)
            try:
                tables = page.extract_tables() or []
            except Exception:
                tables = []
            for t in tables:
                rows = [[(c or "").replace("\n", "").replace("\r", "").strip() for c in row] for row in t]
                rows = [r for r in rows if any(r)]
                if not rows:
                    continue
                ncols = max(len(r) for r in rows)
                rows = [r + [""] * (ncols - len(r)) for r in rows]

                # 找第一行数据行；之前的非空行都当表头（支持多行表头）
                header_rows: list[list[str]] = []
                data_start: int | None = None
                for ri, row in enumerate(rows[:10]):
                    if _is_data_row(row):
                        data_start = ri
                        break
                    if any(row):
                        header_rows.append(row)
                if data_start is None:
                    continue

                # 数值列（用于表头年份列错位吸附；跳过百分数与年份）
                numeric_cols: list[int] = []
                for row in rows[data_start:]:
                    for ci, c in enumerate(row):
                        if ci in numeric_cols or not c or "%" in c or _is_year_cell(c):
                            continue
                        v = parse_number(c)
                        if v is not None:
                            numeric_cols.append(ci)
                numeric_cols.sort()

                if header_rows:
                    header, cols_by_year = _build_year_map(header_rows, ncols, numeric_cols)
                    last_header = (ncols, [next((y for y, lst in cols_by_year.items() if any(sc == ci for sc, _ in lst)), None)
                                           for ci in range(ncols)])
                elif last_header and last_header[0] == ncols:
                    year_for_col = last_header[1]
                    cols_by_year = {}
                    for ci, y in enumerate(year_for_col):
                        if y is not None:
                            cols_by_year.setdefault(y, []).append((ci, 1))
                    header = [f"{y}年" if y else "" for y in year_for_col]
                else:
                    continue
                if not cols_by_year:
                    continue
                if any("季度" in h or "月份" in h for h in header):
                    continue

                pending = ""
                i = data_start
                while i < len(rows):
                    row = rows[i]
                    # 表内分段表头（如资产段 / 利润段各有年份表头）：重建年份映射
                    if not _is_data_row(row) and any(_header_year(re.sub(r"\s+", "", c)) for c in row):
                        hrows = []
                        j = i
                        while j < len(rows) and not _is_data_row(rows[j]) and len(hrows) < 4:
                            rr = rows[j]
                            has_year = any(_header_year(re.sub(r"\s+", "", c)) for c in rr)
                            has_adj = any(any(k in (c or "") for k in ("调整", "重述", "增减", "变动", "同比")) for c in rr)
                            if j > i and not (has_year or has_adj):
                                break
                            hrows.append(rr)
                            j += 1
                        if hrows:
                            header, cols_by_year = _build_year_map(hrows, ncols, numeric_cols)
                            pending = ""
                            i = j
                            continue

                    nums = _row_numbers(row)
                    raw = _raw_label(row)
                    if not nums:
                        if raw and len(raw) <= 40:
                            pending = (pending + raw) if (pending and len(pending) <= 50) else raw
                        i += 1
                        continue
                    label = (pending + raw) if (pending and raw) else (raw or pending)
                    pending = ""
                    metric = _match_metric(label) if label else None
                    if metric is None and raw and i + 1 < len(rows):
                        # 行标签被换行截断（如「归属于上市公司股东的」+「净资产」），向后看一行拼起来
                        nxt = rows[i + 1]
                        if not _row_numbers(nxt):
                            nraw = _raw_label(nxt)
                            if nraw:
                                combined = raw + nraw
                                metric = _match_metric(combined)
                                if metric is not None:
                                    label = combined
                    if metric is None:
                        i += 1
                        continue
                    for y, cols in cols_by_year.items():
                        bucket = out["metrics"].setdefault(metric, {})
                        if str(y) in bucket:
                            continue
                        for ci, _adj in sorted(cols, key=lambda t: (t[1], t[0])):
                            cell_raw = row[ci] if ci < len(row) else ""
                            if "%" in cell_raw:
                                continue
                            val = parse_number(cell_raw)
                            if val is None:
                                continue
                            bucket[str(y)] = {
                                "value": val,
                                "unit": _cell_unit(metric, label, cell_raw, page_unit),
                                "page": pno,
                                "raw": cell_raw,
                                "label": label,
                                "header": header[ci] if ci < len(header) else "",
                            }
                            break
                    i += 1
            # 文本行表格兜底（只补 extract_tables 没抽到的指标/年份）
            text_slots = _extract_text_rows(txt, pno, page_unit, out, text_slots)
    # 页面没有单位声明时，用文档内出现最多的单位兜底
    doc_unit = "元"
    if page_units:
        counts: dict[str, int] = {}
        for u in page_units:
            counts[u] = counts.get(u, 0) + 1
        doc_unit = max(counts, key=lambda u: counts[u])
    for metric_cells in out["metrics"].values():
        for cell in metric_cells.values():
            if not cell.get("unit"):
                cell["unit"] = doc_unit
    out["text"] = "\n".join(texts)
    return out


def _worker(path: str) -> dict:
    try:
        return extract_pdf(path)
    except Exception as exc:  # 单份 PDF 失败不阻塞整体
        return {"source": Path(path).name, "metrics": {}, "text": "", "error": str(exc)}


def extract_corpus(corpus: str | Path, cache: str | Path | None = None,
                   workers: int | None = None, rebuild: bool = False) -> dict[str, dict]:
    """抽取 corpus 下全部 PDF（支持缓存 JSON；多进程加速）。返回 {source: 抽取结果}。"""
    corpus = Path(corpus)
    cache_path = Path(cache) if cache else None
    if cache_path and cache_path.exists() and not rebuild:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data.get("docs", data)
    files = sorted(corpus.glob("*.pdf"))
    workers = workers or max(1, min(8, (os.cpu_count() or 2)))
    docs: dict[str, dict] = {}
    if workers <= 1 or len(files) < 4:
        for i, f in enumerate(files, 1):
            docs[f.name] = _worker(str(f))
            if i % 20 == 0:
                print(f"[independent] {i}/{len(files)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_worker, str(f)): f for f in files}
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                docs[res["source"]] = res
                if i % 20 == 0:
                    print(f"[independent] {i}/{len(files)}", flush=True)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"docs": docs}, ensure_ascii=False), encoding="utf-8")
    return docs


def main() -> None:
    ap = argparse.ArgumentParser(description="独立抽取 PDF 核心指标（仅 pdfplumber，不经过 FinSage 引擎）")
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--cache", default="")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    docs = extract_corpus(args.corpus, args.cache or None, args.workers or None, args.rebuild)
    ok = sum(1 for d in docs.values() if d.get("metrics"))
    print(f"独立抽取完成：{len(docs)} 份文档，其中 {ok} 份命中核心指标")
    if not args.cache:
        for name, d in list(docs.items())[:3]:
            print(name, json.dumps(d.get("metrics", {}), ensure_ascii=False)[:300])


if __name__ == "__main__":
    main()

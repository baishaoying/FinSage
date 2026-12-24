"""构建「独立对照原 PDF 标注」的留出评测集（不经过 FinSage 引擎/工具链）。

与自动生成集（scripts/build_dataset_big.py 调用引擎工具生成答案）不同，本脚本的 gold 全部来自
scripts/independent_extract.py：仅用 pdfplumber 独立解析原 PDF 的表格/文本行，独立识别年份列、
单位与数值，再独立计算同比 / 占比 / CAGR。gold 引用只标注到「文件 + 页码」（页级），
因此该集合同时用于检验引擎的数值计算与引用定位是否与原始披露一致。

覆盖：10 家公司（消费/家电/银行/保险/新能源/煤炭/医药/地产/光伏）× 2021–2025 五年
= 50 份摘要，每题类型：
- numeric 50：5 个核心指标按年度轮换（营业收入 / 归母净利润 / 总资产 / 归母净资产 / 基本每股收益）
- calc 50：营收或归母净利润同比、归母净利润占营业收入比例按年度轮换
- calc 10：5 家公司 2021–2025 营业收入多年趋势（最新年度值）与复合增长率（CAGR）

用法：
    python scripts/build_independent_set.py --cache /tmp/indep_5y.json --out eval/dataset_independent.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for p in (ROOT, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from independent_extract import extract_corpus  # noqa: E402

COMPANIES = [
    "贵州茅台", "美的集团", "招商银行", "中国平安", "宁德时代",
    "比亚迪", "中国神华", "恒瑞医药", "万科A", "隆基绿能",
]
YEARS = [2021, 2022, 2023, 2024, 2025]
TREND_COMPANIES = ["贵州茅台", "美的集团", "招商银行", "中国平安", "宁德时代"]

UNIT_TO_YUAN = {
    "元": 1.0, "千元": 1e3, "万元": 1e4, "百万元": 1e6, "千万元": 1e7,
    "亿元": 1e8, "十亿元": 1e9,
}

METRIC_Q = [
    ("营业收入", "营业收入", "numeric"),
    ("归属于上市公司股东的净利润", "归属于上市公司股东的净利润", "numeric"),
    ("总资产", "总资产", "numeric"),
    ("归属于上市公司股东的净资产", "归属于上市公司股东的净资产", "numeric"),
    ("基本每股收益", "基本每股收益", "numeric"),
]


def _fmt(val: float, unit: str) -> str:
    if unit == "元/股":
        s = f"{val:.4f}".rstrip("0").rstrip(".")
        return f"{s}元/股"
    if float(val).is_integer():
        return f"{int(val):,}{unit}"
    return f"{val:,.2f}{unit}"


def _to_yuan(val: float, unit: str) -> float | None:
    f = UNIT_TO_YUAN.get(unit)
    return val * f if f else None


def _cite(source: str, page: int) -> dict:
    return {"source": source, "page": page}


def _dedupe_cites(cits: list[dict]) -> list[dict]:
    out, seen = [], set()
    for c in cits:
        key = (c.get("source"), c.get("page"))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _get(doc: dict, metric: str, year: int) -> dict | None:
    return (doc.get("metrics", {}).get(metric) or {}).get(str(year))


def build(docs: dict[str, dict]) -> tuple[list[dict], dict]:
    items: list[dict] = []
    used_docs: set[str] = set()
    skipped: list[str] = []

    def add(cat: str, q: str, ans: str, val, unit: str, tol: float, cits: list[dict], meta: dict):
        items.append({
            "id": f"IND{len(items) + 1:03d}",
            "question": q,
            "answer": ans,
            "answer_value": val,
            "unit": unit,
            "category": cat,
            "tolerance": tol,
            "citations": _dedupe_cites(cits),
            "meta": meta,
        })

    # ---------- 单公司 numeric / calc ----------
    for ci, company in enumerate(COMPANIES):
        for yi, year in enumerate(YEARS):
            src = f"{company}{year}年年度报告摘要.pdf"
            doc = docs.get(src)
            if not doc:
                skipped.append(f"{src}（语料缺失）")
                continue
            used_docs.add(src)

            # numeric：按 (公司序号+年度) 轮换指标
            metric, metric_q, _ = METRIC_Q[(ci + yi) % len(METRIC_Q)]
            cell = _get(doc, metric, year)
            if cell:
                unit = "元/股" if metric == "基本每股收益" else cell["unit"]
                tol = 1e-4 if metric == "基本每股收益" else 1e-6
                q = f"{company}{year}年{metric_q}是多少？"
                if metric in ("总资产", "归属于上市公司股东的净资产"):
                    q = f"{company}{year}年末{metric_q}是多少？"
                add("numeric", q, _fmt(cell["value"], unit), cell["value"], unit, tol,
                    [_cite(src, cell["page"])],
                    {"origin": "independent", "kind": "lookup", "source": src, "year": year, "metric": metric})
            else:
                skipped.append(f"{company}{year} {metric}（独立抽取缺失）")

            # calc：年度奇偶轮换 同比 / 占比
            if (ci + yi) % 2 == 0:
                op_metric = "营业收入" if (ci + yi) % 4 == 0 else "归属于上市公司股东的净利润"
                cur = _get(doc, op_metric, year)
                prev = _get(doc, op_metric, year - 1)
                if cur and prev:
                    v_cur = _to_yuan(cur["value"], cur["unit"]) if cur["unit"] != "元/股" else cur["value"]
                    v_prev = _to_yuan(prev["value"], prev["unit"]) if prev["unit"] != "元/股" else prev["value"]
                    if v_cur is not None and v_prev not in (None, 0):
                        yoy = (v_cur - v_prev) / abs(v_prev)
                        add("calc", f"{company}{year}年{op_metric}同比增长率是多少？",
                            f"{yoy * 100:.2f}%", yoy, "%", 0.01,
                            [_cite(src, cur["page"]), _cite(src, prev["page"])],
                            {"origin": "independent", "kind": "yoy", "source": src, "year": year, "metric": op_metric})
                    else:
                        skipped.append(f"{company}{year} {op_metric}同比（单位不可换算）")
                else:
                    skipped.append(f"{company}{year} {op_metric}同比（缺当期或上期）")
            else:
                np_cell = _get(doc, "归属于上市公司股东的净利润", year)
                rev_cell = _get(doc, "营业收入", year)
                if np_cell and rev_cell:
                    a = _to_yuan(np_cell["value"], np_cell["unit"])
                    b = _to_yuan(rev_cell["value"], rev_cell["unit"])
                    if a is not None and b not in (None, 0):
                        ratio = a / b
                        add("calc", f"{company}{year}年归母净利润占营业收入的比例是多少？",
                            f"{ratio * 100:.2f}%", ratio, "%", 0.01,
                            [_cite(src, np_cell["page"]), _cite(src, rev_cell["page"])],
                            {"origin": "independent", "kind": "ratio", "source": src, "year": year,
                             "metric": "归属于上市公司股东的净利润", "denominator": "营业收入"})
                    else:
                        skipped.append(f"{company}{year} 归母净利润占比（单位不可换算）")
                else:
                    skipped.append(f"{company}{year} 归母净利润占比（缺分子或分母）")

    # ---------- 多年份趋势 / CAGR（独立序列） ----------
    for company in TREND_COMPANIES:
        series = []
        for year in YEARS:
            src = f"{company}{year}年年度报告摘要.pdf"
            doc = docs.get(src)
            cell = _get(doc, "营业收入", year) if doc else None
            if not cell:
                skipped.append(f"{company}{year} 营收（趋势序列缺失）")
                continue
            val = _to_yuan(cell["value"], cell["unit"])
            if val is None:
                skipped.append(f"{company}{year} 营收（单位不可换算）")
                continue
            series.append({"year": year, "value": val, "unit": "元", "source": src, "page": cell["page"]})
        if len(series) < 2:
            continue
        for s in series:
            used_docs.add(s["source"])
        cits = [_cite(s["source"], s["page"]) for s in series]
        first, last = series[0], series[-1]
        span = f"{first['year']}-{last['year']}"
        add("calc", f"{company}{first['year']}年到{last['year']}年营业收入趋势如何？",
            f"最新年度 {last['value']:,.2f}元", last["value"], "元", 1e-6, cits,
            {"origin": "independent", "kind": "trend", "company": company, "years": span,
             "metric": "营业收入", "op": "trend"})
        if first["value"] > 0 and last["value"] > 0 and len(series) >= 2:
            n = len(series) - 1
            cagr = (last["value"] / first["value"]) ** (1.0 / n) - 1.0
            add("calc", f"{company}{first['year']}年到{last['year']}年营业收入复合增长率是多少？",
                f"{cagr * 100:.2f}%", cagr, "%", 0.01, cits,
                {"origin": "independent", "kind": "cagr", "company": company, "years": span,
                 "metric": "营业收入", "op": "cagr"})
    return items, {"skipped": skipped, "used_docs": sorted(used_docs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "corpus"))
    ap.add_argument("--cache", default=str(ROOT / "data" / "indep_cache.json"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "dataset_independent.json"))
    args = ap.parse_args()

    docs = extract_corpus(args.corpus, args.cache or None)
    items, info = build(docs)
    cats = {}
    for it in items:
        cats[it["category"]] = cats.get(it["category"], 0) + 1
    print(f"独立留出集：{len(items)} 题（{cats}）；涉及 {len(info['used_docs'])} 份文档")
    if info["skipped"]:
        print(f"跳过 {len(info['skipped'])} 项：{'; '.join(info['skipped'][:10])}"
              f"{' …' if len(info['skipped']) > 10 else ''}")
    data = {
        "name": "FinSage 独立对照留出集（pdfplumber 独立抽取标注）",
        "version": "1.0",
        "description": (
            f"{len(COMPANIES)} 家公司（{'、'.join(COMPANIES)}）× 2021–2025 五年年报摘要，共 {len(items)} 题。"
            "gold 由 scripts/independent_extract.py 仅用 pdfplumber 独立解析原 PDF 生成（独立表头年份识别、"
            "跨页续表继承、无边框文本行表格兜底、独立数值/单位解析与独立同比/占比/CAGR 计算），"
            "全程不调用 FinSage 的解析器、引擎或工具；引用只标注到文件+页码（页级）。"
            "用途：检验引擎数值结果与引用页码是否与原始披露一致，避免「用同一套工具生成答案又用同一套工具判分」。"
        ),
        "source_document": ",".join(f"corpus/{s}" for s in info["used_docs"]),
        "items": items,
    }
    out = Path(args.out)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写入 {out}（{out.stat().st_size / 1024:.0f} KB）")


if __name__ == "__main__":
    main()

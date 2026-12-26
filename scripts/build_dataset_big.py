"""从 corpus/ 的真实年报摘要自动生成大规模公开评测集（75 家 A 股上市公司 2021–2025 年摘要）。

生成规则（全部确定性、可复现）：
1. 先用 validate_extraction.validate_company 校验每份年报摘要 5 个核心指标（营业收入 / 归母净利润 /
   总资产 / 归母净资产 / 基本每股收益）、2 个同比（营收、归母净利润）与 1 个占比（归母净利润/营收）：
   - 行标签必须是目标指标（支持「归属于本行股东的净利润」等写法归一、被换行截断的前缀）；
   - 同比必须与年报摘要披露的「增减 / 同比」列一致；
   - 占比必须与两个查表值自洽。
   只有校验通过的指标才生成题目，引用坐标直接取自确定性工具输出的单元格（文件/页/表名/行/列）。
2. 每份摘要配 1 道拒答题：从候选指标（研发费用、员工总数、海外收入占比、商誉…）中挑选
   在该公司年报摘要全文（含表格）里完全没有出现的关键词，保证「资料未披露」。
3. 跨公司对比题（按年度分别生成）：按公司简称排序每 3 家一组（末组不足 3 家单独成组），生成
   营业收入 / 归母净利润 / 总资产「哪家最高」、营收同比「哪家最高」、归母净利润占比「哪家最高」；
   另加一组同行业两家对比题（结论用「更高」）。任一家缺数时不排名、跳过该题。
4. 多年份趋势 / CAGR 题：对 2021–2025 五年摘要齐全的公司，生成营业收入多年趋势（最新年度值）与
   复合增长率（CAGR，五年 / 近三年），引用覆盖每年一个单元格。
5. 语料来自巨潮资讯网（cninfo）公开披露的年报摘要，下载脚本 scripts/fetch_batch.py；
   corpus/ 不随仓库分发，需先下载后运行本脚本。

用法：
    python scripts/build_dataset_big.py --years 2021,2022,2023,2024,2025 --out eval/dataset_multiyear.json
    python scripts/build_dataset_big.py --years 2025 --out eval/dataset_74companies.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from finsage.config import RetrievalConfig
from finsage.graph.engine import FinSageEngine, _company_short_name, _source_year
from validate_extraction import DEFAULT_CACHE, load_or_build_chunks, validate_company

# 候选拒答指标：(指标名, 问句后缀, 全文出现即视为可回答的关键词)
UNANSWERABLE_CANDIDATES = [
    ("研发费用", "研发费用是多少？", ("研发费用",)),
    ("员工总数", "员工总数是多少人？", ("员工总数", "在职员工")),
    ("海外收入占比", "海外收入占比是多少？", ("海外收入", "境外收入", "境外营业收入")),
    ("前五大客户销售额占比", "前五大客户销售额占比是多少？", ("前五大客户", "前五名客户")),
    ("商誉", "商誉是多少？", ("商誉",)),
    ("审计费用", "审计费用是多少？", ("审计费用", "审计费")),
    ("独立董事人数", "独立董事人数是多少？", ("独立董事",)),
    ("研发人员数量", "研发人员数量是多少人？", ("研发人员",)),
    ("存货周转率", "存货周转率是多少？", ("存货周转率",)),
    ("资产负债率", "资产负债率是多少？", ("资产负债率",)),
    ("毛利率", "毛利率是多少？", ("毛利率",)),
    ("现金分红总额", "现金分红总额是多少？", ("现金分红总额", "现金分红总金额", "合计拟派发现金红利", "分红总额", "分红总金额", "预计分红总额")),
]

# 三家对比题覆盖的指标：(指标名, op, 分母, 问句里的指标写法, 问句里的期间写法)
COMPARE_SPECS = [
    ("营业收入", "value", None, "营业收入", "2025年"),
    ("归属于上市公司股东的净利润", "value", None, "归属于上市公司股东的净利润", "2025年"),
    ("总资产", "value", None, "总资产", "2025年末"),
    ("营业收入", "yoy", None, "营业收入同比增长率", "2025年"),
    ("归属于上市公司股东的净利润", "ratio", "营业收入", "归母净利润占营业收入的比例", "2025年"),
]

# 同行业两家对比（结论用「更高」）
INDUSTRY_PAIRS = [
    ("贵州茅台", "五粮液"),
    ("工商银行", "建设银行"),
    ("中国石油", "中国石化"),
    ("中国平安", "中国人寿"),
    ("美的集团", "格力电器"),
    ("海康威视", "中兴通讯"),
    ("长江电力", "中国神华"),
    ("招商银行", "兴业银行"),
    ("比亚迪", "上汽集团"),
    ("隆基绿能", "通威股份"),
    ("中信证券", "华泰证券"),
    ("迈瑞医疗", "爱尔眼科"),
]
PAIR_SPECS = [
    ("营业收入", "value", None, "营业收入", "2025年"),
    ("营业收入", "yoy", None, "营业收入同比增长率", "2025年"),
]


def fmt_value(val: float, unit: str) -> str:
    """把工具返回的数值按披露单位格式化成标准答案文本。"""
    if unit == "元/股":
        s = f"{val:.4f}".rstrip("0").rstrip(".")
        return f"{s}元/股"
    if float(val).is_integer():
        return f"{int(val):,}{unit}"
    return f"{val:,.2f}{unit}"


def _cite_dict(c: dict) -> dict:
    """只保留引用坐标字段（去掉 snippet），与既有评测集格式一致。"""
    out = {"source": c.get("source")}
    for k in ("page", "table_name", "row", "col"):
        if c.get(k) is not None:
            out[k] = c[k]
    return out


def _doc_text(engine: FinSageEngine, source: str) -> str:
    return "\n".join(ch.text for ch in engine.chunks if ch.source == source)


def _names_txt(names: list[str]) -> str:
    if len(names) == 2:
        return f"{names[0]}和{names[1]}"
    return "、".join(names[:-1]) + "和" + names[-1]


def build_items(engine: FinSageEngine, sources: list[str], years: list[int] | None = None) -> tuple[list[dict], dict]:
    items: list[dict] = []
    counts: Counter = Counter()
    seq = {"numeric": 0, "calc": 0, "unanswerable": 0, "compare": 0}
    prefix = {"numeric": "N", "calc": "C", "unanswerable": "U", "compare": "X"}
    short_of = {s: _company_short_name(s) for s in sources}
    year_of = {s: _source_year(s) or 2025 for s in sources}
    skipped: list[str] = []

    by_year: dict[int, list[str]] = {}
    for s in sources:
        by_year.setdefault(year_of[s], []).append(s)
    years = sorted(years or by_year.keys())
    all_years = sorted(y for y in by_year if by_year[y])
    if years == all_years:
        dataset_years = all_years
    else:
        dataset_years = years

    def add(cat: str, q: str, ans: str, val, unit: str, tol: float, cits: list[dict], **extra):
        seq[cat] += 1
        item = {
            "id": f"{prefix[cat]}{seq[cat]:03d}",
            "question": q,
            "answer": ans,
            "answer_value": val,
            "unit": unit,
            "category": cat,
            "tolerance": tol,
            "citations": cits,
        }
        item.update(extra)
        items.append(item)
        counts[cat] += 1

    # ---------- 单公司：查表 / 计算 / 拒答（按年度分别生成） ----------
    for year in dataset_years:
        ysrcs = by_year.get(year, [])
        y = str(year)
        for src_idx, src in enumerate(ysrcs):
            short = short_of[src]
            v = validate_company(engine, src)
            m = v["metrics"]

            def metric_ok(key: str):
                return m.get(key, {}).get("ok")

            if metric_ok("revenue"):
                r = m["revenue"]
                add("numeric", f"{short}{y}年营业收入是多少？", fmt_value(r["value"], r["unit"]),
                    r["value"], r["unit"], 1e-6, [_cite_dict(c) for c in r["citations"]],
                    meta={"kind": "lookup", "source": src, "year": year, "metric": "营业收入"})
            else:
                skipped.append(f"{short}{y} 营业收入")
            if metric_ok("net_profit"):
                r = m["net_profit"]
                add("numeric", f"{short}{y}年归属于上市公司股东的净利润是多少？", fmt_value(r["value"], r["unit"]),
                    r["value"], r["unit"], 1e-6, [_cite_dict(c) for c in r["citations"]],
                    meta={"kind": "lookup", "source": src, "year": year, "metric": "归属于上市公司股东的净利润"})
            else:
                skipped.append(f"{short}{y} 归母净利润")
            if metric_ok("total_assets"):
                r = m["total_assets"]
                add("numeric", f"{short}{y}年末总资产是多少？", fmt_value(r["value"], r["unit"]),
                    r["value"], r["unit"], 1e-6, [_cite_dict(c) for c in r["citations"]],
                    meta={"kind": "lookup", "source": src, "year": year, "metric": "总资产"})
            else:
                skipped.append(f"{short}{y} 总资产")
            if metric_ok("net_assets"):
                r = m["net_assets"]
                add("numeric", f"{short}{y}年末归属于上市公司股东的净资产是多少？", fmt_value(r["value"], r["unit"]),
                    r["value"], r["unit"], 1e-6, [_cite_dict(c) for c in r["citations"]],
                    meta={"kind": "lookup", "source": src, "year": year, "metric": "归属于上市公司股东的净资产"})
            else:
                skipped.append(f"{short}{y} 归母净资产")
            if metric_ok("eps"):
                r = m["eps"]
                add("numeric", f"{short}{y}年基本每股收益是多少？", fmt_value(r["value"], "元/股"),
                    r["value"], "元/股", 1e-4, [_cite_dict(c) for c in r["citations"]],
                    meta={"kind": "lookup", "source": src, "year": year, "metric": "基本每股收益"})
            else:
                skipped.append(f"{short}{y} 基本每股收益")

            for key, metric, q in (
                ("revenue_yoy", "营业收入", f"{short}{y}年营业收入同比增长率是多少？"),
                ("net_profit_yoy", "归属于上市公司股东的净利润", f"{short}{y}年归属于上市公司股东的净利润同比增长率是多少？"),
            ):
                yy = v["yoy"].get(key) or {}
                if yy.get("ok"):
                    add("calc", q, f"{yy['value'] * 100:.2f}%", yy["value"], "%", 0.01,
                        [_cite_dict(c) for c in yy["citations"]],
                        meta={"kind": "yoy", "source": src, "year": year, "metric": metric})
                else:
                    skipped.append(f"{short}{y} {metric}同比")
            if v["ratio"].get("ok"):
                rr = v["ratio"]
                add("calc", f"{short}{y}年归母净利润占营业收入的比例是多少？",
                    f"{rr['value'] * 100:.2f}%", rr["value"], "%", 0.01,
                    [_cite_dict(c) for c in rr["citations"]],
                    meta={"kind": "ratio", "source": src, "year": year,
                          "metric": "归属于上市公司股东的净利润", "denominator": "营业收入"})
            else:
                skipped.append(f"{short}{y} 归母净利润占比")

            # 拒答：轮换候选指标，挑一个全文完全没出现关键词的指标（避免所有公司都是同一个问法）
            text = _doc_text(engine, src)
            cands = UNANSWERABLE_CANDIDATES
            start = (src_idx * 3) % len(cands)
            for off in range(len(cands)):
                label, suffix, kws = cands[(start + off) % len(cands)]
                if any(kw in text for kw in kws):
                    continue
                add("unanswerable", f"{short}{y}年的{suffix}", "资料中未披露相关信息，应拒答", None, "", 0.0, [],
                    meta={"kind": "unanswerable", "source": src, "year": year, "keywords": list(kws)})
                break

    # ---------- 跨公司对比（按年度） ----------
    def add_compare(specs, group: list[str], year: int):
        names = [short_of[s] for s in group]
        y = str(year)
        period = f"{y}年"
        for metric, op, den, q_metric, q_period in specs:
            word = "最高" if len(group) >= 3 else "更高"
            res = engine.compare_metric(metric, period, op=op, denominator=den, companies=names)
            if not res or not res.get("winner_name"):
                skipped.append(f"{year} 对比 {'/'.join(names)} {q_metric}")
                continue
            q = f"{_names_txt(names)}{q_period.replace('2025', y)}{q_metric}哪家{word}？"
            add("compare", q, f"{res['winner_name']}{word}", None, "", 0.0,
                [_cite_dict(c.to_dict()) for c in res["citations"]], category="factual",
                meta={"kind": "compare", "year": year, "metric": metric, "op": op,
                      "denominator": den, "companies": names, "winner": res["winner_name"]})

    for year in dataset_years:
        ysrcs = by_year.get(year, [])
        if len(ysrcs) < 2:
            continue
        ordered = sorted(ysrcs, key=lambda s: short_of[s])
        for i in range(0, len(ordered) - 2, 3):
            add_compare(COMPARE_SPECS, ordered[i:i + 3], year)
        # 末尾不足 3 家的做两家对比
        tail = ordered[(len(ordered) // 3) * 3:]
        if len(tail) == 2:
            add_compare(COMPARE_SPECS[:2], tail, year)
        for a, b in INDUSTRY_PAIRS:
            pair = [s for s in (engine.resolve_source(a, period=f"{year}年"),
                                engine.resolve_source(b, period=f"{year}年")) if s]
            if len(pair) == 2:
                add_compare(PAIR_SPECS, pair, year)
            else:
                skipped.append(f"{year} 对比 {a}/{b}（语料缺少）")

    # ---------- 多年份趋势 / 复合增长率（仅五年摘要齐全的公司） ----------
    by_company: dict[str, dict[int, str]] = {}
    for s in sources:
        by_company.setdefault(short_of[s], {})[year_of[s]] = s
    full_years = list(range(min(dataset_years), max(dataset_years) + 1))
    for short in sorted(by_company):
        have = by_company[short]
        if any(y not in have for y in full_years) or len(full_years) < 2:
            continue
        y0, y1 = full_years[0], full_years[-1]
        span = f"{y0}-{y1}"

        res = engine.trend_metric("营业收入", span, source=short, op="trend")
        if res:
            add("calc", f"{short}{y0}年到{y1}年营业收入趋势如何？",
                f"最新年度 {res['value']:,.2f}{res['unit']}", res["value"], res["unit"], 1e-6,
                [_cite_dict(c.to_dict()) for c in res["citations"]], tool="trend",
                meta={"kind": "trend", "source": by_company[short][y1], "company": short,
                      "years": span, "metric": "营业收入", "op": "trend"})
        else:
            skipped.append(f"{short} 多年趋势")
        res = engine.trend_metric("营业收入", span, source=short, op="cagr")
        if res and res.get("cagr") is not None:
            add("calc", f"{short}{y0}年到{y1}年营业收入复合增长率是多少？",
                f"{res['cagr'] * 100:.2f}%", res["cagr"], "%", 0.01,
                [_cite_dict(c.to_dict()) for c in res["citations"]], tool="cagr",
                meta={"kind": "trend", "source": by_company[short][y1], "company": short,
                      "years": span, "metric": "营业收入", "op": "cagr"})
        else:
            skipped.append(f"{short} 五年CAGR")
        res = engine.trend_metric("营业收入", "近三年", source=short, op="cagr")
        if res and res.get("cagr") is not None:
            add("calc", f"{short}近三年营业收入复合增长率是多少？",
                f"{res['cagr'] * 100:.2f}%", res["cagr"], "%", 0.01,
                [_cite_dict(c.to_dict()) for c in res["citations"]], tool="cagr",
                meta={"kind": "trend", "source": by_company[short][y1], "company": short,
                      "years": "近三年", "metric": "营业收入", "op": "cagr"})
        else:
            skipped.append(f"{short} 近三年CAGR")
        res = engine.trend_metric("营业收入", "近三年", source=short, op="trend")
        if res:
            add("calc", f"{short}近三年营业收入趋势如何？",
                f"最新年度 {res['value']:,.2f}{res['unit']}", res["value"], res["unit"], 1e-6,
                [_cite_dict(c.to_dict()) for c in res["citations"]], tool="trend",
                meta={"kind": "trend", "source": by_company[short][y1], "company": short,
                      "years": "近三年", "metric": "营业收入", "op": "trend"})
        else:
            skipped.append(f"{short} 近三年趋势")

    return items, {"counts": dict(counts), "skipped": skipped, "years": dataset_years}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "corpus"))
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--years", default="", help="报告年度列表（逗号分隔，如 2021,2022,2023,2024,2025）；留空取语料中全部年度")
    ap.add_argument("--out", default=str(ROOT / "eval" / "dataset_multiyear.json"))
    args = ap.parse_args()

    chunks = load_or_build_chunks(Path(args.corpus), Path(args.cache), args.rebuild)
    engine = FinSageEngine(chunks, retrieval=RetrievalConfig(use_bm25=False, use_vector=False), use_llm=False)
    sources = engine.sources
    years = [int(y) for y in args.years.split(",") if y.strip()] if args.years else None
    print(f"语料：{len(sources)} 份文档，{len(chunks)} 个切片")

    items, info = build_items(engine, sources, years)
    counts = info["counts"]
    used_years = info["years"]
    n_companies = len({_company_short_name(s) for s in sources if (_source_year(s) or 2025) in used_years})
    docs = sorted(s for s in sources if (_source_year(s) or 2025) in used_years)
    print(f"题目：{len(items)} 道（{counts}）；年度 {used_years}；涉及引用文档 {len(docs)} 份 / {n_companies} 家公司")
    if info["skipped"]:
        print(f"跳过 {len(info['skipped'])} 项：{'; '.join(info['skipped'][:12])}{' …' if len(info['skipped']) > 12 else ''}")

    year_txt = f"{min(used_years)}–{max(used_years)} 年" if len(used_years) > 1 else f"{used_years[0]} 年"
    data = {
        "name": f"FinSage 多年份真实年报评测集 · {n_companies} 家 A 股上市公司 {year_txt}年度报告摘要（{len(docs)} 份）",
        "version": "1.0",
        "description": (
            f"{len(docs)} 份真实年报摘要（巨潮资讯网公开披露，{year_txt}年度报告摘要，{n_companies} 家公司）同时入索引，"
            f"共 {len(items)} 题：numeric {counts.get('numeric', 0)}（营业收入 / 归母净利润 / 总资产 / 归母净资产 / 基本每股收益）、"
            f"calc {counts.get('calc', 0)}（营收同比 / 归母净利润同比 / 归母净利润占比 / 多年趋势 / CAGR）、"
            f"factual {counts.get('compare', 0)}（跨公司对比：3 家一组 5 项指标「最高」+ 同行业两家对比「更高」，按年度生成）、"
            f"unanswerable {counts.get('unanswerable', 0)}（摘要全文未披露的指标）。"
            "标准答案由确定性工具（lookup_metric / compute_metric / compare_metric / trend_metric）生成，并经披露同比增减列、"
            "占比自洽性交叉校验；引用坐标取自工具输出的单元格（文件/页/表名/行/列）。"
            "语料不随仓库分发：先执行 python scripts/fetch_batch.py --years 2021,2022,2023,2024 下载历史摘要（2025 年用 --year 2025），"
            "再用 python scripts/build_dataset_big.py 重新生成本评测集。"
        ),
        "years": used_years,
        "source_document": ",".join(f"corpus/{s}" for s in docs),
        "items": items,
    }
    out = Path(args.out)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写入 {out}（{out.stat().st_size / 1024:.0f} KB）")


if __name__ == "__main__":
    main()

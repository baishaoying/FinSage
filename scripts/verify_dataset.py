"""评测集自洽性校验：用独立抽取路径（pdfplumber）对自动生成的评测集做第二路径交叉校验。

对 dataset 中每道题（依据题目 meta 字段）：
- lookup：独立抽取同公司同年度摘要的指标值/单位/页码，与 gold 的 answer_value/unit/引用页码比对；
- yoy / ratio：独立取数后独立计算同比 / 占比，与 gold 比对；
- trend / cagr：独立取多年序列后独立计算趋势值 / CAGR，与 gold 比对并核对每年引用页码；
- compare：独立取各公司数值后独立判定最高/更高，与 gold 结论比对；
- unanswerable：独立全文里确认候选关键词确实未出现。

输出一致性报告（JSON）与按类别统计；可选输出剔除不一致题目的子集（--out-filtered）。

用法：
    python scripts/verify_dataset.py --dataset eval/dataset_multiyear.json --cache /tmp/indep_5y.json
    python scripts/verify_dataset.py --dataset eval/dataset_multiyear.json --cache /tmp/indep_5y.json \
        --out-filtered eval/dataset_multiyear_verified.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for p in (ROOT, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from independent_extract import extract_corpus  # noqa: E402

UNIT_TO_YUAN = {
    "元": 1.0, "千元": 1e3, "万元": 1e4, "百万元": 1e6, "千万元": 1e7,
    "亿元": 1e8, "十亿元": 1e9,
}


def _to_yuan(val: float, unit: str) -> float | None:
    f = UNIT_TO_YUAN.get(unit)
    return val * f if f else None


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= max(abs(b) * tol, 1e-6)


def _cell(docs: dict[str, dict], source: str, metric: str, year: int) -> dict | None:
    doc = docs.get(source)
    if not doc:
        return None
    return (doc.get("metrics", {}).get(metric) or {}).get(str(year))


def _company_doc(docs: dict[str, dict], company: str, year: int) -> str | None:
    src = f"{company}{year}年年度报告摘要.pdf"
    return src if src in docs else None


def _cmp_value(docs, source, metric, year, gold_val, gold_unit, tol):
    """独立取值并与 gold 值/单位比较，返回 (status, detail, page)。"""
    cell = _cell(docs, source, metric, year)
    if not cell:
        return "indep_missing", f"独立抽取未命中 {metric}@{year}", None
    val, unit = cell["value"], cell["unit"]
    if unit == gold_unit or (unit == "元/股" and gold_unit == "元/股"):
        ok = _close(val, gold_val, tol)
    else:
        a, b = _to_yuan(val, unit), _to_yuan(gold_val, gold_unit)
        if a is not None and b is not None:
            ok = _close(a, b, tol)
        else:
            return "unit_mismatch", f"独立单位 {unit} vs gold 单位 {gold_unit}", cell["page"]
    if ok:
        return "ok", "", cell["page"]
    return "value_mismatch", f"独立值 {val:,} {unit} vs gold {gold_val:,} {gold_unit}", cell["page"]


def _gold_pages(item: dict) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    for c in item.get("citations") or []:
        if c.get("page") is not None:
            out.setdefault(c.get("source"), set()).add(c["page"])
    return out


def _check_pages(item: dict, expected: list[tuple[str, int | None]]) -> str | None:
    """核对 gold 引用页码是否包含独立抽取的页码（按 source）。"""
    gp = _gold_pages(item)
    for source, page in expected:
        if page is None:
            continue
        pages = gp.get(source)
        if not pages:
            return f"gold 引用缺少 {source} 页码"
        if page not in pages:
            return f"gold 引用页码 {sorted(pages)} 与独立页码 {page} 不一致（{source}）"
    return None


def verify_item(item: dict, docs: dict[str, dict]) -> dict:
    meta = item.get("meta") or {}
    kind = meta.get("kind") or item.get("category")
    tol = item.get("tolerance", 0.01) or 0.01
    gold_val, gold_unit = item.get("answer_value"), item.get("unit")

    if kind == "lookup":
        status, detail, page = _cmp_value(docs, meta["source"], meta["metric"], meta["year"],
                                          gold_val, gold_unit, tol)
        if status == "ok":
            err = _check_pages(item, [(meta["source"], page)])
            if err:
                return {"status": "citation_mismatch", "detail": err}
        return {"status": status, "detail": detail}

    if kind == "yoy":
        src, metric, year = meta["source"], meta["metric"], meta["year"]
        cur = _cell(docs, src, metric, year)
        prev = _cell(docs, src, metric, year - 1)
        if not prev:
            # 同文档没有上年列时，用上一年度摘要的当年列
            prev_src = f"{src.replace(f'{year}年', f'{year - 1}年')}"
            prev = _cell(docs, prev_src, metric, year - 1)
            prev_source = prev_src
        else:
            prev_source = src
        if not cur or not prev:
            return {"status": "indep_missing", "detail": f"独立抽取缺 {metric} {year}/{year - 1}"}
        a, b = _to_yuan(cur["value"], cur["unit"]), _to_yuan(prev["value"], prev["unit"])
        if a is None or b in (None, 0):
            return {"status": "unit_mismatch", "detail": "独立单位无法换算"}
        yoy = (a - b) / abs(b)
        if not _close(yoy, gold_val, tol):
            return {"status": "value_mismatch",
                    "detail": f"独立同比 {yoy * 100:.2f}% vs gold {gold_val * 100:.2f}%"}
        err = _check_pages(item, [(src, cur["page"]), (prev_source, prev["page"])])
        if err:
            return {"status": "citation_mismatch", "detail": err}
        return {"status": "ok", "detail": ""}

    if kind == "ratio":
        src, year = meta["source"], meta["year"]
        num = _cell(docs, src, meta["metric"], year)
        den = _cell(docs, src, meta["denominator"], year)
        if not num or not den:
            return {"status": "indep_missing", "detail": f"独立抽取缺分子/分母 @{year}"}
        a, b = _to_yuan(num["value"], num["unit"]), _to_yuan(den["value"], den["unit"])
        if a is None or b in (None, 0):
            return {"status": "unit_mismatch", "detail": "独立单位无法换算"}
        ratio = a / b
        if not _close(ratio, gold_val, tol):
            return {"status": "value_mismatch",
                    "detail": f"独立占比 {ratio * 100:.2f}% vs gold {gold_val * 100:.2f}%"}
        err = _check_pages(item, [(src, num["page"]), (src, den["page"])])
        if err:
            return {"status": "citation_mismatch", "detail": err}
        return {"status": "ok", "detail": ""}

    if kind == "trend":
        company, metric, op, years_spec = meta["company"], meta["metric"], meta["op"], meta["years"]
        # 找该公司所有年度文档
        year_docs: dict[int, str] = {}
        for s in docs:
            m = re.match(rf"^{re.escape(company)}(20\d{{2}})年年度报告摘要\.pdf$", s)
            if m:
                year_docs[int(m.group(1))] = s
        if len(year_docs) < 2:
            return {"status": "indep_missing", "detail": f"{company} 独立年度文档不足"}
        m = re.search(r"(20\d{2})\s*[-–—~至到]\s*(20\d{2})", str(years_spec))
        if m:
            a, b = sorted((int(m.group(1)), int(m.group(2))))
            years = list(range(a, b + 1))
        elif "近三" in str(years_spec) or "3年" in str(years_spec):
            years = sorted(year_docs)[-3:]
        elif "近两" in str(years_spec) or "2年" in str(years_spec):
            years = sorted(year_docs)[-2:]
        else:
            years = sorted(year_docs)[-3:]
        series = []
        for y in years:
            src = year_docs.get(y)
            cell = _cell(docs, src, metric, y) if src else None
            if not cell:
                continue
            val = _to_yuan(cell["value"], cell["unit"])
            if val is None:
                continue
            series.append((y, val, src, cell["page"]))
        if len(series) < 2:
            return {"status": "indep_missing", "detail": f"{company} 独立序列不足：{len(series)} 年"}
        if op == "trend":
            val = series[-1][1]
            ok = _close(val, gold_val, tol) or (
                _to_yuan(gold_val, gold_unit) is not None and _close(val, _to_yuan(gold_val, gold_unit), tol)
            )
        else:
            first, last = series[0][1], series[-1][1]
            if first <= 0 or last <= 0:
                return {"status": "indep_missing", "detail": "首末期非正无法算 CAGR"}
            n = len(series) - 1
            val = (last / first) ** (1.0 / n) - 1.0
            ok = _close(val, gold_val, tol)
        if not ok:
            return {"status": "value_mismatch", "detail": f"独立 {op}={val} vs gold {gold_val}"}
        err = _check_pages(item, [(src, page) for _, _, src, page in series])
        if err:
            return {"status": "citation_mismatch", "detail": err}
        return {"status": "ok", "detail": ""}

    if kind == "compare":
        year = meta["year"]
        rows = []
        pages: list[tuple[str, int | None]] = []
        for name in meta.get("companies") or []:
            src = _company_doc(docs, name, year)
            if not src:
                return {"status": "indep_missing", "detail": f"缺 {name}{year} 独立文档"}
            op = meta.get("op") or "value"
            if op == "value":
                cell = _cell(docs, src, meta["metric"], year)
                if not cell:
                    return {"status": "indep_missing", "detail": f"{name} 缺 {meta['metric']}@{year}"}
                val = _to_yuan(cell["value"], cell["unit"])
                page = cell["page"]
            elif op == "yoy":
                cur = _cell(docs, src, meta["metric"], year)
                prev = _cell(docs, src, meta["metric"], year - 1)
                if not cur or not prev:
                    return {"status": "indep_missing", "detail": f"{name} 同比缺数"}
                a, b = _to_yuan(cur["value"], cur["unit"]), _to_yuan(prev["value"], prev["unit"])
                if a is None or b in (None, 0):
                    return {"status": "indep_missing", "detail": f"{name} 同比单位不可换算"}
                val = (a - b) / abs(b)
                page = cur["page"]
            else:  # ratio
                num = _cell(docs, src, meta["metric"], year)
                den = _cell(docs, src, meta["denominator"], year)
                if not num or not den:
                    return {"status": "indep_missing", "detail": f"{name} 占比缺数"}
                a, b = _to_yuan(num["value"], num["unit"]), _to_yuan(den["value"], den["unit"])
                if a is None or b in (None, 0):
                    return {"status": "indep_missing", "detail": f"{name} 占比单位不可换算"}
                val = a / b
                page = num["page"]
            rows.append((name, val))
            pages.append((src, page))
        if len(rows) < 2:
            return {"status": "indep_missing", "detail": "独立对比不足两家"}
        ordered = sorted(rows, key=lambda r: r[1], reverse=True)
        if ordered[0][1] == ordered[1][1]:
            return {"status": "value_mismatch", "detail": "独立对比并列，gold 却有结论"}
        winner = ordered[0][0]
        gold_winner = meta.get("winner") or (item.get("answer") or "").replace("最高", "").replace("更高", "")
        if winner != gold_winner:
            return {"status": "value_mismatch", "detail": f"独立 winner={winner} vs gold={gold_winner}"}
        err = _check_pages(item, pages)
        if err:
            return {"status": "citation_mismatch", "detail": err}
        return {"status": "ok", "detail": ""}

    if kind == "unanswerable":
        src = meta["source"]
        doc = docs.get(src)
        if not doc:
            return {"status": "indep_missing", "detail": f"缺文档 {src}"}
        text = doc.get("text") or ""
        kws = meta.get("keywords") or []
        hits = [k for k in kws if k in text]
        if hits:
            return {"status": "value_mismatch", "detail": f"独立全文出现了关键词 {hits}"}
        return {"status": "ok", "detail": ""}

    return {"status": "skipped", "detail": f"未知 kind={kind}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "eval" / "dataset_multiyear.json"))
    ap.add_argument("--corpus", default=str(ROOT / "corpus"))
    ap.add_argument("--cache", default=str(ROOT / "data" / "indep_cache.json"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "verification_report.json"))
    ap.add_argument("--out-filtered", default="", help="把校验通过的题目写成子集文件")
    ap.add_argument("--show", type=int, default=15, help="打印前 N 条不一致明细")
    args = ap.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    items = dataset.get("items") or []
    docs = extract_corpus(args.corpus, args.cache or None)
    print(f"评测集：{len(items)} 题；独立抽取文档：{len(docs)} 份")

    results = []
    by_status = Counter()
    by_cat = {}
    mismatches = []
    for it in items:
        r = verify_item(it, docs)
        status = r["status"]
        by_status[status] += 1
        cat = it.get("category")
        c = by_cat.setdefault(cat, Counter())
        c[status] += 1
        results.append({"id": it["id"], "category": cat, "question": it.get("question"),
                        "status": status, "detail": r.get("detail", "")})
        if status not in ("ok", "skipped"):
            mismatches.append(results[-1])

    total = len(items)
    ok = by_status.get("ok", 0)
    skipped = by_status.get("skipped", 0)
    checked = total - skipped
    print(f"\n== 交叉校验结果 ==")
    print(f"一致：{ok}/{checked}（{ok / checked * 100:.2f}%）  总题数 {total}")
    print("状态分布：", dict(by_status))
    for cat, cnt in sorted(by_cat.items()):
        ctot = sum(cnt.values())
        print(f"  {cat:<13} ok {cnt.get('ok', 0):>4}/{ctot:<4}  " + "  ".join(
            f"{k}={v}" for k, v in cnt.items() if k != "ok"))
    if mismatches:
        print(f"\n不一致明细（前 {min(args.show, len(mismatches))} / {len(mismatches)} 条）：")
        for m in mismatches[:args.show]:
            print(f"  [{m['status']}] {m['id']} {m['question']} → {m['detail']}")
    report = {
        "dataset": args.dataset,
        "total": total,
        "checked": checked,
        "ok": ok,
        "consistency": round(ok / checked, 4) if checked else None,
        "status_counts": dict(by_status),
        "by_category": {k: dict(v) for k, v in by_cat.items()},
        "mismatches": mismatches,
    }
    out = Path(args.out)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n报告已写入 {out}")

    if args.out_filtered:
        bad_ids = {m["id"] for m in mismatches}
        keep = [it for it in items if it["id"] not in bad_ids]
        sub = dict(dataset)
        sub["items"] = keep
        sub["name"] = dataset.get("name", "") + "（独立交叉校验通过子集）"
        sub["description"] = (dataset.get("description", "") +
                              f" 已剔除独立交叉校验不一致的 {len(bad_ids)} 题，剩余 {len(keep)} 题。")
        Path(args.out_filtered).write_text(json.dumps(sub, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"校验通过子集已写入 {args.out_filtered}（{len(keep)} 题，剔除 {len(bad_ids)} 题）")


if __name__ == "__main__":
    main()

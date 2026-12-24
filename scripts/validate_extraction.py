"""校验真实年报语料（corpus/ 下 PDF）的结构化指标提取准确率。

对每家公司调用引擎的确定性工具（lookup_metric / compute_metric），检查：
1. 5 个核心指标（营业收入 / 归母净利润 / 总资产 / 归母净资产 / 基本每股收益）是否命中，
   命中的行标签是否确实是对应指标（防止行匹配串行），单元格数值是否与引用片段一致；
2. 营业收入、归母净利润的同比增长率是否与年报摘要披露的「增减 / 同比」列一致；
3. 归母净利润占营业收入的比例是否与两个查表值自洽。

用法：
    python scripts/validate_extraction.py                # 复用切片缓存
    python scripts/validate_extraction.py --rebuild      # 用当前解析器重建缓存
    python scripts/validate_extraction.py --dump out.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finsage.config import RetrievalConfig
from finsage.graph.engine import FinSageEngine, _UNIT_TO_YUAN, _canon_label, _source_year
from finsage.ingestion.chunker import build_chunks
from finsage.ingestion.pdf_parser import parse_pdf
from finsage.models import Chunk
from finsage.numeric.parser import parse_number

DEFAULT_CACHE = os.path.join(tempfile.gettempdir(), "finsage_chunks_5y.json")

# (键, 问题里的指标名, 允许的期间写法, 行标签必须包含的关键词（规范化后）)
METRICS = [
    ("revenue", "营业收入", ("2025年",), ("营业收入",)),
    ("net_profit", "归属于上市公司股东的净利润", ("2025年",), ("归属于上市公司股东的净利润",)),
    ("total_assets", "总资产", ("2025年末", "2025年"), ("总资产",)),
    ("net_assets", "归属于上市公司股东的净资产", ("2025年末", "2025年"), ("归属于上市公司股东的净资产",)),
    ("eps", "基本每股收益", ("2025年",), ("基本每股收益",)),
]


def _chunk_one(path_str: str):
    f = Path(path_str)
    parsed = parse_pdf(f)
    return f.name, [c.to_dict() for c in build_chunks(parsed)]


def load_or_build_chunks(corpus: Path, cache: Path, rebuild: bool, workers: int = 6) -> list[Chunk]:
    if not rebuild and cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        return [Chunk(**c) for c in data["chunks"]]
    chunks: list[Chunk] = []
    files = sorted(corpus.glob("*.pdf"))
    if workers > 1 and len(files) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        got: dict[str, list[dict]] = {}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_chunk_one, str(f)) for f in files]
            for i, fut in enumerate(as_completed(futs), 1):
                name, dicts = fut.result()
                got[name] = dicts
                if i % 20 == 0 or i == len(files):
                    print(f"[{i}/{len(files)}] {name}: {len(dicts)} chunks", file=sys.stderr)
        for f in files:
            chunks.extend(Chunk(**d) for d in got.get(f.name, []))
    else:
        for i, f in enumerate(files, 1):
            parsed = parse_pdf(f)
            new = build_chunks(parsed)
            chunks.extend(new)
            print(f"[{i}/{len(files)}] {f.name}: {len(new)} chunks", file=sys.stderr)
    cache.write_text(json.dumps({"chunks": [c.to_dict() for c in chunks]}, ensure_ascii=False),
                     encoding="utf-8")
    return chunks


def _find_table(engine: FinSageEngine, cit):
    for tb in engine._table_blocks(source=cit.source):
        if tb.page == cit.page and tb.name == cit.table_name:
            return tb
    return None


def _disclosed_change(engine: FinSageEngine, cit, curr_col: str):
    """在命中行的同一张表里找披露的同比增减列，返回 (原始单元格, 值, 是否百分比) 或 None。"""
    tb = _find_table(engine, cit)
    if tb is None:
        return None
    row_idx = (cit.row or 1) - 1
    for h in tb.headers:
        if re.search(r"20\d{2}", h) or h == curr_col:
            continue
        if not any(k in h for k in ("增减", "同比", "变动", "增长")):
            continue
        raw = tb.get_cell(row_idx, h)
        v = parse_number(raw)
        if v is None:
            continue
        is_pct = "%" in raw or "%" in h or "百分比" in h or "比例" in h
        return raw, v, is_pct
    return None


def _yoy_check(engine: FinSageEngine, res: dict, metric: str, period: str, source: str):
    """把工具算出的同比与披露增减列交叉校验，返回 (status, detail)。"""
    if not res or len(res.get("citations") or []) < 2:
        return "miss", ""
    cit = res["citations"][-1]  # 同比引用的第 1 条是上期列，最后一条才是本期列
    tb = _find_table(engine, cit)
    if tb is None:
        return "bad", "找不到引用表格"
    time_cols = engine._time_columns(tb.headers)
    if cit.col not in time_cols or time_cols.index(cit.col) == 0:
        return "bad", f"引用列 {cit.col} 不是可比年度列"
    prev_col = time_cols[time_cols.index(cit.col) - 1]
    row_idx = (cit.row or 1) - 1
    curr, prev = parse_number(tb.get_cell(row_idx, cit.col)), parse_number(tb.get_cell(row_idx, prev_col))
    if curr is None or prev in (None, 0):
        return "bad", "同比引用单元格数值缺失"
    expected_pct = (curr / prev - 1) * 100
    expected_abs = curr - prev
    disc = _disclosed_change(engine, cit, cit.col)
    if disc is None:
        return "ok", "无披露增减列"
    raw, v, is_pct = disc
    computed = res["value"] * 100
    pct_ok = abs(computed - v) <= max(0.5, abs(v) * 0.01)
    abs_ok = abs(v - expected_abs) <= max(abs(expected_abs) * 0.01, 1)
    if pct_ok or abs_ok:
        return "ok", f"披露={raw}"
    return "bad", f"工具={computed:.2f}% 披露={raw}（预期 {expected_pct:.2f}%）"


def validate_company(engine: FinSageEngine, source: str) -> dict:
    year = _source_year(source) or 2025
    out: dict = {"company": Path(source).stem, "year": year, "metrics": {}, "yoy": {}, "ratio": {}}
    for key, metric, periods, must in METRICS:
        periods = tuple(p.replace("2025", str(year)) for p in periods)
        hit = None
        used_period = None
        for period in periods:
            hit = engine.lookup_metric(metric, period, source=source)
            if hit:
                used_period = period
                break
        if not hit:
            out["metrics"][key] = {"ok": False, "status": "miss", "metric": metric}
            continue
        cit = hit["citations"][0]
        tb = _find_table(engine, cit)
        label = (tb.get_cell((cit.row or 1) - 1, tb.headers[0]) if tb and tb.headers else "") or ""
        canon = _canon_label(re.sub(r"\s+", "", label))
        label_ok = any(
            k in canon or (len(canon) >= 8 and k.startswith(canon)) for k in must
        )
        value_ok = parse_number(cit.snippet) is not None and abs(parse_number(cit.snippet) - hit["value"]) < 1e-9
        status = "ok" if (label_ok and value_ok) else "bad"
        out["metrics"][key] = {
            "ok": status == "ok",
            "status": status,
            "metric": metric,
            "period": used_period,
            "value": hit["value"],
            "unit": hit["unit"],
            "text": hit["text"],
            "label": label,
            "page": cit.page,
            "table": cit.table_name,
            "row": cit.row,
            "col": cit.col,
            "snippet": cit.snippet,
            "citations": [c.to_dict() for c in hit["citations"]],
            "reason": "" if status == "ok" else (
                f"行标签不符：{label}" if not label_ok else "引用片段与数值不一致"),
        }

    for key, metric in (("revenue_yoy", "营业收入"), ("net_profit_yoy", "归属于上市公司股东的净利润")):
        res = engine.compute_metric("yoy", metric, f"{year}年", source=source)
        if not res:
            out["yoy"][key] = {"ok": False, "status": "miss", "metric": metric}
            continue
        status, detail = _yoy_check(engine, res, metric, f"{year}年", source)
        out["yoy"][key] = {
            "ok": status == "ok",
            "status": status,
            "metric": metric,
            "value": res["value"],
            "text": res["text"],
            "detail": detail,
            "citations": [c.to_dict() for c in res["citations"]],
        }

    res = engine.compute_metric("ratio", "归属于上市公司股东的净利润", f"{year}年",
                                denominator="营业收入", source=source)
    if not res:
        out["ratio"] = {"ok": False, "status": "miss"}
    else:
        np_m, rev_m = out["metrics"]["net_profit"], out["metrics"]["revenue"]
        status = "ok"
        reason = ""
        if np_m.get("ok") and rev_m.get("ok"):
            u1 = _UNIT_TO_YUAN.get(np_m["unit"], 1.0)
            u2 = _UNIT_TO_YUAN.get(rev_m["unit"], 1.0)
            expect = (np_m["value"] * u1) / (rev_m["value"] * u2)
            if abs(expect - res["value"]) > max(abs(expect) * 0.01, 1e-6):
                status, reason = "bad", f"与查表值不自洽：工具={res['value']:.4f} 预期={expect:.4f}"
        else:
            status, reason = "bad", "分子或分母查表未命中"
        out["ratio"] = {
            "ok": status == "ok",
            "status": status,
            "value": res["value"],
            "text": res["text"],
            "reason": reason,
            "citations": [c.to_dict() for c in res["citations"]],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "corpus"))
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--dump", default="")
    ap.add_argument("--company", default="", help="只校验文件名包含该关键词的公司")
    ap.add_argument("--year", default="", help="只校验指定报告年度（如 2023）")
    ap.add_argument("--workers", type=int, default=6, help="--rebuild 时并行解析 PDF 的进程数")
    args = ap.parse_args()

    chunks = load_or_build_chunks(Path(args.corpus), Path(args.cache), args.rebuild, workers=args.workers)
    engine = FinSageEngine(chunks, retrieval=RetrievalConfig(use_bm25=False, use_vector=False), use_llm=False)
    sources = [s for s in engine.sources
               if (not args.company or args.company in s)
               and (not args.year or f"{args.year}年" in s)]
    print(f"语料：{len(engine.sources)} 份文档，{len(chunks)} 个切片；本次校验 {len(sources)} 份")

    results = {}
    for i, src in enumerate(sources, 1):
        r = validate_company(engine, src)
        results[src] = r
        flags = []
        for k, m in r["metrics"].items():
            if not m["ok"]:
                flags.append(f"{k}:{m['status']}" + (f"({m.get('reason', '')[:24]})" if m.get("reason") else ""))
        for k, m in r["yoy"].items():
            if not m["ok"]:
                flags.append(f"{k}:{m['status']}" + (f"({m.get('detail', '')[:30]})" if m.get("detail") else ""))
        if not r["ratio"]["ok"]:
            flags.append("ratio:" + r["ratio"]["status"] + (f"({r['ratio'].get('reason', '')[:24]})" if r["ratio"].get("reason") else ""))
        print(f"[{i:02d}/{len(sources)}] {r['company']:<10} {'OK' if not flags else ' | '.join(flags)}")

    print("\n== 汇总 ==")
    keys = [m[0] for m in METRICS] + ["revenue_yoy", "net_profit_yoy", "ratio"]
    for k in keys:
        ok = miss = bad = 0
        for r in results.values():
            item = r["yoy"].get(k) if k in ("revenue_yoy", "net_profit_yoy") else (r["ratio"] if k == "ratio" else r["metrics"].get(k))
            if item is None:
                continue
            if item["ok"]:
                ok += 1
            elif item["status"] == "miss":
                miss += 1
            else:
                bad += 1
        print(f"{k:<16} ok {ok:>2}  miss {miss:>2}  bad {bad:>2}  / {len(results)}")
    total_ok = sum(1 for r in results.values() if all(
        [m["ok"] for m in r["metrics"].values()] + [m["ok"] for m in r["yoy"].values()] + [r["ratio"]["ok"]]
    ))
    print(f"全部 9 项均通过的文档：{total_ok}/{len(results)}")
    by_year: dict[int, list[bool]] = {}
    for r in results.values():
        y = r.get("year") or 0
        ok = all([m["ok"] for m in r["metrics"].values()] + [m["ok"] for m in r["yoy"].values()] + [r["ratio"]["ok"]])
        by_year.setdefault(y, []).append(ok)
    for y in sorted(by_year):
        oks = by_year[y]
        print(f"  {y} 年：{sum(oks)}/{len(oks)} 份全部通过")

    if args.dump:
        Path(args.dump).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"明细已写入 {args.dump}")


if __name__ == "__main__":
    main()

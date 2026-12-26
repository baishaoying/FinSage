"""用 LLM 对独立交叉校验不一致的题目做第三方裁定。

背景：eval/verification_report.json 中有 558 题在「路径 A（索引抽取，即 gold）」与
「路径 B（independent_extract 第二路径）」之间不一致（indep_missing / citation_mismatch /
value_mismatch），此前未人工裁定。本脚本把每题的「题目 + gold 答案与引用 + 路径 B 结果 +
索引原文切片」交给 LLM（默认 qwen3.8-flash），逐题判定 gold 是否得到原文支持。

输出 eval/adjudication_report.json：
- summary：按状态 / 类别的裁定分布、token 用量；
- items：逐题 verdict 与不超过 50 字的理由。

用法：
    python scripts/adjudicate_disagreements.py --model qwen3.8-flash --workers 8
    python scripts/adjudicate_disagreements.py --limit 20 --show 5      # 冒烟
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finsage.config import LLMConfig  # noqa: E402
from finsage.llm import LLMClient  # noqa: E402

SYSTEM_PROMPT = """你是严谨的上市公司年报数据核对员。你会看到一道评测题的：
- 「gold 答案」：系统抽取路径 A 给出的答案、数值、单位与引用位置；
- 「路径 B 结果」：独立第二抽取路径的交叉校验状态与它抽到的单元格；
- 「原文片段」：从年报摘要 PDF 抽取出的表格/正文切片。

请只依据原文片段判断 gold 答案是否得到原文支持，不要使用片段之外的知识。

只输出一个 JSON 对象，不要输出任何其他文字：
{"verdict": "...", "reason": "不超过 50 字的依据"}

verdict 只能取以下值之一：
- 状态 indep_missing（路径 B 没抽到）：gold_correct（原文支持 gold）/ gold_wrong（原文不支持或 gold 数值/结论有误）/ unclear（片段不足，无法判断）
- 状态 citation_mismatch（数值一致、引用位置不一致）：gold_correct（gold 引用位置与原文一致，或属可接受的同值多处引用）/ gold_wrong（gold 引用位置明显错误）/ unclear
- 状态 value_mismatch（两路数值/结论不一致）：gold_correct（原文支持 gold）/ indep_correct（原文支持路径 B）/ both_wrong（原文都不支持）/ unclear
"""

VERDICTS = {
    "indep_missing": {"gold_correct", "gold_wrong", "unclear"},
    "citation_mismatch": {"gold_correct", "gold_wrong", "unclear"},
    "value_mismatch": {"gold_correct", "indep_correct", "both_wrong", "unclear"},
}


def _load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_chunks(path: str | Path) -> dict[tuple[str, int], list[dict]]:
    data = _load_json(path)
    by: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for ch in data.get("chunks", []):
        page = ch.get("page")
        if page is None:
            continue
        by[(ch.get("source"), int(page))].append(ch)
    return by


def _indep_sources(item: dict) -> list[tuple[str, list[str], list[int]]]:
    """返回路径 B 需要查看的 (source, metrics, years) 列表。"""
    meta = item.get("meta") or {}
    kind = meta.get("kind")
    metrics = [m for m in (meta.get("metric"), meta.get("denominator")) if m]
    year = meta.get("year")
    years = [int(year)] if year else []
    if kind == "yoy" and year:
        years = [int(year) - 1, int(year)]
    if kind == "compare":
        out = []
        for name in meta.get("companies") or []:
            src = f"{name}{year}年年度报告摘要.pdf"
            out.append((src, metrics, years))
        return out
    src = meta.get("source")
    if not src:
        return []
    if kind == "trend":
        # 趋势题的源文档按公司年份命名，正文里会给出公司名与年份区间
        comp = meta.get("company") or ""
        return [(src, metrics, [])] if src else [(comp, metrics, [])]
    return [(src, metrics, years)]


def _indep_cells(item: dict, docs: dict[str, dict]) -> tuple[dict, list[str]]:
    """整理路径 B 抽到的相关单元格与全文命中片段。"""
    cells: dict[str, dict] = {}
    hits: list[str] = []
    for src, metrics, years in _indep_sources(item):
        doc = docs.get(src)
        if not doc:
            cells[src] = {"_missing_doc": True}
            continue
        got: dict[str, Any] = {}
        for m in metrics:
            series = (doc.get("metrics") or {}).get(m)
            if not series:
                got[m] = None
                continue
            if years:
                got[m] = {str(y): series.get(str(y)) for y in years if str(y) in series}
            else:
                got[m] = series
        cells[src] = got
        text = doc.get("text") or ""
        for m in metrics:
            for mt in list(re.finditer(re.escape(m), text))[:2]:
                a, b = max(0, mt.start() - 90), min(len(text), mt.end() + 160)
                hits.append(f"[{src} 路径B全文] …{text[a:b].replace(chr(10), ' / ')}…")
    return cells, hits


def _evidence(item: dict, chunks_by: dict[tuple[str, int], list[dict]], docs: dict[str, dict],
              max_chars: int = 3800) -> str:
    """按 gold 引用页 + 路径 B 命中页拼原文片段；没有页码时按指标名回退检索。"""
    pages_by_src: dict[str, set[int]] = defaultdict(set)
    for c in item.get("citations") or []:
        if c.get("source") and c.get("page") is not None:
            pages_by_src[c["source"]].add(int(c["page"]))
    for src, metrics, years in _indep_sources(item):
        doc = docs.get(src)
        if not doc:
            continue
        for m in metrics:
            series = (doc.get("metrics") or {}).get(m) or {}
            for y, cell in series.items():
                if (not years or int(y) in years) and cell.get("page") is not None:
                    pages_by_src[src].add(int(cell["page"]))

    blocks: list[str] = []
    for src, pages in pages_by_src.items():
        for pg in sorted(pages):
            for ch in chunks_by.get((src, pg), []):
                txt = (ch.get("text") or "").strip()
                if not txt:
                    continue
                tag = f"【{src} 第{pg}页 {ch.get('table_name') or '正文'}】"
                blocks.append(tag + "\n" + txt[:1800])

    # 回退：引用页没有任何切片时，在源文档里按指标名找最相关的切片
    if not blocks:
        meta = item.get("meta") or {}
        keywords = [k for k in (meta.get("metric"), meta.get("denominator"), meta.get("company")) if k]
        if not keywords:
            keywords = [m for m in re.findall(r"[\u4e00-\u9fa5]{2,8}", item.get("question") or "")]
        for (src, pg), chs in chunks_by.items():
            if not any(k in (c.get("text") or "") for c in chs for k in keywords[:2]):
                continue
            for ch in chs:
                txt = (ch.get("text") or "").strip()
                if txt and any(k in txt for k in keywords[:2]):
                    tag = f"【{src} 第{pg}页 {ch.get('table_name') or '正文'}】"
                    blocks.append(tag + "\n" + txt[:1800])
            if len(blocks) >= 3:
                break

    joined = "\n---\n".join(blocks) if blocks else "（索引中没有找到该题引用页的原文切片）"
    if len(joined) > max_chars:
        joined = joined[:max_chars] + "\n…（原文过长，已截断）"
    return joined


def _user_prompt(item: dict, mismatch: dict, chunks_by: dict, docs: dict) -> str:
    meta = item.get("meta") or {}
    status = mismatch["status"]
    cells, hits = _indep_cells(item, docs)
    citations = json.dumps(item.get("citations") or [], ensure_ascii=False)
    parts = [
        f"【题目】{item.get('question')}",
        f"【题型】category={item.get('category')}  kind={meta.get('kind')}",
        f"【gold 答案】{item.get('answer')}（answer_value={item.get('answer_value')}, unit={item.get('unit')}）",
        f"【gold 引用】{citations}",
        f"【路径 B 交叉校验】status={status}；detail={mismatch.get('detail')}",
        f"【路径 B 抽到的相关单元格】{json.dumps(cells, ensure_ascii=False)}",
    ]
    if hits:
        parts.append("【路径 B 全文命中片段】\n" + "\n".join(hits[:4]))
    parts.append("【原文片段】\n" + _evidence(item, chunks_by, docs))
    parts.append(f"请按系统提示只输出 JSON（verdict 取值：{' / '.join(sorted(VERDICTS.get(status, set())))}）。")
    return "\n\n".join(parts)


def _parse_verdict(content: str | None, status: str) -> tuple[str | None, str]:
    if not content:
        return None, ""
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    obj = None
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            obj = None
    if isinstance(obj, dict):
        verdict = str(obj.get("verdict") or "").strip().lower()
        reason = str(obj.get("reason") or "").strip()
        allowed = VERDICTS.get(status, set())
        if verdict in allowed:
            return verdict, reason[:120]
    m = re.search(r'"?verdict"?\s*[:：]\s*"?([a-z_]+)', text)
    if m and m.group(1) in VERDICTS.get(status, set()):
        return m.group(1), text[:120]
    return None, text[:120]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "eval" / "dataset_multiyear.json"))
    ap.add_argument("--report", default=str(ROOT / "eval" / "verification_report.json"))
    ap.add_argument("--index", default=str(ROOT / "index" / "store_5y.json"))
    ap.add_argument("--cache", default=str(ROOT / "data" / "indep_cache.json"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "adjudication_report.json"))
    ap.add_argument("--model", default="qwen3.8-flash")
    ap.add_argument("--base-url", default="", help="默认取 LLM_BASE_URL / settings")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="只裁定前 N 条（冒烟用）")
    ap.add_argument("--show", type=int, default=12)
    args = ap.parse_args()

    dataset = _load_json(args.dataset)
    items = {it["id"]: it for it in dataset.get("items", [])}
    report = _load_json(args.report)
    mismatches = list(report.get("mismatches") or [])
    if args.limit:
        mismatches = mismatches[: args.limit]
    chunks_by = _load_chunks(args.index)
    docs = (_load_json(args.cache) or {}).get("docs") or {}
    print(f"待裁定：{len(mismatches)} 题；索引切片页 {len(chunks_by)}；路径 B 文档 {len(docs)}；模型 {args.model}")

    cfg = LLMConfig(model=args.model, base_url=args.base_url or None, temperature=0.0, timeout=90.0)
    client = LLMClient(cfg)
    if not client.enabled:
        print("未配置 LLM_API_KEY，无法裁定")
        sys.exit(1)

    lock = threading.Lock()
    done = 0
    t0 = time.time()

    def judge(mismatch: dict) -> dict:
        nonlocal done
        item = items.get(mismatch["id"])
        if not item:
            return {**mismatch, "verdict": "missing_item", "reason": "数据集里找不到该题"}
        prompt = _user_prompt(item, mismatch, chunks_by, docs)
        verdict, reason = None, ""
        for attempt in range(3):
            content = client.chat([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ])
            verdict, reason = _parse_verdict(content, mismatch["status"])
            if verdict:
                break
        with lock:
            done += 1
            if done % 50 == 0 or done == len(mismatches):
                el = time.time() - t0
                print(f"  进度 {done}/{len(mismatches)}  {el:.0f}s  ({el / done:.1f}s/题)", flush=True)
        return {
            "id": item["id"],
            "category": item.get("category"),
            "kind": (item.get("meta") or {}).get("kind"),
            "question": item.get("question"),
            "gold_answer": item.get("answer"),
            "status": mismatch["status"],
            "detail": mismatch.get("detail", ""),
            "verdict": verdict or "unparsed",
            "reason": reason,
        }

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(judge, m) for m in mismatches]
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["id"])

    verdict_counts = Counter(r["verdict"] for r in results)
    by_status: dict[str, dict[str, int]] = {}
    for status in ("indep_missing", "citation_mismatch", "value_mismatch"):
        c = Counter(r["verdict"] for r in results if r["status"] == status)
        by_status[status] = {"total": sum(c.values()), **dict(c)}
    by_category: dict[str, dict[str, int]] = {}
    for r in results:
        by_category.setdefault(r["category"], {})
        by_category[r["category"]][r["verdict"]] = by_category[r["category"]].get(r["verdict"], 0) + 1

    usage = dict(client.usage)
    out = {
        "dataset": args.dataset,
        "verification_report": args.report,
        "model": args.model,
        "base_url": cfg.base_url or "",
        "adjudicated": len(results),
        "verdict_counts": dict(verdict_counts),
        "by_status": by_status,
        "by_category": by_category,
        "llm_usage": usage,
        "elapsed_s": round(time.time() - t0, 1),
        "items": results,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n== LLM 裁定结果 ==")
    print(f"已裁定 {len(results)} 题，用时 {out['elapsed_s']}s，LLM 调用 {usage.get('calls', 0)} 次，"
          f"tokens {usage.get('total_tokens', 0):,}")
    print("裁定分布：", dict(verdict_counts))
    for status, cnt in by_status.items():
        detail = "  ".join(f"{k}={v}" for k, v in cnt.items() if k != "total")
        print(f"  {status:<18} total={cnt['total']:<4} {detail}")
    print("\n样例：")
    for r in results[: args.show]:
        print(f"  [{r['status']} → {r['verdict']}] {r['id']} {r['question']} | {r['reason'][:60]}")
    print(f"\n报告已写入 {out_path}")


if __name__ == "__main__":
    main()

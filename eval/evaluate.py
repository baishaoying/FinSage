"""FinSage 评测脚本：分类准确率 + 引用溯源（页/表级 & 单元格级）。

用法：
    python eval/evaluate.py --doc sample_data/demo_report.md --dataset eval/dataset.json
    python eval/evaluate.py --doc corpus/贵州茅台2025年年度报告摘要.pdf --dataset eval/dataset_maotai2025.json

判定口径（严格版）：
- numeric/calc：只比对引擎给出的结构化答案值 answer_value（LLM/抽取式答案退化为只看首行数值），
  不再用"全文任意一个数字命中即算对"；容差为相对误差。
- factual：归一化后包含 gold 答案（或 aliases），否则用字符 bigram F1 >= 0.7 判定。
- unanswerable：必须拒答（mode == abstain）才算对。
- citation：gold 的每一条引用坐标都要被预测引用覆盖；单元格级还要求 row/col 完全一致。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finsage.agent import FinSageAgent
from finsage.config import LLMConfig, RetrievalConfig
from finsage.graph import FinSageEngine
from finsage.graph.engine import _UNIT_TO_YUAN
from finsage.models import Answer, Citation, QAGold
from finsage.numeric.parser import extract_numbers

FACTUAL_F1_THRESHOLD = 0.7
CATEGORIES = ("numeric", "calc", "factual", "compare", "unanswerable")

_COMPARE_DIRECTIONS = {
    "最高": ("最高", "更高", "高于", "最大", "最多"),
    "最低": ("最低", "更低", "低于", "最小", "最少"),
    "更高": ("更高", "高于", "最高"),
    "更低": ("更低", "低于", "最低"),
}


def judge_compare(ans: Answer, gold: QAGold) -> bool:
    """对比题：结论段必须点名正确的公司，并给出正确方向（更高/最高、更低/最低）。"""
    if ans.abstained:
        return False
    m = re.match(r"^(.*?)(最高|最低|更高|更低)$", (gold.answer or "").strip())
    winner, direction = (m.group(1).strip(), m.group(2)) if m else ((gold.answer or "").strip(), "最高")
    text = ans.text or ""
    concl = text.split("结论")[-1] if "结论" in text else text
    if _normalize(winner) not in _normalize(concl):
        return False
    return any(w in concl for w in _COMPARE_DIRECTIONS.get(direction, ("最高", "更高")))


def _normalize(text: str) -> str:
    s = re.sub(r"[\s，。、；：:,.;!?！？\"'“”‘’（）()《》\[\]【】%]", "", text or "").lower()
    # LLM 回答常带 Markdown 强调标记，不应影响事实题匹配
    return re.sub(r"[*#`~|]", "", s)


def _bigrams(text: str) -> Counter:
    s = _normalize(text)
    if len(s) < 2:
        return Counter(s)
    return Counter(s[i : i + 2] for i in range(len(s) - 1))


def _bigram_f1(pred: str, gold: str) -> float:
    p, g = _bigrams(pred), _bigrams(gold)
    if not p or not g:
        return 0.0
    overlap = sum((p & g).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(p.values())
    recall = overlap / sum(g.values())
    return 2 * precision * recall / (precision + recall)


def _close(pred: float, target: float, tolerance: float) -> bool:
    return abs(pred - target) <= max(abs(target) * tolerance, 1e-6)


def judge_numeric(ans: Answer, gold: QAGold) -> bool:
    """数值题：只认主答案值，不允许用正文里顺带出现的数字蒙混过关。"""
    if gold.answer_value is None or ans.abstained:
        return False
    target = gold.answer_value
    candidates = [target, target * 100] if gold.unit == "%" else [target]
    if ans.answer_value is not None:
        if any(_close(ans.answer_value, c, gold.tolerance) for c in candidates):
            return True
        # 同一数值可能以不同金额单位披露（元 / 千元 / 万元 / 百万元…）：统一换算到元再比较
        gf = _UNIT_TO_YUAN.get(gold.unit)
        af = _UNIT_TO_YUAN.get(ans.answer_unit)
        if gf and af:
            return any(_close(ans.answer_value * af, c * gf, gold.tolerance) for c in candidates)
        return False
    first_line = ans.text.strip().splitlines()[0] if ans.text.strip() else ""
    return any(_close(v, c, gold.tolerance) for v in extract_numbers(first_line) for c in candidates)


def judge_factual(ans: Answer, gold: QAGold) -> bool:
    """事实题：归一化包含（含 aliases）或字符 bigram F1 达标。"""
    if ans.abstained:
        return False
    pred = _normalize(ans.text)
    for a in [gold.answer, *gold.aliases]:
        na = _normalize(a)
        if na and na in pred:
            return True
    return _bigram_f1(ans.text, gold.answer) >= FACTUAL_F1_THRESHOLD


def _cite_match(pred: Citation, want: dict, strict_cell: bool) -> bool:
    if pred.source != want.get("source"):
        return False
    if want.get("page") is not None and pred.page != want["page"]:
        return False
    if want.get("table_name") and pred.table_name != want["table_name"]:
        return False
    if strict_cell:
        if want.get("row") is not None and pred.row != want["row"]:
            return False
        if want.get("col") is not None and pred.col != want["col"]:
            return False
    return True


def judge_citation(ans: Answer, gold: QAGold, strict_cell: bool = True) -> bool:
    """gold 的每条引用都要被预测引用覆盖（strict_cell 时校验 row/col）。"""
    if not gold.citations:
        return True
    if not ans.citations:
        return False
    return all(any(_cite_match(p, w, strict_cell) for p in ans.citations) for w in gold.citations)


def judge_abstention(ans: Answer, gold: QAGold) -> bool:
    return ans.abstained


def _acc(rows: list[dict]) -> float | None:
    if not rows:
        return None
    return round(sum(1 for r in rows if r["correct"]) / len(rows), 4)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def _stratified_sample(golds: list[QAGold], n: int, seed: int) -> list[QAGold]:
    """按类别分层抽样 n 题（保持原顺序），用于大规模评测集上跑 LLM/Agent 子集。"""
    rng = random.Random(seed)
    by_cat: dict[str, list[QAGold]] = {}
    for g in golds:
        by_cat.setdefault(g.category, []).append(g)
    total = len(golds)
    cats = list(by_cat)
    quotas = {c: min(len(by_cat[c]), max(1, int(round(n * len(by_cat[c]) / total)))) for c in cats}
    while sum(quotas.values()) > n:
        c = max(cats, key=lambda x: quotas[x])
        if quotas[c] <= 1:
            break
        quotas[c] -= 1
    while sum(quotas.values()) < n:
        cands = [c for c in cats if quotas[c] < len(by_cat[c])]
        if not cands:
            break
        c = max(cands, key=lambda x: len(by_cat[x]) - quotas[x])
        quotas[c] += 1
    picked: list[QAGold] = []
    for c in cats:
        picked.extend(rng.sample(by_cat[c], quotas[c]))
    order = {g.id: i for i, g in enumerate(golds)}
    picked.sort(key=lambda g: order.get(g.id, 0))
    return picked


def evaluate(
    doc: str | None,
    dataset: str,
    engine: FinSageEngine | None = None,
    retrieval: RetrievalConfig | None = None,
    llm: LLMConfig | None = None,
    use_llm: bool | None = None,
    agent: bool = False,
    max_rounds: int | None = None,
    verbose: bool = True,
    quiet: bool = False,
    sample: int | None = None,
    seed: int = 42,
    index_path: str | None = None,
) -> dict:
    if engine is None:
        loaded = False
        if index_path and Path(index_path).exists():
            engine = FinSageEngine.load_index(index_path)
            if use_llm is False:
                engine.llm = None
            loaded = True
        if not loaded:
            engine = FinSageEngine(retrieval=retrieval or RetrievalConfig(), llm=llm, use_llm=use_llm)
            if doc:
                # 支持多文档：--doc "a.pdf,b.pdf" 或 --doc-dir corpus（多公司对比评测）
                docs = doc if isinstance(doc, (list, tuple)) else str(doc).split(",")
                for d in [x.strip() for x in docs if x and x.strip()]:
                    engine.ingest_file(d)
            if index_path:
                engine.save_index(index_path)
    if use_llm is True and engine.llm is None and not quiet:
        print("[warn] 未配置 LLM_API_KEY / --api-key，LLM 未启用，仍走抽取式问答。")
    runner: FinSageAgent | None = None
    if agent:
        runner = FinSageAgent(engine, max_rounds=max_rounds)
    data = json.loads(Path(dataset).read_text(encoding="utf-8"))
    from dataclasses import fields as _dc_fields
    _qa_fields = {f.name for f in _dc_fields(QAGold)}
    golds = [QAGold(**{k: v for k, v in item.items() if k in _qa_fields}) for item in data["items"]]
    total_items = len(golds)
    if sample and 0 < sample < len(golds):
        golds = _stratified_sample(golds, sample, seed)

    usage_before = dict(engine.llm.usage) if engine.llm is not None else None
    results: list[dict] = []
    for g in golds:
        t0 = time.perf_counter()
        ans = runner.run(g.question) if runner is not None else engine.answer(g.question)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        category = g.category
        if g.meta.get("kind") == "compare":
            category = "compare"
        if category == "unanswerable":
            correct = judge_abstention(ans, g)
            metric = "abstention"
        elif category == "compare":
            correct = judge_compare(ans, g)
            metric = "compare"
        elif g.answer_value is not None:
            correct = judge_numeric(ans, g)
            metric = "numeric"
        else:
            correct = judge_factual(ans, g)
            metric = "factual"
        answerable = category != "unanswerable"
        results.append({
            "id": g.id,
            "category": category,
            "question": g.question,
            "gold": g.answer,
            "pred": ans.text[:240],
            "mode": ans.mode,
            "answer_value": ans.answer_value,
            "correct": bool(correct),
            "metric": metric,
            "citation_page_ok": judge_citation(ans, g, strict_cell=False) if answerable else None,
            "citation_cell_ok": judge_citation(ans, g, strict_cell=True) if answerable else None,
            "citations": [c.format() for c in ans.citations],
            "latency_ms": latency_ms,
            "agent": dict(runner.last_run_stats) if runner is not None else None,
        })

    agent_summary: dict = {}
    if runner is not None:
        per = [r["agent"] for r in results if r.get("agent")]
        tools: Counter = Counter()
        for st in per:
            tools.update(st.get("tools") or {})
        rounds = [int(st.get("rounds", 0)) for st in per]
        agent_summary = {
            "total_tool_calls": sum(int(st.get("tool_calls", 0)) for st in per),
            "tools": dict(tools),
            "multi_round_questions": sum(1 for n in rounds if n > 1),
            "parallel_rounds": sum(int(st.get("parallel_rounds", 0)) for st in per),
            "avg_rounds": round(sum(rounds) / len(rounds), 2) if rounds else 0.0,
            "max_rounds_used": max(rounds) if rounds else 0,
            "cache_hits": sum(int(st.get("cache_hits", 0)) for st in per),
            "repeat_calls": sum(int(st.get("repeat_calls", 0)) for st in per),
            "compressed_chars": sum(int(st.get("compressed_chars", 0)) for st in per),
        }

    answerable_rows = [r for r in results if r["category"] != "unanswerable"]
    cell_rows = [r for r in results if r["category"] in ("numeric", "calc")]
    numeric_rows = [r for r in results if r["category"] in ("numeric", "calc")]
    by_cat = {cat: _acc([r for r in results if r["category"] == cat]) for cat in CATEGORIES}
    by_cat = {k: v for k, v in by_cat.items() if v is not None}
    latencies = [r["latency_ms"] for r in results]
    llm_usage: dict[str, int] = {}
    if engine.llm is not None and usage_before is not None:
        llm_usage = {k: engine.llm.usage.get(k, 0) - usage_before.get(k, 0) for k in engine.llm.usage}

    summary = {
        "dataset": data.get("name", ""),
        "document": (",".join(doc) if isinstance(doc, (list, tuple)) else doc) or data.get("source_document", ""),
        "pipeline": "agent" if agent else ("llm" if engine.llm is not None else "extractive"),
        "total": len(results),
        "dataset_total": total_items,
        "sampled": len(results) < total_items,
        "overall_accuracy": _acc(results),
        "answer_accuracy": _acc(answerable_rows),
        "accuracy_by_category": by_cat,
        "numeric_accuracy": _acc(numeric_rows),
        "factual_accuracy": _acc([r for r in results if r["category"] == "factual"]),
        "abstention_accuracy": _acc([r for r in results if r["category"] == "unanswerable"]),
        "citation_accuracy": (
            round(sum(1 for r in answerable_rows if r["citation_page_ok"]) / len(answerable_rows), 4)
            if answerable_rows else None
        ),
        "citation_cell_accuracy": (
            round(sum(1 for r in cell_rows if r["citation_cell_ok"]) / len(cell_rows), 4)
            if cell_rows else None
        ),
        "modes": dict(Counter(r["mode"] for r in results)),
        "latency_ms": {
            "mean": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
            "p50": round(_percentile(latencies, 0.5), 1),
            "p95": round(_percentile(latencies, 0.95), 1),
            "total": round(sum(latencies), 1),
        },
        "llm_usage": llm_usage,
        "agent_stats": agent_summary,
        "results": results,
    }

    if not quiet:
        print(f"数据集：{summary['dataset']}")
        print(f"文档：{summary['document']}")
        if summary["sampled"]:
            print(f"抽样：分层抽取 {summary['total']}/{total_items} 题（seed={seed}）")
        ans_txt = f"{summary['answer_accuracy']:.1%}" if summary["answer_accuracy"] is not None else "—（无此类题目）"
        print(f"总题数：{summary['total']} | 总准确率：{summary['overall_accuracy']:.1%} | "
              f"可回答题准确率：{ans_txt}")
        cat_txt = " | ".join(f"{k} {v:.1%}" for k, v in by_cat.items())
        print(f"分类准确率：{cat_txt}")
        cit_page = f"{summary['citation_accuracy']:.1%}" if summary["citation_accuracy"] is not None else "—"
        cit_cell = f"{summary['citation_cell_accuracy']:.1%}" if summary["citation_cell_accuracy"] is not None else "—"
        print(f"引用溯源：页/表级 {cit_page} | 单元格级(row/col) {cit_cell}")
        mode_txt = " | ".join(f"{k} {v}" for k, v in sorted(summary["modes"].items()))
        print(f"回答模式：{mode_txt}")
        lat = summary["latency_ms"]
        print(f"耗时：平均 {lat['mean'] / 1000:.2f}s/题 | p50 {lat['p50'] / 1000:.2f}s | "
              f"p95 {lat['p95'] / 1000:.2f}s | 总计 {lat['total'] / 1000:.1f}s")
        if llm_usage.get("calls", 0) or llm_usage.get("failures", 0):
            print(f"LLM：调用 {llm_usage.get('calls', 0)} 次（失败 {llm_usage.get('failures', 0)}）| "
                  f"tokens {llm_usage.get('total_tokens', 0):,}（prompt {llm_usage.get('prompt_tokens', 0):,} / "
                  f"completion {llm_usage.get('completion_tokens', 0):,}）")
        if agent_summary:
            tools_txt = " / ".join(f"{k} {v}" for k, v in sorted(agent_summary["tools"].items())) or "无"
            extra = []
            if agent_summary.get("cache_hits"):
                extra.append(f"缓存命中 {agent_summary['cache_hits']}（重复调用 {agent_summary['repeat_calls']}）")
            if agent_summary.get("compressed_chars"):
                extra.append(f"历史压缩 {agent_summary['compressed_chars']:,} 字符")
            extra_txt = f" | {' | '.join(extra)}" if extra else ""
            print(f"Agent：工具调用 {agent_summary['total_tool_calls']} 次（{tools_txt}）| "
                  f"多轮题 {agent_summary['multi_round_questions']} | 并行轮 {agent_summary['parallel_rounds']} | "
                  f"平均 {agent_summary['avg_rounds']} 轮/题（最多 {agent_summary['max_rounds_used']} 轮）{extra_txt}")
        print("-" * 88)
    if verbose and not quiet:
        for r in results:
            mark = "OK" if r["correct"] else "XX"
            if r["category"] == "unanswerable":
                cmark = "--"
            else:
                cmark = "引用OK" if r["citation_cell_ok"] else ("引用页OK" if r["citation_page_ok"] else "引用XX")
            print(f"[{mark}|{cmark}] {r['id']}({r['category']}) {r['question']}")
            print(f"    标准：{r['gold']}")
            pred_txt = " / ".join(ln.strip() for ln in r["pred"].splitlines() if ln.strip())
            print(f"    预测：{pred_txt}  [mode={r['mode']}]")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="FinSage 财报问答评测")
    ap.add_argument("--doc", default="sample_data/demo_report.md", help="语料文档（PDF/Markdown）；多文档用逗号分隔，如 --doc \"a.pdf,b.pdf\"")
    ap.add_argument("--doc-dir", default=None, help="语料目录：加载目录下全部 PDF/Markdown（如 --doc-dir corpus 用于 74 家年报大规模评测）")
    ap.add_argument("--dataset", default="eval/dataset.json", help="评测集 JSON")
    ap.add_argument("--out", default=None, help="输出报告 JSON 路径")
    ap.add_argument("--brief", action="store_true", help="只打印汇总指标，不打印逐题明细")
    ap.add_argument("--llm", dest="use_llm", action="store_true", default=None,
                    help="启用 LLM 生成（默认：配置了 LLM_API_KEY 就启用）")
    ap.add_argument("--no-llm", dest="use_llm", action="store_false", help="强制关闭 LLM，走纯抽取式")
    ap.add_argument("--agent", action="store_true", help="启用 Agentic RAG（LLM function calling + 多轮/并行工具 + LangGraph 状态机）")
    ap.add_argument("--max-rounds", type=int, default=None, help="Agent 最多执行几轮工具调用（默认 AGENT_MAX_ROUNDS=3；1 = 单轮）")
    ap.add_argument("--repeat", type=int, default=1, help="重复评测 N 次（统计多次运行的准确率与延迟稳定性）")
    ap.add_argument("--sample", type=int, default=None, help="按类别分层抽样 N 题（大规模评测集上跑 LLM/Agent 子集，如 --sample 120）")
    ap.add_argument("--seed", type=int, default=42, help="抽样随机种子（默认 42）")
    ap.add_argument("--index", default=None, help="索引缓存路径：存在则直接加载（跳过 PDF 解析），否则构建后保存")
    ap.add_argument("--api-key", default=None, help="临时覆盖 LLM_API_KEY（也可用环境变量）")
    ap.add_argument("--base-url", default=None, help="临时覆盖 LLM_BASE_URL（OpenAI 兼容端点）")
    ap.add_argument("--model", default=None, help="临时覆盖 LLM_MODEL")
    args = ap.parse_args()
    llm_cfg = None
    if any(x is not None for x in (args.api_key, args.base_url, args.model)):
        llm_cfg = LLMConfig(api_key=args.api_key, base_url=args.base_url, model=args.model)

    doc_arg: str | list[str] = args.doc
    if args.doc_dir:
        d = Path(args.doc_dir)
        if not d.is_dir():
            raise SystemExit(f"[error] 语料目录不存在：{d}")
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in (".pdf", ".md", ".txt"))
        if not files:
            raise SystemExit(f"[error] 目录下没有 PDF/Markdown 文件：{d}")
        doc_arg = [str(p) for p in files]
    if args.repeat > 1:
        runs = []
        for i in range(args.repeat):
            summary = evaluate(doc_arg, args.dataset, llm=llm_cfg, use_llm=args.use_llm,
                               agent=args.agent, max_rounds=args.max_rounds, quiet=True,
                               sample=args.sample, seed=args.seed, index_path=args.index)
            runs.append(summary)
            print(f"run {i + 1}/{args.repeat}: 总准确率 {summary['overall_accuracy']:.1%} | "
                  f"平均耗时 {summary['latency_ms']['mean'] / 1000:.2f}s/题 | tokens {summary['llm_usage'].get('total_tokens', 0):,}")
        accs = [r["overall_accuracy"] for r in runs]
        mean_acc = sum(accs) / len(accs)
        std_acc = (sum((a - mean_acc) ** 2 for a in accs) / len(accs)) ** 0.5
        mean_lat = sum(r["latency_ms"]["mean"] for r in runs) / len(runs)
        total_tokens = sum(r["llm_usage"].get("total_tokens", 0) for r in runs)
        total_calls = sum(r["llm_usage"].get("calls", 0) for r in runs)
        print(f"== {args.repeat} 次汇总：准确率 {mean_acc:.1%} ± {std_acc:.1%} | "
              f"平均耗时 {mean_lat / 1000:.2f}s/题 | LLM 调用 {total_calls} 次 | tokens {total_tokens:,}")
        if args.out:
            Path(args.out).write_text(json.dumps({"runs": runs, "mean_accuracy": mean_acc, "std_accuracy": std_acc},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"报告已写入 {args.out}")
        return

    try:
        summary = evaluate(doc_arg, args.dataset, llm=llm_cfg, use_llm=args.use_llm,
                           agent=args.agent, max_rounds=args.max_rounds, verbose=not args.brief,
                           sample=args.sample, seed=args.seed, index_path=args.index)
    except ValueError as exc:  # 例如 --agent 但未配置 LLM
        raise SystemExit(f"[error] {exc}")
    if args.out:
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"报告已写入 {args.out}")


if __name__ == "__main__":
    main()

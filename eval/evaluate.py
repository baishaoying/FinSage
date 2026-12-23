"""FinSage 评测脚本：数值准确率、引用溯源准确率、召回命中率。

用法：
    python eval/evaluate.py --doc sample_data/demo_report.md --dataset eval/dataset.json

零第三方依赖（rapidfuzz 可选，用于文字答案模糊匹配）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finsage.graph import FinSageEngine
from finsage.models import QAGold
from finsage.numeric.parser import extract_numbers


def _text_similarity(a: str, b: str) -> float:
    try:
        from rapidfuzz import fuzz
        return fuzz.partial_ratio(a, b) / 100.0
    except ImportError:
        sa, sb = set(a), set(b)
        return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


def _numeric_correct(pred_text: str, gold: QAGold) -> bool:
    """数值题：预测文本中是否存在与标准答案在容差内的数值。"""
    if gold.answer_value is None:
        return False
    target = gold.answer_value
    # 同时匹配百分比形式（0.25 <-> 25%）
    candidates = [target, target * 100] if gold.unit == "%" else [target]
    preds = extract_numbers(pred_text)
    for p in preds:
        for c in candidates:
            if abs(p - c) <= max(abs(c) * gold.tolerance, 1e-6):
                return True
    return gold.answer in pred_text


def _citation_correct(citations: list, gold: QAGold) -> bool:
    """引用题：预测引用是否覆盖标准答案的来源/表格/页码。"""
    if not citations:
        return False
    for want in gold.citations:
        for got in citations:
            if got.source != want.get("source"):
                continue
            if want.get("page") is not None and got.page != want["page"]:
                continue
            if want.get("table_name") and got.table_name != want["table_name"]:
                continue
            return True
    return False


def evaluate(doc: str, dataset: str, top_k: int = 8, verbose: bool = True) -> dict:
    engine = FinSageEngine()
    engine.ingest_file(doc)
    data = json.loads(Path(dataset).read_text(encoding="utf-8"))
    golds = [QAGold(**item) for item in data["items"]]

    results = []
    for g in golds:
        ans = engine.answer(g.question)
        if g.answer_value is not None:
            correct = _numeric_correct(ans.text, g)
            metric = "numeric"
        else:
            correct = _text_similarity(ans.text, g.answer) >= 0.6 or g.answer in ans.text
            metric = "factual"
        cit_ok = _citation_correct(ans.citations, g)
        results.append({
            "id": g.id,
            "question": g.question,
            "gold": g.answer,
            "pred": ans.text[:200],
            "numeric_or_factual": correct,
            "citation": cit_ok,
            "metric": metric,
            "mode": ans.mode,
            "citations": [c.format() for c in ans.citations],
        })

    n = len(results)
    summary = {
        "dataset": data.get("name", ""),
        "document": doc,
        "total": n,
        "answer_accuracy": round(sum(r["numeric_or_factual"] for r in results) / n, 4) if n else 0,
        "citation_accuracy": round(sum(r["citation"] for r in results) / n, 4) if n else 0,
        "numeric_accuracy": round(
            sum(r["numeric_or_factual"] for r in results if r["metric"] == "numeric")
            / max(1, sum(1 for r in results if r["metric"] == "numeric")), 4
        ),
        "results": results,
    }
    if verbose:
        print(f"数据集：{summary['dataset']}")
        print(f"答案准确率：{summary['answer_accuracy']:.1%} | "
              f"数值准确率：{summary['numeric_accuracy']:.1%} | "
              f"引用准确率：{summary['citation_accuracy']:.1%}")
        print("-" * 80)
        for r in results:
            mark = "OK" if r["numeric_or_factual"] else "XX"
            cmark = "OK" if r["citation"] else "--"
            print(f"[{mark}|引用{cmark}] {r['id']} {r['question']}")
            print(f"    标准：{r['gold']}")
            print(f"    预测：{r['pred'].splitlines()[0]}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="FinSage 财报问答评测")
    ap.add_argument("--doc", default="sample_data/demo_report.md", help="语料文档")
    ap.add_argument("--dataset", default="eval/dataset.json", help="评测集 JSON")
    ap.add_argument("--out", default=None, help="输出报告 JSON 路径")
    args = ap.parse_args()
    summary = evaluate(args.doc, args.dataset)
    if args.out:
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"报告已写入 {args.out}")


if __name__ == "__main__":
    main()

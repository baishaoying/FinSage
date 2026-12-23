"""FinSage 检索链路消融实验。

用法：
    python eval/ablation.py --doc sample_data/demo_report.md --dataset eval/dataset.json
    python eval/ablation.py --doc corpus/贵州茅台2025年年度报告摘要.pdf --dataset eval/dataset_maotai2025.json --out eval/ablation_maotai2025.json

对同一份语料、同一套评测集，依次切换检索配置（是否向量召回 / embedding 后端 / 是否精排 / 精排后端），
输出 markdown 对比表。bge 后端不可用（未安装 torch/transformers 或模型未下载）时自动跳过并注明原因。
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import evaluate  # noqa: E402

from finsage.config import RetrievalConfig  # noqa: E402
from finsage.graph import FinSageEngine  # noqa: E402
from finsage.ingestion import build_chunks, parse_markdown, parse_pdf  # noqa: E402

CONFIGS: list[tuple[str, str, RetrievalConfig]] = [
    ("bm25_only", "BM25 单路", RetrievalConfig(use_bm25=True, use_vector=False, reranker="none")),
    ("vector_hash_only", "哈希向量单路", RetrievalConfig(use_bm25=False, use_vector=True, embedding_backend="hash", reranker="none")),
    ("hybrid_hash", "BM25 + 哈希向量 + RRF", RetrievalConfig(use_vector=True, embedding_backend="hash", reranker="none")),
    ("hybrid_hash_rule", "BM25 + 哈希向量 + RRF + 规则精排", RetrievalConfig(use_vector=True, embedding_backend="hash", reranker="rule")),
    ("hybrid_bge", "BM25 + BGE 向量 + RRF", RetrievalConfig(use_vector=True, embedding_backend="bge", reranker="none")),
    ("hybrid_bge_rule", "BM25 + BGE 向量 + RRF + 规则精排", RetrievalConfig(use_vector=True, embedding_backend="bge", reranker="rule")),
    ("hybrid_bge_bge", "BM25 + BGE 向量 + RRF + BGE 精排", RetrievalConfig(use_vector=True, embedding_backend="bge", reranker="bge")),
]


def _pct(v) -> str:
    return "-" if v is None else f"{v * 100:.1f}%"


def run(doc: str, dataset: str, configs: list | None = None) -> dict:
    path = Path(doc)
    parsed = parse_pdf(path) if path.suffix.lower() == ".pdf" else parse_markdown(path)
    chunks = build_chunks(parsed)
    rows = []
    for key, label, cfg in configs or CONFIGS:
        try:
            engine = FinSageEngine(chunks=copy.deepcopy(chunks), retrieval=cfg, use_llm=False)
            summary = evaluate(doc, dataset, engine=engine, quiet=True)
        except Exception as exc:  # 后端不可用（缺依赖 / 模型未下载）时跳过
            rows.append({"config": key, "label": label, "skipped": True, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        rows.append({
            "config": key,
            "label": label,
            "skipped": False,
            "overall_accuracy": summary["overall_accuracy"],
            "numeric_accuracy": summary["numeric_accuracy"],
            "factual_accuracy": summary["factual_accuracy"],
            "abstention_accuracy": summary["abstention_accuracy"],
            "citation_accuracy": summary["citation_accuracy"],
            "citation_cell_accuracy": summary["citation_cell_accuracy"],
            "accuracy_by_category": summary["accuracy_by_category"],
        })
    return {"document": doc, "dataset": dataset, "chunks": len(chunks), "rows": rows}


def to_markdown(report: dict) -> str:
    lines = [
        "| 配置 | 数值类 | 事实 | 拒答 | 引用(页/表) | 引用(单元格) | 总准确率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["rows"]:
        if r.get("skipped"):
            lines.append(f"| {r['label']} | 跳过：{r['reason'][:60]} | | | | | |")
            continue
        lines.append(
            f"| {r['label']} | {_pct(r['numeric_accuracy'])} | {_pct(r['factual_accuracy'])} | "
            f"{_pct(r['abstention_accuracy'])} | {_pct(r['citation_accuracy'])} | "
            f"{_pct(r['citation_cell_accuracy'])} | {_pct(r['overall_accuracy'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="FinSage 检索链路消融实验")
    ap.add_argument("--doc", default="sample_data/demo_report.md")
    ap.add_argument("--dataset", default="eval/dataset.json")
    ap.add_argument("--out", default=None, help="输出 JSON 报告路径")
    args = ap.parse_args()
    report = run(args.doc, args.dataset)
    print(f"文档：{report['document']}（{report['chunks']} 个切片）｜评测集：{report['dataset']}")
    print(to_markdown(report))
    for r in report["rows"]:
        if r.get("skipped"):
            print(f"[skip] {r['config']}: {r['reason']}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"报告已写入 {args.out}")


if __name__ == "__main__":
    main()

"""复现拒答守卫的「修复前」差距（不改动任何数据或 gold，只在内存里临时关掉守卫）。

对应 README「评测结果」里的两处括号数字：
1. 74 家 2025 集 804 题：关掉指标名守卫（`_metric_missing`）后，74 道拒答题里有 11 道被硬答，
   全量 793/804 = 98.6%；恢复守卫后 74/74 拒答、全量 804/804。
2. 五年集对抗集 53 题：关掉未知公司守卫（`_unknown_company_reason`）与年份越界守卫
   （`_out_of_range_reason`）后，只有 27/53 拒答；恢复后 53/53。

用法（需要本地已有 index/store_74.json 与 index/store_5y.json）：
    python scripts/repro_guard_ablation.py
    python scripts/repro_guard_ablation.py --json out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finsage.graph import FinSageEngine


def _load_engine(index: Path) -> FinSageEngine:
    if not index.exists():
        raise SystemExit(f"缺少索引 {index}：先运行 scripts/build_index.py 生成（见 README 复现命令）")
    eng = FinSageEngine.load_index(str(index))
    eng.llm = None  # 只看抽取式链路，排除模型波动
    return eng


def _abstain(eng: FinSageEngine, questions: list[str]) -> int:
    return sum(1 for q in questions if eng.answer(q).mode == "abstain")


def repro_metric_guard() -> dict:
    """74 家集：指标名守卫（未披露指标）关 / 开。"""
    eng = _load_engine(ROOT / "index" / "store_74.json")
    items = json.loads((ROOT / "eval" / "dataset_74companies.json").read_text(encoding="utf-8"))["items"]
    unanswerable = [i["question"] for i in items if i["category"] == "unanswerable"]
    answerable = [i["question"] for i in items if i["category"] != "unanswerable"]

    orig = eng._metric_missing
    eng._metric_missing = lambda q, it: False  # type: ignore[method-assign]
    before_abstain = _abstain(eng, unanswerable)
    eng._metric_missing = orig  # type: ignore[method-assign]
    after_abstain = _abstain(eng, unanswerable)
    answerable_after = len(answerable) - _abstain(eng, answerable)

    return {
        "dataset": "eval/dataset_74companies.json",
        "unanswerable_total": len(unanswerable),
        "guard_off_abstain": before_abstain,
        "guard_off_hard_answered": len(unanswerable) - before_abstain,
        "guard_on_abstain": after_abstain,
        "answerable_answered_with_guard": answerable_after,
        "answerable_total": len(answerable),
    }


def repro_scope_guards() -> dict:
    """五年集对抗集：未知公司 / 年份越界两个守卫关 / 开。"""
    eng = _load_engine(ROOT / "index" / "store_5y.json")
    items = json.loads((ROOT / "eval" / "dataset_adversarial.json").read_text(encoding="utf-8"))["items"]
    questions = [i["question"] for i in items]

    orig_unknown, orig_range = eng._unknown_company_reason, eng._out_of_range_reason
    eng._unknown_company_reason = lambda *a, **k: None  # type: ignore[method-assign]
    eng._out_of_range_reason = lambda *a, **k: None  # type: ignore[method-assign]
    before_abstain = _abstain(eng, questions)
    eng._unknown_company_reason = orig_unknown  # type: ignore[method-assign]
    eng._out_of_range_reason = orig_range  # type: ignore[method-assign]
    after_abstain = _abstain(eng, questions)

    return {
        "dataset": "eval/dataset_adversarial.json",
        "total": len(questions),
        "guards_off_abstain": before_abstain,
        "guards_off_hard_answered": len(questions) - before_abstain,
        "guards_on_abstain": after_abstain,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="复现拒答守卫修复前后的差距")
    ap.add_argument("--json", default="", help="把结果写入 JSON 文件（可选）")
    args = ap.parse_args()

    m = repro_metric_guard()
    print("== 指标名守卫（74 家集，804 题）")
    print(f"   拒答题 {m['unanswerable_total']} 道：关守卫拒答 {m['guard_off_abstain']}（硬答 {m['guard_off_hard_answered']}）"
          f" → 开守卫拒答 {m['guard_on_abstain']}/{m['unanswerable_total']}")
    print(f"   可答题 {m['answerable_total']} 道：开守卫后作答 {m['answerable_answered_with_guard']}"
          f"（拒答 {m['answerable_total'] - m['answerable_answered_with_guard']}）")

    s = repro_scope_guards()
    print("== 未知公司 / 年份越界守卫（对抗集，53 题）")
    print(f"   关守卫拒答 {s['guards_off_abstain']}/{s['total']}（硬答 {s['guards_off_hard_answered']}）"
          f" → 开守卫拒答 {s['guards_on_abstain']}/{s['total']}")

    if args.json:
        Path(args.json).write_text(json.dumps({"metric_guard": m, "scope_guards": s}, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"已写入 {args.json}")


if __name__ == "__main__":
    main()

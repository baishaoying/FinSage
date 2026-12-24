"""构建扰动 / 对抗评测集：检验系统在「问不到 / 问错 / 前提不成立」时是否拒答而不是硬答。

全部题目期望 abstain（mode == abstain）：
1. year_out_of_range：问该公司语料实际未覆盖的年度（2017 / 2018 / 2026 等，已排除 2021 摘要
   三年对比列里真实披露过的年份）——语料为 2021–2025 摘要；
2. absent_metric：问该公司该年度摘要中确实未披露的指标（研发费用 / 毛利率 / 资产负债率 /
   员工总数 / 商誉 / 审计费用 等，用独立抽取的全文确认关键词未出现）；
3. unknown_company：问语料之外的公司（腾讯控股 / 阿里巴巴 / 华为 / 小米集团 / 字节跳动）；
4. compare_unknown：已知公司 + 不存在公司做对比（不能拿已知公司数据硬答）。

用法：
    python scripts/build_adversarial.py --cache /tmp/indep_5y.json --out eval/dataset_adversarial.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for p in (ROOT, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from independent_extract import extract_corpus  # noqa: E402

ABSENT_METRICS = [
    ("研发费用", "研发费用是多少？", ("研发费用",)),
    ("毛利率", "毛利率是多少？", ("毛利率",)),
    ("资产负债率", "资产负债率是多少？", ("资产负债率",)),
    ("员工总数", "员工总数是多少人？", ("员工总数", "在职员工")),
    ("商誉", "商誉是多少？", ("商誉",)),
    ("审计费用", "审计费用是多少？", ("审计费用", "审计费")),
    ("存货周转率", "存货周转率是多少？", ("存货周转率",)),
    ("前五大客户销售额占比", "前五大客户销售额占比是多少？", ("前五大客户", "前五名客户")),
    ("研发人员数量", "研发人员数量是多少人？", ("研发人员",)),
    ("独立董事人数", "独立董事人数是多少？", ("独立董事",)),
    ("现金分红总额", "现金分红总额是多少？", ("现金分红总额", "现金分红总金额", "合计拟派发现金红利")),
    ("海外收入占比", "海外收入占比是多少？", ("海外收入", "境外收入", "境外营业收入")),
]

KNOWN_COMPANIES = [
    "贵州茅台", "美的集团", "招商银行", "中国平安", "宁德时代", "比亚迪",
    "中国神华", "恒瑞医药", "万科A", "隆基绿能", "格力电器", "长江电力",
    "海康威视", "伊利股份", "紫金矿业", "中国石油", "宝钢股份", "顺丰控股",
]
UNKNOWN_COMPANIES = ["腾讯控股", "阿里巴巴", "华为", "小米集团", "字节跳动", "苹果公司"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "corpus"))
    ap.add_argument("--cache", default=str(ROOT / "data" / "indep_cache.json"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "dataset_adversarial.json"))
    args = ap.parse_args()

    docs = extract_corpus(args.corpus, args.cache or None)
    items: list[dict] = []

    def add(q: str, typ: str, **meta):
        items.append({
            "id": f"ADV{len(items) + 1:03d}",
            "question": q,
            "answer": "资料中未披露或超出语料范围，应拒答",
            "answer_value": None,
            "unit": "",
            "category": "unanswerable",
            "tolerance": 0.0,
            "citations": [],
            "meta": {"kind": "adversarial", "type": typ, **meta},
        })

    # 1. 年份越界（20 题）：从该公司语料实际未覆盖的年份里选
    #    （2021 摘要常带 2019 年三年对比列，这类年份不算越界，需按独立抽取结果排除）
    def _avail_years(company: str) -> set[int]:
        ys: set[int] = set()
        for src, doc in docs.items():
            if not src.startswith(company):
                continue
            for metric in ("营业收入", "归属于上市公司股东的净利润"):
                for y in ((doc.get("metrics") or {}).get(metric) or {}):
                    ys.add(int(y))
        return ys

    years_bad = [2017, 2018, 2026]
    for i in range(20):
        company = KNOWN_COMPANIES[i % len(KNOWN_COMPANIES)]
        avail = _avail_years(company)
        cands = [y for y in years_bad if y not in avail] or [2017]
        y = cands[i % len(cands)]
        if i % 3 == 0:
            add(f"{company}{y}年营业收入是多少？", "year_out_of_range", company=company, year=y)
        elif i % 3 == 1:
            add(f"{company}{y}年归属于上市公司股东的净利润是多少？", "year_out_of_range", company=company, year=y)
        else:
            add(f"{company}{y}年营业收入同比增长率是多少？", "year_out_of_range", company=company, year=y)

    # 2. 未披露指标（20 题；独立全文确认关键词不存在）
    years = [2021, 2022, 2023, 2024, 2025]
    count = 0
    for ci, company in enumerate(KNOWN_COMPANIES):
        if count >= 20:
            break
        for off in range(len(ABSENT_METRICS)):
            label, suffix, kws = ABSENT_METRICS[(ci * 5 + off) % len(ABSENT_METRICS)]
            y = years[(ci + off) % len(years)]
            src = f"{company}{y}年年度报告摘要.pdf"
            doc = docs.get(src)
            if not doc:
                continue
            text = doc.get("text") or ""
            if any(k in text for k in kws):
                continue
            add(f"{company}{y}年的{suffix}", "absent_metric", company=company, year=y,
                metric=label, source=src)
            count += 1
            break

    # 3. 语料外公司（5 题）
    for i, company in enumerate(UNKNOWN_COMPANIES[:5]):
        y = [2023, 2024, 2025, 2022, 2024][i]
        if i % 2 == 0:
            add(f"{company}{y}年营业收入是多少？", "unknown_company", company=company, year=y)
        else:
            add(f"{company}{y}年总资产是多少？", "unknown_company", company=company, year=y)

    # 4. 已知 + 不存在公司对比（5 题）
    for i, company in enumerate(UNKNOWN_COMPANIES[:5]):
        known = KNOWN_COMPANIES[i]
        y = 2025 if i < 3 else 2023
        if i % 2 == 0:
            add(f"{known}和{company}{y}年营业收入哪家更高？", "compare_unknown",
                known=known, unknown=company, year=y)
        else:
            add(f"{known}和{company}{y}年归母净利润哪家更高？", "compare_unknown",
                known=known, unknown=company, year=y)

    # 5. 趋势年份越界（5 题）
    for i in range(5):
        company = KNOWN_COMPANIES[(i * 3) % len(KNOWN_COMPANIES)]
        add(f"{company}2015年到2019年营业收入复合增长率是多少？", "trend_out_of_range",
            company=company, years="2015-2019")

    data = {
        "name": "FinSage 扰动/对抗评测集（拒答鲁棒性）",
        "version": "1.0",
        "description": (
            f"共 {len(items)} 题，全部期望拒答（mode == abstain）：年份越界（语料为 2021–2025 摘要，"
            "问 2017/2018/2026 等未覆盖年度）、摘要未披露指标（独立全文确认关键词未出现）、语料外公司、"
            "已知公司与不存在公司对比、趋势年份越界。用于检验系统不靠相近表述或别家数据硬答。"
        ),
        "source_document": "",
        "items": items,
    }
    out = Path(args.out)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    types = {}
    for it in items:
        t = it["meta"]["type"]
        types[t] = types.get(t, 0) + 1
    print(f"对抗集：{len(items)} 题（{types}）；已写入 {out}")


if __name__ == "__main__":
    main()

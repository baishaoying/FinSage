"""多年份语料测试：同公司多年度摘要的来源消歧、跨文档趋势/CAGR 与跨公司对比。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finsage.graph import FinSageEngine  # noqa: E402

# 示例科技 2020–2025 营业收入（每年 +10%）、归母净利润
_REV = {
    2020: 900_000_000, 2021: 1_000_000_000, 2022: 1_100_000_000,
    2023: 1_210_000_000, 2024: 1_331_000_000, 2025: 1_464_100_000,
}
_NP = {
    2020: 90_000_000, 2021: 100_000_000, 2022: 110_000_000,
    2023: 121_000_000, 2024: 133_100_000, 2025: 146_410_000,
}


def _doc(company: str, year: int, rev: dict[int, int], np: dict[int, int]) -> str:
    return f"""# {company}股份有限公司 {year} 年年度报告摘要

## 一、主要财务数据

| 项目 | {year}年 | {year - 1}年 | 单位 |
| --- | --- | --- | --- |
| 营业收入 | {rev[year]:,} | {rev[year - 1]:,} | 元 |
| 归属于上市公司股东的净利润 | {np[year]:,} | {np[year - 1]:,} | 元 |

## 二、其他

公司办公地址为示例路 {year} 号。
"""


class TestMultiYear(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.engine = FinSageEngine(use_llm=False)
        # 示例科技 2021–2025 五份摘要
        for y in range(2021, 2026):
            p = cls.dir / f"示例科技{y}年年度报告摘要.md"
            p.write_text(_doc("示例科技", y, _REV, _NP), encoding="utf-8")
            cls.engine.ingest_file(p)
        # 对照公司（另一家，数值更大）2021–2025
        rev_b = {y: v * 2 for y, v in _REV.items()}
        np_b = {y: v * 2 for y, v in _NP.items()}
        for y in range(2021, 2026):
            p = cls.dir / f"对照公司{y}年年度报告摘要.md"
            p.write_text(_doc("对照公司", y, rev_b, np_b), encoding="utf-8")
            cls.engine.ingest_file(p)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # ---------- 来源消歧 ----------
    def test_resolve_source_by_year_and_default_latest(self):
        self.assertEqual(self.engine.resolve_source("示例科技", period="2023年"), "示例科技2023年年度报告摘要.md")
        self.assertEqual(self.engine.resolve_source("示例科技", period="2021年"), "示例科技2021年年度报告摘要.md")
        # 未给年份默认最新年度
        self.assertEqual(self.engine.resolve_source("示例科技"), "示例科技2025年年度报告摘要.md")
        # 年份没有对应文档时退到其后最近的年度（摘要含上年同比列）
        self.assertEqual(self.engine.resolve_source("示例科技", period="2020年"), "示例科技2021年年度报告摘要.md")

    def test_infer_source_uses_question_year(self):
        self.assertEqual(self.engine.infer_source("2022年示例科技的营业收入是多少？"), "示例科技2022年年度报告摘要.md")
        self.assertEqual(self.engine.infer_source("示例科技营业收入是多少？"), "示例科技2025年年度报告摘要.md")

    def test_companies_in_question_dedupes_years(self):
        srcs = self.engine.companies_in_question("2023年示例科技和对照公司哪家营业收入更高？")
        self.assertEqual(srcs, ["示例科技2023年年度报告摘要.md", "对照公司2023年年度报告摘要.md"])

    # ---------- 查表 / 同比（按年份选文档） ----------
    def test_lookup_and_yoy_by_year(self):
        ans = self.engine.answer("2023年示例科技营业收入是多少？")
        self.assertEqual(ans.mode, "extractive")
        self.assertAlmostEqual(ans.answer_value, 1_210_000_000)
        self.assertEqual(ans.citations[0].source, "示例科技2023年年度报告摘要.md")
        self.assertEqual(ans.citations[0].col, "2023年")

        ans = self.engine.answer("2023年示例科技营业收入同比增长率是多少？")
        self.assertAlmostEqual(ans.answer_value, 0.10, places=6)

    # ---------- 跨文档趋势 / CAGR ----------
    def test_trend_across_five_years(self):
        res = self.engine.trend_metric("营业收入", "2021-2025", source="示例科技", op="trend")
        self.assertIsNotNone(res)
        self.assertEqual([s["period"] for s in res["series"]], ["2021年", "2022年", "2023年", "2024年", "2025年"])
        self.assertAlmostEqual(res["cagr"], 0.10, places=6)
        self.assertAlmostEqual(res["value"], 1_464_100_000)
        self.assertEqual(len(res["citations"]), 5)
        self.assertEqual([c.source for c in res["citations"]], [
            f"示例科技{y}年年度报告摘要.md" for y in range(2021, 2026)
        ])
        self.assertIn("2021–2025年", res["text"])
        self.assertIn("10.00%", res["text"])

    def test_cagr_across_sources_and_last_three_years(self):
        res = self.engine.compute_metric("cagr", "营业收入", "2021-2025", source="示例科技")
        self.assertAlmostEqual(res["value"], 0.10, places=6)
        self.assertEqual(res["unit"], "%")
        # 近三年 = 截至最新年度（2025）的三年：2023–2025
        res3 = self.engine.compute_metric("cagr", "营业收入", "近三年", source="示例科技")
        self.assertIsNotNone(res3)
        self.assertEqual([s["period"] for s in res3["series"]], ["2023年", "2024年", "2025年"])
        self.assertAlmostEqual(res3["value"], 0.10, places=6)

    def test_extractive_trend_and_cagr_questions(self):
        ans = self.engine.answer("示例科技2021年到2025年营业收入复合增长率是多少？")
        self.assertAlmostEqual(ans.answer_value, 0.10, places=6)
        self.assertEqual(ans.answer_unit, "%")
        self.assertEqual(len(ans.citations), 5)

        ans = self.engine.answer("示例科技近三年营业收入趋势如何？")
        self.assertIn("趋势", ans.text)
        self.assertAlmostEqual(ans.answer_value, 1_464_100_000)

    def test_trend_falls_back_to_adjacent_year_column(self):
        # 缺 2022 年摘要时，2022 年数值从 2023 年摘要的「2022年」列取
        eng = FinSageEngine(use_llm=False)
        for y in (2021, 2023, 2024, 2025):
            p = self.dir / f"缺年公司{y}年年度报告摘要.md"
            p.write_text(_doc("缺年公司", y, _REV, _NP), encoding="utf-8")
            eng.ingest_file(p)
        res = eng.trend_metric("营业收入", "2021-2025", source="缺年公司", op="cagr")
        self.assertIsNotNone(res)
        self.assertEqual([s["period"] for s in res["series"]], ["2021年", "2022年", "2023年", "2024年", "2025年"])
        self.assertAlmostEqual(res["cagr"], 0.10, places=6)
        src_2022 = [c.source for c in res["citations"] if c.col == "2022年"]
        self.assertEqual(src_2022, ["缺年公司2023年年度报告摘要.md"])

    def test_trend_unknown_metric_returns_none(self):
        self.assertIsNone(self.engine.trend_metric("毛利率", "2021-2025", source="示例科技"))

    # ---------- 跨公司对比（多年份语料） ----------
    def test_compare_picks_year_source(self):
        res = self.engine.compare_metric("营业收入", "2023年", companies=["示例科技", "对照公司"])
        self.assertIsNotNone(res)
        self.assertEqual(res["winner_name"], "对照公司")
        self.assertEqual(len(res["items"]), 2)
        self.assertEqual(len(res["citations"]), 2)
        self.assertTrue(all(c.source.endswith("2023年年度报告摘要.md") for c in res["citations"]))
        # 抽取式对比直答
        ans = self.engine.answer("2022年示例科技和对照公司哪家营业收入更高？")
        self.assertEqual(ans.mode, "extractive")
        self.assertIn("对照公司", ans.text)
        self.assertTrue(all(c.source.endswith("2022年年度报告摘要.md") for c in ans.citations))

    # ---------- 拒答守卫：未知公司 / 年份越界 ----------
    def test_unknown_company_abstains(self):
        ans = self.engine.answer("华为技术2023年营业收入是多少？")
        self.assertTrue(ans.abstained)
        self.assertIn("华为技术", ans.text)
        # 语料内公司不受影响
        ok = self.engine.answer("2023年示例科技营业收入是多少？")
        self.assertFalse(ok.abstained)
        self.assertAlmostEqual(ok.answer_value, 1_210_000_000)

    def test_year_out_of_range_abstains(self):
        ans = self.engine.answer("示例科技2018年营业收入是多少？")
        self.assertTrue(ans.abstained)
        self.assertIn("2018", ans.text)
        # 摘要含上年同比列：2020 年有覆盖（取自 2021 年摘要），不能误拒答
        ok = self.engine.answer("示例科技2020年营业收入是多少？")
        self.assertFalse(ok.abstained)
        self.assertAlmostEqual(ok.answer_value, 900_000_000)

    def test_compare_with_unknown_company_abstains(self):
        ans = self.engine.answer("2023年示例科技和华为技术哪家营业收入更高？")
        self.assertTrue(ans.abstained)


if __name__ == "__main__":
    unittest.main()

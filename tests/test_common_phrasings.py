"""常见口语化问法测试：公司俗称、股票代码、营收增速、净利润默认口径、盈利口语、谁高/相差、占比自指、单位换算、相对年份、半年/季度期间、净利润率。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finsage.graph import FinSageEngine  # noqa: E402


def _doc(company: str, year: int, rev: int, prev_rev: int, np: int) -> str:
    return f"""# {company}股份有限公司 {year} 年年度报告摘要

## 一、主要财务数据

| 项目 | {year}年 | {year - 1}年 | 单位 |
| --- | --- | --- | --- |
| 营业收入 | {rev:,} | {prev_rev:,} | 元 |
| 归属于上市公司股东的净利润 | {np:,} | {np:,} | 元 |
| 基本每股收益 | 5.00 | 4.00 | 元/股 |

## 二、其他

公司办公地址为示例路 {year} 号。
"""


class TestCommonPhrasings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.engine = FinSageEngine(use_llm=False)
        # 贵州茅台：2024 营收 800 亿、2025 营收 1000 亿（同比 +25%），归母净利润 500 亿
        for year, rev, prev in ((2024, 80_000_000_000, 64_000_000_000), (2025, 100_000_000_000, 80_000_000_000)):
            p = d / f"贵州茅台{year}年年度报告摘要.md"
            p.write_text(_doc("贵州茅台", year, rev, prev, 50_000_000_000), encoding="utf-8")
            cls.engine.ingest_file(p)
        # 五粮液：2025 营收 400 亿
        p = d / "五粮液2025年年度报告摘要.md"
        p.write_text(_doc("五粮液", 2025, 40_000_000_000, 32_000_000_000, 10_000_000_000), encoding="utf-8")
        cls.engine.ingest_file(p)
        # 招商银行：2025 营收 3000 亿（银行单位写作百万元，仅用于简称解析测试）
        p = d / "招商银行2025年年度报告摘要.md"
        p.write_text(_doc("招商银行", 2025, 300_000_000_000, 280_000_000_000, 120_000_000_000), encoding="utf-8")
        cls.engine.ingest_file(p)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # ---------- 公司俗称 ----------

    def test_alias_company_resolves_to_right_source(self):
        self.assertIn("贵州茅台", self.engine.infer_source("茅台2025年营业收入是多少？") or "")
        self.assertIn("招商银行", self.engine.infer_source("招行2025年营业收入是多少？") or "")
        ans = self.engine.answer("茅台2025年营收多少？")
        self.assertIn("100,000,000,000", ans.text)
        self.assertTrue(all("贵州茅台" in c.source for c in ans.citations))

    def test_alias_in_compare(self):
        ans = self.engine.answer("茅台和五粮液2025年营业收入谁高？")
        self.assertIn("贵州茅台更高", ans.text)

    def test_unknown_company_still_abstains(self):
        ans = self.engine.answer("腾讯控股2025年营业收入是多少？")
        self.assertEqual(ans.mode, "abstain")
        self.assertIn("腾讯控股", ans.text)

    # ---------- 增速 ----------

    def test_yoy_synonym_suzeng(self):
        ans = self.engine.answer("贵州茅台2025年营收增速是多少？")
        self.assertIn("同比增长率", ans.text)
        self.assertIn("25.00%", ans.text)

    # ---------- 净利润默认归母口径 ----------

    def test_bare_net_profit_defaults_to_attributable(self):
        ans = self.engine.answer("贵州茅台2025年净利润是多少？")
        self.assertIn("归属于上市公司股东的净利润", ans.text)
        self.assertIn("50,000,000,000", ans.text)
        self.assertIn("默认按归母口径", ans.text)
        explicit = self.engine.answer("贵州茅台2025年归母净利润是多少？")
        self.assertNotIn("默认按归母口径", explicit.text)

    # ---------- 对比：谁高 / 相差 ----------

    def test_compare_cue_shuigao(self):
        ans = self.engine.answer("贵州茅台和五粮液2025年营业收入谁高？")
        self.assertIn("贵州茅台更高", ans.text)

    def test_compare_diff(self):
        ans = self.engine.answer("贵州茅台和五粮液2025年营业收入相差多少？")
        self.assertIn("比五粮液多", ans.text)
        self.assertIn("600.00 亿元", ans.text)

    # ---------- 占比自指 ----------

    def test_ratio_same_metric_abstains(self):
        ans = self.engine.answer("贵州茅台2025年营业收入占营业总收入的比例是多少？")
        self.assertEqual(ans.mode, "abstain")
        self.assertIn("同一指标", ans.text)

    def test_ratio_normal_still_works(self):
        ans = self.engine.answer("贵州茅台2025年归母净利润占营业收入的比例是多少？")
        self.assertIn("50.00%", ans.text)

    # ---------- 单位换算 ----------

    def test_requested_unit_yi(self):
        ans = self.engine.answer("贵州茅台2025年营业收入是多少亿元？")
        self.assertIn("1,000.00 亿元", ans.text)
        self.assertIn("100,000,000,000.00 元", ans.text)
        self.assertAlmostEqual(ans.answer_value or 0, 1000.0, places=2)
        self.assertEqual(ans.answer_unit, "亿元")

    # ---------- 股票代码 ----------

    def test_stock_code_resolves_company(self):
        self.assertIn("贵州茅台", self.engine.infer_source("600519 2025年营业收入是多少？") or "")
        ans = self.engine.answer("600519 2025年营业收入是多少？")
        self.assertIn("100,000,000,000", ans.text)
        self.assertTrue(all("贵州茅台" in c.source for c in ans.citations))
        ans2 = self.engine.answer("600519和000858 2025年营业收入谁高？")
        self.assertIn("贵州茅台更高", ans2.text)

    def test_stock_code_without_year(self):
        ans = self.engine.answer("600519的营业收入是多少？")
        self.assertIn("100,000,000,000", ans.text)

    def test_unknown_stock_code_still_abstains(self):
        ans = self.engine.answer("600000 2025年营业收入是多少？")
        self.assertEqual(ans.mode, "abstain")

    # ---------- 半年 / 前三季度 ----------

    def test_partial_period_abstains(self):
        for q, word in (
            ("贵州茅台2025年上半年营业收入是多少？", "上半年"),
            ("贵州茅台2025年下半年营业收入是多少？", "下半年"),
            ("贵州茅台2025年前三季度营业收入是多少？", "前三季度"),
        ):
            ans = self.engine.answer(q)
            self.assertEqual(ans.mode, "abstain", q)
            self.assertIn(word, ans.text)
            self.assertNotIn("100,000,000,000", ans.text)

    # ---------- 口语盈利问法 ----------

    def test_profit_phrase_maps_to_net_profit(self):
        for q in ("茅台2025年赚了多少钱？", "贵州茅台2025年盈利多少？", "茅台2025年赚了多少"):
            ans = self.engine.answer(q)
            self.assertIn("归属于上市公司股东的净利润", ans.text, q)
            self.assertIn("50,000,000,000", ans.text, q)
            self.assertIn("默认按归母口径", ans.text, q)

    # ---------- 净利润率不能落到净利润金额 ----------

    def test_profit_margin_not_answered_by_amount(self):
        for q in ("贵州茅台2025年归母净利润率是多少？", "贵州茅台2025年净利润率是多少？"):
            ans = self.engine.answer(q)
            self.assertEqual(ans.mode, "abstain", q)
            self.assertNotIn("50,000,000,000", ans.text, q)

    def test_rate_row_still_works(self):
        # 摘要里确实披露的比率类行（基本每股收益 / 净资产收益率等）不受「率」守卫影响
        ans = self.engine.answer("贵州茅台2025年基本每股收益是多少？")
        self.assertIn("5.00", ans.text)

    # ---------- 相对年份 ----------

    def test_relative_year_last_year(self):
        ans = self.engine.answer("茅台去年营业收入是多少？")
        self.assertIn("2025年营业收入", ans.text)
        self.assertIn("100,000,000,000", ans.text)

    def test_relative_year_year_before_last(self):
        ans = self.engine.answer("贵州茅台前年营业收入是多少？")
        self.assertIn("2024年营业收入", ans.text)
        self.assertIn("80,000,000,000", ans.text)

    def test_relative_year_this_year_out_of_range(self):
        ans = self.engine.answer("贵州茅台今年营业收入是多少？")
        self.assertEqual(ans.mode, "abstain")
        self.assertIn("2026", ans.text)


class TestEnglishAbbrevAndCrossShare(unittest.TestCase):
    """英文指标缩写（ROE/ROA/EPS/P/E/gross margin）、跨公司占比与倍数问法。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.engine = FinSageEngine(use_llm=False)
        doc = """# {c}股份有限公司 {y} 年年度报告摘要

| 项目 | {y}年 | {p}年 | 单位 |
| --- | --- | --- | --- |
| 营业收入 | {rev:,} | {prev:,} | 元 |
| 归属于上市公司股东的净利润 | {np:,} | {np:,} | 元 |
| 基本每股收益 | 5.00 | 4.00 | 元/股 |
| 加权平均净资产收益率 | {roe}% | {roe2}% | % |
"""
        for c, rev, np, roe in (("贵州茅台", 100_000_000_000, 50_000_000_000, "12.00"),
                                ("五粮液", 40_000_000_000, 10_000_000_000, "8.00")):
            p = d / f"{c}2025年年度报告摘要.md"
            p.write_text(doc.format(c=c, y=2025, p=2024, rev=rev, prev=rev // 2, np=np, roe=roe, roe2=roe),
                         encoding="utf-8")
            cls.engine.ingest_file(p)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_roe_maps_to_net_asset_return_rate(self):
        ans = self.engine.answer("贵州茅台2025年ROE是多少？")
        self.assertNotEqual(ans.mode, "abstain")
        self.assertIn("净资产收益率", ans.text)
        self.assertIn("12.00%", ans.text)

    def test_eps_maps_to_basic_eps(self):
        ans = self.engine.answer("贵州茅台2025年EPS是多少？")
        self.assertIn("基本每股收益", ans.text)
        self.assertIn("5.00", ans.text)

    def test_undisclosed_english_metrics_abstain(self):
        for q in ("贵州茅台2025年ROA是多少？", "贵州茅台2025年P/E是多少？",
                  "贵州茅台2025年gross margin是多少？", "贵州茅台2025年研发开支是多少？"):
            ans = self.engine.answer(q)
            self.assertEqual(ans.mode, "abstain", q)
            self.assertNotIn("100,000,000,000", ans.text, q)

    def test_compare_roe_between_companies(self):
        ans = self.engine.answer("贵州茅台和五粮液2025年ROE谁高？")
        self.assertNotEqual(ans.mode, "abstain")
        self.assertIn("净资产收益率", ans.text)
        self.assertIn("贵州茅台更高", ans.text)

    def test_cross_company_share(self):
        ans = self.engine.answer("贵州茅台2025年营业收入占五粮液的比重是多少？")
        self.assertNotEqual(ans.mode, "abstain")
        self.assertIn("250.00%", ans.text)
        self.assertIn("400.00 亿元", ans.text)
        # 反向提问：分子分母按出现顺序互换
        rev = self.engine.answer("五粮液2025年营业收入占贵州茅台的比重是多少？")
        self.assertIn("40.00%", rev.text)

    def test_cross_company_times(self):
        ans = self.engine.answer("贵州茅台2025年营业收入是五粮液的多少倍？")
        self.assertNotEqual(ans.mode, "abstain")
        self.assertIn("2.50 倍", ans.text)

    def test_same_company_share_still_works(self):
        ans = self.engine.answer("贵州茅台2025年净利润占营业收入的比重是多少？")
        self.assertNotEqual(ans.mode, "abstain")
        self.assertIn("50.00%", ans.text)


if __name__ == "__main__":
    unittest.main()

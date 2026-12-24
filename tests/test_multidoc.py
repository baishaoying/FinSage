"""多文档评测测试：来源过滤、公司名解析、跨公司对比工具（统一口径）。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finsage.graph import FinSageEngine  # noqa: E402

DOC_A = """# 贵州茅台股份有限公司 2025 年年度报告摘要

## 一、主要财务数据

| 项目 | 2025年 | 2024年 | 单位 |
| --- | --- | --- | --- |
| 营业收入 | 1,000,000,000 | 900,000,000 | 元 |
| 归母净利润 | 500,000,000 | 450,000,000 | 元 |

## 二、其他

公司董事会秘书为张三，电子信箱为 a@example.com。
"""

DOC_B = """# 美的集团股份有限公司 2025 年年度报告摘要

## 一、主要财务数据

| 项目 | 2025年 | 2024年 | 单位 |
| --- | --- | --- | --- |
| 营业收入 | 2,000,000 | 1,500,000 | 千元 |
| 归母净利润 | 200,000 | 180,000 | 千元 |

## 二、其他

公司董事会秘书为李四，电子信箱为 b@example.com。
"""


DOC_C = """# 五粮液股份有限公司 2025 年年度报告摘要

## 一、主要财务数据

| 项目 | 2025年 | 2024年 | 单位 |
| --- | --- | --- | --- |
| 营业收入 | 3,000,000,000 | 4,000,000,000 | 元 |
| 归母净利润 | 600,000,000 | 900,000,000 | 元 |

## 二、其他

公司董事会秘书为王五，电子信箱为 c@example.com。
"""


class TestMultiDoc(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        d = Path(cls._tmp.name)
        cls.a = d / "贵州茅台2025年年度报告摘要.md"
        cls.b = d / "美的集团2025年年度报告摘要.md"
        cls.c = d / "五粮液2025年年度报告摘要.md"
        cls.a.write_text(DOC_A, encoding="utf-8")
        cls.b.write_text(DOC_B, encoding="utf-8")
        cls.c.write_text(DOC_C, encoding="utf-8")
        cls.engine = FinSageEngine(use_llm=False)
        cls.engine.ingest_file(str(cls.a))
        cls.engine.ingest_file(str(cls.b))
        cls.engine.ingest_file(str(cls.c))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_sources_and_resolve(self):
        self.assertEqual(self.engine.sources, [
            "贵州茅台2025年年度报告摘要.md", "美的集团2025年年度报告摘要.md", "五粮液2025年年度报告摘要.md",
        ])
        self.assertEqual(self.engine.resolve_source("贵州茅台"), "贵州茅台2025年年度报告摘要.md")
        self.assertEqual(self.engine.resolve_source("茅台"), "贵州茅台2025年年度报告摘要.md")
        self.assertEqual(self.engine.resolve_source("美的集团"), "美的集团2025年年度报告摘要.md")
        self.assertEqual(self.engine.resolve_source("美的"), "美的集团2025年年度报告摘要.md")
        self.assertEqual(self.engine.resolve_source("五粮液"), "五粮液2025年年度报告摘要.md")
        self.assertEqual(self.engine.resolve_source("贵州茅台酒股份有限公司"), "贵州茅台2025年年度报告摘要.md")
        self.assertIsNone(self.engine.resolve_source("不存在的公司"))

    def test_infer_source_from_question(self):
        self.assertEqual(self.engine.infer_source("贵州茅台2025年营业收入是多少？"), "贵州茅台2025年年度报告摘要.md")
        self.assertEqual(self.engine.infer_source("美的集团2025年营业收入是多少？"), "美的集团2025年年度报告摘要.md")
        self.assertEqual(self.engine.infer_source("五粮液2025年营业收入是多少？"), "五粮液2025年年度报告摘要.md")
        self.assertIsNone(self.engine.infer_source("2025年营业收入是多少？"))

    def test_retrieve_source_filter(self):
        all_hits = self.engine.retrieve("董事会秘书是谁？")
        self.assertEqual({it.chunk.source for it in all_hits}, {self.a.name, self.b.name, self.c.name})
        only_a = self.engine.retrieve("董事会秘书是谁？", source=self.a.name)
        self.assertTrue(only_a)
        self.assertEqual({it.chunk.source for it in only_a}, {self.a.name})

    def test_lookup_scoped_by_source(self):
        hit_a = self.engine.lookup_metric("营业收入", "2025年", source=self.a.name)
        hit_b = self.engine.lookup_metric("营业收入", "2025年", source=self.b.name)
        self.assertAlmostEqual(hit_a["value"], 1_000_000_000.0)
        self.assertEqual(hit_a["unit"], "元")
        self.assertAlmostEqual(hit_b["value"], 2_000_000.0)
        self.assertEqual(hit_b["unit"], "千元")
        self.assertEqual(hit_a["citations"][0].source, self.a.name)
        self.assertEqual(hit_b["citations"][0].source, self.b.name)

    def test_answer_infers_source_in_multi_doc(self):
        # 多文档下问题里带公司名 → 自动限定来源，不会拿另一家的数字
        ans_a = self.engine.answer("贵州茅台2025年营业收入是多少？")
        ans_b = self.engine.answer("美的集团2025年营业收入是多少？")
        self.assertAlmostEqual(ans_a.answer_value, 1_000_000_000.0)
        self.assertAlmostEqual(ans_b.answer_value, 2_000_000.0)

    def test_compare_value_with_unit_conversion(self):
        res = self.engine.compare_metric("营业收入", "2025年")
        self.assertIsNotNone(res)
        self.assertEqual(res["kind"], "compare")
        # 1,000,000,000 元 = 10 亿元；2,000,000 千元 = 20 亿元；五粮液 3,000,000,000 元 = 30 亿元 → 五粮液最高
        self.assertEqual(res["winner_name"], "五粮液")
        self.assertIn("五粮液最高", res["text"])  # 3 家对比用「最高」
        self.assertIn("30.00 亿元", res["text"])
        self.assertIn("10.00 亿元", res["text"])
        self.assertEqual(len(res["citations"]), 3)
        self.assertEqual({c.source for c in res["citations"]}, {self.a.name, self.b.name, self.c.name})

    def test_compare_subset_of_companies(self):
        # 只对比其中两家 → 结论用「更高」
        res = self.engine.compare_metric("营业收入", "2025年", companies=["贵州茅台", "美的集团"])
        self.assertIsNotNone(res)
        self.assertEqual(res["winner_name"], "美的集团")
        self.assertIn("美的集团更高", res["text"])
        self.assertEqual({c.source for c in res["citations"]}, {self.a.name, self.b.name})

    def test_compare_yoy_and_ratio(self):
        yoy = self.engine.compare_metric("营业收入", "2025年", op="yoy", companies=["贵州茅台", "美的集团"])
        self.assertIsNotNone(yoy)
        # 贵州茅台 11.11% < 美的集团 33.33%
        self.assertEqual(yoy["winner_name"], "美的集团")
        self.assertIn("33.33%", yoy["text"])
        ratio = self.engine.compare_metric("归母净利润", "2025年", op="ratio", denominator="营业收入")
        self.assertIsNotNone(ratio)
        # 贵州茅台 50% > 五粮液 20% > 美的集团 10%
        self.assertEqual(ratio["winner_name"], "贵州茅台")
        self.assertIn("贵州茅台最高", ratio["text"])

    def test_ratio_across_tables(self):
        # 分子/分母分处不同表格（真实年报常跨页拆分）时仍可计算占比，引用分别指向两个单元格
        md = (
            "# 测试公司 2025 年年度报告摘要\n\n## 一、利润表\n\n"
            "| 项目 | 2025年 | 2024年 |\n| --- | --- | --- |\n"
            "| 营业收入 | 1,000 | 800 |\n\n"
            "## 二、主要财务数据\n\n"
            "| 项目 | 2025年 | 2024年 |\n| --- | --- | --- |\n"
            "| 归母净利润 | 250 | 200 |\n"
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "report.md"
            p.write_text(md, encoding="utf-8")
            engine = FinSageEngine(use_llm=False)
            engine.ingest_file(str(p))
        res = engine.compute_metric("ratio", "归母净利润", "2025年", "营业收入")
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res["value"], 0.25, places=4)
        self.assertEqual({c.table_name for c in res["citations"]}, {"表1", "表2"})

    def test_companies_in_question_and_extractive_compare(self):
        self.assertEqual(
            self.engine.companies_in_question("贵州茅台和美的集团2025年营业收入哪家更高？"),
            [self.a.name, self.b.name],
        )
        self.assertEqual(self.engine.companies_in_question("2025年营业收入是多少？"), [])
        # 无 LLM 的抽取式路径也能直接回答跨公司对比题（数值 / 同比 / 占比，三家用「最高」）
        ans = self.engine.answer("贵州茅台和美的集团2025年营业收入哪家更高？")
        self.assertEqual(ans.mode, "extractive")
        self.assertIn("美的集团更高", ans.text)
        self.assertEqual({c.source for c in ans.citations}, {self.a.name, self.b.name})
        ans3 = self.engine.answer("贵州茅台、美的集团和五粮液2025年营业收入哪家最高？")
        self.assertIn("五粮液最高", ans3.text)
        yoy = self.engine.answer("贵州茅台和美的集团2025年营业收入同比增长率哪家更高？")
        self.assertIn("美的集团更高", yoy.text)
        ratio = self.engine.answer("贵州茅台和美的集团2025年归母净利润占营业收入的比例哪家更高？")
        self.assertIn("贵州茅台更高", ratio.text)
        # 只有一家公司时不是对比题，走常规问答
        self.assertIsNone(self.engine._try_compare("贵州茅台2025年营业收入是多少？"))

    def test_metric_guard_abstains_when_metric_absent(self):
        # 摘要没有「研发费用 / 毛利率 / 员工总数」等指标时，数值类问题即使公司名、年份覆盖率达标也应拒答
        for q in (
            "贵州茅台2025年的研发费用是多少？",
            "贵州茅台2025年的毛利率是多少？",
            "贵州茅台2025年的员工总数是多少人？",
        ):
            ans = self.engine.answer(q)
            self.assertEqual(ans.mode, "abstain", q)
            self.assertTrue(ans.abstained)
        # 召回片段里没有指标名 → 判定缺失；非守卫指标不拦截（仍走原有覆盖率判定）
        items = self.engine.retrieve("贵州茅台2025年的研发费用是多少？")
        self.assertTrue(self.engine._metric_missing("贵州茅台2025年的研发费用是多少？", items))
        self.assertFalse(self.engine._metric_missing("贵州茅台2025年的营业收入是多少？", items))
        # 只写「研发投入」不算披露「研发费用」；问「研发投入」本身则不拦截
        self.assertTrue(self.engine._metric_missing(
            "某公司2025年的研发费用是多少？",
            [type("It", (), {"chunk": type("C", (), {"text": "报告期内研发投入 5 亿元，同比增长 10%。"})()})()],
        ))
        self.assertFalse(self.engine._metric_missing(
            "某公司2025年的研发投入是多少？",
            [type("It", (), {"chunk": type("C", (), {"text": "报告期内研发投入 5 亿元，同比增长 10%。"})()})()],
        ))

    def test_compare_unknown_company_returns_none(self):
        self.assertIsNone(self.engine.compare_metric("营业收入", "2025年", companies=["贵州茅台", "不存在的公司"]))
        self.assertIsNone(self.engine.compare_metric("不存在的指标", "2025年"))
        # 只指定一家公司无法对比
        self.assertIsNone(self.engine.compare_metric("营业收入", "2025年", companies=["贵州茅台"]))
        # 参与对比的任一家缺数时不排名（避免漏掉真正最高的一家）
        self.assertIsNone(self.engine.compare_metric("营业收入", "2025年", companies=["贵州茅台", "美的集团"], op="ratio", denominator="不存在的指标"))


if __name__ == "__main__":
    unittest.main(verbosity=2)

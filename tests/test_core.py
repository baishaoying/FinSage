"""核心单元测试（零第三方依赖，pytest 或 unittest 均可运行）。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finsage.citation import locate_citations
from finsage.graph import FinSageEngine
from finsage.ingestion.pdf_parser import _split_logical_tables
from finsage.numeric import compute_delta, compute_ratio, compute_yoy, parse_number
from finsage.retrieval import BM25Index, rrf_fuse


class TestNumberParser(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(parse_number("1,234.56"), 1234.56)
        self.assertEqual(parse_number("(1,234.56)"), -1234.56)
        self.assertEqual(parse_number("12.3亿"), 1.23e9)
        self.assertEqual(parse_number("35.6%"), 35.6)
        self.assertEqual(parse_number("－3.2万"), -32000.0)
        self.assertIsNone(parse_number("—"))

    def test_calculations(self):
        self.assertAlmostEqual(compute_yoy("1250000000", "1000000000")[0], 0.25)
        self.assertAlmostEqual(compute_ratio("187500000", "1250000000")[0], 0.15)
        self.assertAlmostEqual(compute_delta("1250000000", "1000000000")[0], 250000000)

    def test_parentheses_negative_requires_pair(self):
        # 会计负数必须成对括号；算式里的 "(1,250 − 1,000)" 不能被误判成两个负数
        self.assertEqual(parse_number("(1,234.56)"), -1234.56)
        self.assertEqual(parse_number("（1,234.56）"), -1234.56)
        self.assertEqual(parse_number("(1,234.56"), 1234.56)
        self.assertEqual(parse_number("1,234.56)"), 1234.56)
        # 数学减号 U+2212 按负号处理
        self.assertEqual(parse_number("−3.2万"), -32000.0)

    def test_scientific_notation(self):
        # 旧算式里的科学计数法不能再被拆成 "2" 和 "9"
        self.assertEqual(parse_number("4.56452e+08"), 456452000.0)
        self.assertEqual(parse_number("1.6e+09"), 1.6e9)
        self.assertEqual(parse_number("(1.6e+09)"), -1.6e9)

    def test_calc_expression_is_readable(self):
        _, expr = compute_yoy("1250000000", "1000000000")
        self.assertIn("1,250,000,000", expr)
        self.assertNotIn("e+0", expr)
        _, d_expr = compute_delta("608791766", "604351853")
        self.assertIn("4,439,913", d_expr)


class TestPdfTableParsing(unittest.TestCase):
    """真实年报 PDF 表格版式：同表多段期间表头、跨页续表继承表头、普通表头不变。"""

    def test_multi_period_header_bands_split(self):
        raw = [
            ["", "2025年末", "2024年末", "本年末比上年末增减", "2023年末"],
            ["总资产", "189,984,270,815.47", "188,252,218,704.17", "0.92%", "165,432,981,684.75"],
            ["归属于上市公司股东的\n净资产", "119,932,271,234.99", "133,285,282,015.97", "-10.02%", "129,558,241,040.51"],
            ["", "2025年", "2024年", "本年比上年增减", "2023年"],
            ["营业收入", "40,528,509,770.23", "89,175,178,322.70", "-54.55%", "83,272,067,317.19"],
        ]
        tables = _split_logical_tables(raw, {})
        self.assertEqual(len(tables), 2)
        self.assertEqual(tables[0][0][1], "2025年末")
        self.assertEqual([r[0] for r in tables[0][1]], ["总资产", "归属于上市公司股东的\n净资产"])
        self.assertEqual(tables[1][0][1], "2025年")
        self.assertEqual([r[0] for r in tables[1][1]], ["营业收入"])

    def test_headerless_continuation_inherits_headers(self):
        inherited = {5: ["", "2025年", "2024年", "本年比上年增减", "2023年"]}
        raw = [
            ["归属于上市公司股东的\n净利润", "8,954,257,202.51", "31,853,172,533.98", "-71.89%", "30,210,585,269.30"],
            ["基本每股收益（元/股）", "2.3068", "8.2062", "-71.89%", "7.7830"],
        ]
        tables = _split_logical_tables(raw, inherited)
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0][0], inherited[5])
        self.assertEqual(len(tables[0][1]), 2)  # 两行都是数据行，首行不再被当成表头

    def test_general_header_and_legacy_fallback(self):
        raw = [["项目", "本报告期末", "上年末", "本报告期末比上年末增减"], ["流动比率", "121.34%", "110.59%", "10.75%"]]
        tables = _split_logical_tables(raw, {})
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0][0][0], "项目")
        self.assertEqual(len(tables[0][1]), 1)
        # 无表头且没有可继承表头 → 退回把首行当表头（兼容旧行为）
        odd = [["报告期末普通股股东总数", "", "", "255,892"], ["股东名称", "", "", "持股数量"]]
        tables = _split_logical_tables(odd, {})
        self.assertEqual(tables[0][0][0], "报告期末普通股股东总数")
        self.assertEqual(len(tables[0][1]), 1)

    def test_mid_table_period_header_with_first_cell_splits(self):
        # 宁德时代版式：同一张表里先列资产负债（2025年末列），再出现首列为「项目」的第二段期间表头
        raw = [
            ["项目", "2025年末", "2024年末", "本年末比上年末增减", "2023年末"],
            ["总资产", "974,827,544", "786,658,123", "23.92%", "717,168,041"],
            ["项目", "2025年", "2024年", "本年比上年增减", "2023年"],
            ["营业收入", "423,701,834", "362,012,554", "17.04%", "400,917,045"],
            ["归属于上市公司股东的净利润", "72,201,282", "50,744,682", "42.28%", "44,121,248"],
        ]
        tables = _split_logical_tables(raw, {})
        self.assertEqual(len(tables), 2)
        self.assertEqual(tables[0][0][1], "2025年末")
        self.assertEqual([r[0] for r in tables[0][1]], ["总资产"])
        self.assertEqual(tables[1][0][1], "2025年")
        self.assertEqual(tables[1][1][0][0], "营业收入")
        self.assertEqual(tables[1][1][1][1], "72,201,282")

    def test_subheader_with_empty_year_cell_inherits_left_header(self):
        raw = [
            ["", "2025年末", "2024年末", "", "本年末比上年末增减", "2023年末", ""],
            [None, None, "调整前", "调整后", "调整后", "调整前", "调整后"],
            ["总资产", "89,800,578,023.69", "65,708,880,828.22", "66,365,924,397.26", "35.31%",
             "53,624,552,279.13", "54,322,742,696.72"],
        ]
        tables = _split_logical_tables(raw, {})
        self.assertEqual(len(tables), 1)
        hdr = tables[0][0]
        self.assertEqual(hdr[2], "2024年末（调整前）")
        self.assertEqual(hdr[3], "2024年末（调整后）")
        self.assertEqual(hdr[5], "2023年末（调整前）")
        self.assertEqual(hdr[6], "2023年末（调整后）")

    def test_unit_detection_ignores_change_header_and_reads_unit_row(self):
        from finsage.ingestion.table_extractor import structure_table
        from finsage.models import TableBlock

        # 「增减(%)」列名里的 % 不是整张表的金额单位
        tb = TableBlock(name="表1", source="x.pdf", headers=["项目", "2025年", "2024年", "增减(%)"],
                        rows=[["营业收入", "100", "80", "25%"]])
        self.assertEqual(structure_table(tb).unit, "")
        # 单位说明作为表格首行出现（交通银行版式）
        tb2 = TableBlock(
            name="表1", source="x.pdf",
            headers=["主要会计数据", "2025年", "2024年", "增减(%)"],
            rows=[["全年业绩（除另有标明外，人民币百万元）", "", "", ""],
                  ["营业收入", "265,071", "259,826", "2.02"]],
        )
        self.assertEqual(structure_table(tb2).unit, "百万元")


class TestRetrieval(unittest.TestCase):
    def test_bm25_and_rrf(self):
        engine = FinSageEngine()
        engine.ingest_file("sample_data/demo_report.md")
        self.assertGreater(len(engine.chunks), 0)
        hits = engine.bm25.search("营业收入")
        self.assertGreater(len(hits), 0)
        fused = rrf_fuse({"bm25": hits, "vector": engine.vector.search("营业收入", 5)})
        self.assertGreater(len(fused), 0)


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = FinSageEngine()
        cls.engine.ingest_file("sample_data/demo_report.md")

    def test_numeric_yoy(self):
        ans = self.engine.answer("2025年营业收入同比增长率是多少？")
        self.assertIn("25.00%", ans.text)
        self.assertTrue(ans.citations)
        self.assertEqual(ans.citations[0].table_name, "表1")

    def test_numeric_ratio(self):
        ans = self.engine.answer("2025年研发费用占营业收入的比例是多少？")
        self.assertIn("15.00%", ans.text)

    def test_factual(self):
        ans = self.engine.answer("公司的实际控制人是谁？")
        self.assertIn("示例集团", ans.text)

    def test_citation_trace(self):
        items = self.engine.retrieve("营业收入", top_k=8)
        cits = locate_citations("1,250,000,000", items)
        self.assertTrue(any(c.row is not None for c in cits))


class TestTrend(unittest.TestCase):
    """多年份趋势 / 复合增长率（CAGR）：三年数据表上验证逐年值、同比、CAGR 与多单元格引用。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        path = Path(cls._tmp.name) / "示例公司2025年年度报告摘要.md"
        path.write_text(
            "# 示例公司 2025 年年度报告摘要\n\n"
            "## 主要财务数据\n\n"
            "| 项目 | 2025年 | 2024年 | 2023年 | 单位 |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| 营业收入 | 1,500,000,000 | 1,200,000,000 | 1,000,000,000 | 元 |\n"
            "| 归母净利润 | 300,000,000 | 240,000,000 | 200,000,000 | 元 |\n"
            "| 营业成本 | 900,000,000 | 800,000,000 | 750,000,000 | 元 |\n",
            encoding="utf-8",
        )
        cls.engine = FinSageEngine(use_llm=False)
        cls.engine.ingest_file(str(path))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_trend_tool(self):
        res = self.engine.trend_metric("营业收入", "2023-2025")
        self.assertIsNotNone(res)
        self.assertEqual([s["period"] for s in res["series"]], ["2023年", "2024年", "2025年"])
        self.assertEqual([s["value"] for s in res["series"]], [1_000_000_000.0, 1_200_000_000.0, 1_500_000_000.0])
        self.assertAlmostEqual(res["cagr"], (1.5 ** 0.5) - 1, places=4)  # 22.47%
        self.assertIn("2023–2025年营业收入趋势", res["text"])
        self.assertIn("+20.00%", res["text"])   # 2024 同比
        self.assertIn("+25.00%", res["text"])   # 2025 同比
        self.assertIn("复合增长率（CAGR）：22.47%", res["text"])
        self.assertEqual(len(res["citations"]), 3)  # 三年各一个单元格引用
        self.assertEqual({c.col for c in res["citations"]}, {"2023年", "2024年", "2025年"})
        self.assertEqual(res["value"], 1_500_000_000.0)
        self.assertEqual(res["unit"], "元")

    def test_cagr_tool_and_compute_metric(self):
        res = self.engine.compute_metric("cagr", "归母净利润", "2023-2025")
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res["value"], (1.5 ** 0.5) - 1, places=4)
        self.assertEqual(res["unit"], "%")
        self.assertIn("复合增长率（CAGR）为 22.47%", res["text"])
        # period 写成单一年份 → 取截至该年的近三年；「近三年」同理
        res2 = self.engine.compute_metric("trend", "营业收入", "2025年")
        self.assertEqual([s["period"] for s in res2["series"]], ["2023年", "2024年", "2025年"])
        res3 = self.engine.compute_metric("trend", "营业收入", "近三年")
        self.assertEqual(len(res3["series"]), 3)
        self.assertIsNone(self.engine.compute_metric("cagr", "不存在的指标", "2023-2025"))

    def test_extractive_trend_and_cagr_questions(self):
        ans = self.engine.answer("近三年营业收入趋势如何？")
        self.assertIn("2023年：1,000,000,000.00 元", ans.text)
        self.assertIn("2025年：1,500,000,000.00 元", ans.text)
        self.assertEqual(len(ans.citations), 3)
        cagr = self.engine.answer("2023年到2025年营业收入复合增长率是多少？")
        self.assertEqual(cagr.mode, "extractive")
        self.assertAlmostEqual(cagr.answer_value, (1.5 ** 0.5) - 1, places=4)
        self.assertEqual(cagr.answer_unit, "%")
        self.assertIn("22.47%", cagr.text)
        # 只有两年数据时 CAGR 等于同比，仍可计算
        two = self.engine.compute_metric("cagr", "营业收入", "2024-2025")
        self.assertAlmostEqual(two["value"], 0.25, places=4)

    def test_trend_ignores_wrong_metric(self):
        self.assertIsNone(self.engine.trend_metric("不存在的指标", "2023-2025"))
        self.assertIsNone(self.engine.trend_metric("", "2023-2025"))
        # 年份范围里没有任何可用列 → 未命中
        self.assertIsNone(self.engine.trend_metric("营业收入", "2010-2012"))


if __name__ == "__main__":
    unittest.main(verbosity=2)

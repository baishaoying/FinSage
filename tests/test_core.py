"""核心单元测试（零第三方依赖，pytest 或 unittest 均可运行）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finsage.citation import locate_citations
from finsage.graph import FinSageEngine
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


if __name__ == "__main__":
    unittest.main(verbosity=2)

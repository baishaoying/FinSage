"""功能深化测试：多轮会话记忆（追问补全）。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finsage.graph import FinSageEngine  # noqa: E402
from finsage.session import Conversation  # noqa: E402

DOC_A = """# 贵州茅台股份有限公司 2025 年年度报告摘要

| 项目 | 2025年 | 2024年 | 单位 |
| --- | --- | --- | --- |
| 营业收入 | 1,000,000,000 | 900,000,000 | 元 |
| 归母净利润 | 500,000,000 | 450,000,000 | 元 |

公司董事会秘书为张三。
"""

DOC_B = """# 美的集团股份有限公司 2025 年年度报告摘要

| 项目 | 2025年 | 2024年 | 单位 |
| --- | --- | --- | --- |
| 营业收入 | 2,000,000 | 1,500,000 | 千元 |
| 归母净利润 | 200,000 | 180,000 | 千元 |

公司董事会秘书为李四。
"""


class TestConversation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        d = Path(cls._tmp.name)
        cls.a = d / "贵州茅台2025年年度报告摘要.md"
        cls.b = d / "美的集团2025年年度报告摘要.md"
        cls.a.write_text(DOC_A, encoding="utf-8")
        cls.b.write_text(DOC_B, encoding="utf-8")
        cls.engine = FinSageEngine(use_llm=False)
        cls.engine.ingest_file(str(cls.a))
        cls.engine.ingest_file(str(cls.b))
        cls.demo = FinSageEngine(use_llm=False)
        cls.demo.ingest_file("sample_data/demo_report.md")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_single_doc_followups(self):
        conv = Conversation()
        a1 = conv.ask(self.demo, "2025年营业收入是多少？")
        self.assertAlmostEqual(a1.answer_value, 1_250_000_000.0)
        # 省略指标，只换年份
        a2 = conv.ask(self.demo, "那2024年呢？")
        self.assertEqual(conv.last_resolved, "2024年营业收入是多少？")
        self.assertAlmostEqual(a2.answer_value, 1_000_000_000.0)
        # 省略指标与期间，只问口径
        a3 = conv.ask(self.demo, "2025年同比增长率呢？")
        self.assertEqual(conv.last_resolved, "2025年营业收入同比增长率是多少？")
        self.assertAlmostEqual(a3.answer_value, 0.25, places=4)
        # 有明确指标但省略期间（「呢」）→ 沿用上一轮期间
        a4 = conv.ask(self.demo, "销售费用呢？")
        self.assertEqual(conv.last_resolved, "2025年销售费用是多少？")
        self.assertAlmostEqual(a4.answer_value, 100_000_000.0)
        # 占比题：完整问法；再追问年份时保留「占…的比例」口径
        a5 = conv.ask(self.demo, "研发费用占营业收入的比例是多少？")
        self.assertAlmostEqual(a5.answer_value, 0.15, places=4)
        a6 = conv.ask(self.demo, "2024年呢？")
        self.assertEqual(conv.last_resolved, "2024年研发费用占营业收入的比例是多少？")
        self.assertAlmostEqual(a6.answer_value, 0.15, places=4)
        # 记录字段
        last = conv.turns[-1]
        self.assertEqual(last.metric, "研发费用占营业收入")
        self.assertEqual(last.op, "占比")
        self.assertEqual(last.period, "2024年")
        self.assertEqual(last.company, "demo_report")
        # 重置
        conv.reset()
        self.assertEqual(conv.turns, [])
        self.assertEqual(conv.last_resolved, "")

    def test_multi_doc_company_inheritance_and_pronoun(self):
        conv = Conversation()
        a1 = conv.ask(self.engine, "贵州茅台2025年营业收入是多少？")
        self.assertAlmostEqual(a1.answer_value, 1_000_000_000.0)
        self.assertEqual(conv.turns[-1].company, "贵州茅台")
        # 换公司，沿用指标与期间
        a2 = conv.ask(self.engine, "那美的集团呢？")
        self.assertEqual(conv.last_resolved, "美的集团2025年营业收入是多少？")
        self.assertAlmostEqual(a2.answer_value, 2_000_000.0)
        self.assertEqual(conv.turns[-1].company, "美的集团")
        # 多文档下没写公司名 → 沿用上一轮公司
        a3 = conv.ask(self.engine, "2024年呢？")
        self.assertEqual(conv.last_resolved, "美的集团2024年营业收入是多少？")
        self.assertAlmostEqual(a3.answer_value, 1_500_000.0)
        # 代词「它」→ 上一轮公司；省略指标与口径
        a4 = conv.ask(self.engine, "它2025年同比增长率是多少？")
        self.assertEqual(conv.last_resolved, "美的集团2025年营业收入同比增长率是多少？")
        self.assertAlmostEqual(a4.answer_value, 1 / 3, places=3)
        self.assertEqual(conv.turns[-1].op, "同比增长率")

    def test_standalone_question_not_rewritten(self):
        conv = Conversation()
        conv.ask(self.engine, "贵州茅台2025年营业收入是多少？")
        q = "贵州茅台2024年营业收入是多少？"
        self.assertEqual(conv.resolve(q, self.engine), q)
        # 多文档下独立问题没写公司名 → 沿用上一轮公司
        self.assertEqual(
            conv.resolve("归母净利润呢？", self.engine),
            "贵州茅台2025年归母净利润是多少？",
        )
        # 没有历史时原样返回
        fresh = Conversation()
        self.assertEqual(fresh.resolve("那2024年呢？", self.engine), "那2024年呢？")

    def test_max_turns_and_history(self):
        conv = Conversation(max_turns=2)
        for q in ("2025年营业收入是多少？", "2024年营业收入是多少？", "2025年归母净利润是多少？"):
            conv.ask(self.demo, q)
        self.assertEqual(len(conv.turns), 2)
        hist = conv.history()
        self.assertEqual([h["question"] for h in hist], ["2024年营业收入是多少？", "2025年归母净利润是多少？"])
        self.assertEqual(hist[-1]["metric"], "归母净利润")


class TestOcrHook(unittest.TestCase):
    def test_page_needs_ocr(self):
        from finsage.ingestion.pdf_parser import _page_needs_ocr

        self.assertTrue(_page_needs_ocr("", []))
        self.assertTrue(_page_needs_ocr("  \n 1 ", []))
        self.assertFalse(_page_needs_ocr("这是一段足够长的可提取文本" * 4, []))
        # 有表格（即使文字很少）不算扫描页
        self.assertFalse(_page_needs_ocr("", [[["项目", "2025年"], ["营业收入", "100"]]]))

    def test_ocr_page_disabled_and_enabled(self):
        import types

        from finsage.config import settings
        from finsage.ingestion import pdf_parser

        class _Img:
            original = object()

        class _Page:
            def to_image(self, resolution=200):
                return _Img()

        old = settings.ocr_backend
        try:
            settings.ocr_backend = "none"
            self.assertEqual(pdf_parser._ocr_page(_Page()), "")
            settings.ocr_backend = "tesseract"
            fake = types.ModuleType("pytesseract")
            calls: dict = {}

            def image_to_string(img, lang=None):
                calls["lang"] = lang
                return "  识别出的文字  "

            fake.image_to_string = image_to_string  # type: ignore[attr-defined]
            sys.modules["pytesseract"] = fake
            try:
                self.assertEqual(pdf_parser._ocr_page(_Page()), "识别出的文字")
                self.assertEqual(calls["lang"], settings.ocr_lang)
            finally:
                sys.modules.pop("pytesseract", None)
            # 未安装 pytesseract → 返回空串（不抛异常，仅记录警告）
            sys.modules["pytesseract"] = None  # type: ignore[assignment]
            try:
                self.assertEqual(pdf_parser._ocr_page(_Page()), "")
            finally:
                sys.modules.pop("pytesseract", None)
        finally:
            settings.ocr_backend = old


if __name__ == "__main__":
    unittest.main(verbosity=2)

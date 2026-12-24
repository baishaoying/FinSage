"""P0 修复回归测试：严格评测判定、查表/计算、拒答、可插拔检索配置。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.evaluate import judge_abstention, judge_citation, judge_factual, judge_numeric  # noqa: E402

from finsage.config import RetrievalConfig  # noqa: E402
from finsage.graph import FinSageEngine  # noqa: E402
from finsage.models import Answer, Citation, QAGold, RetrievedItem  # noqa: E402
from finsage.retrieval import VectorIndex, make_embedder, rerank  # noqa: E402


def _gold(**kw) -> QAGold:
    base = dict(id="T", question="q", answer="", answer_value=None, unit="", citations=[])
    base.update(kw)
    return QAGold(**base)


class TestStrictJudges(unittest.TestCase):
    def test_numeric_uses_primary_value_only(self):
        gold = _gold(answer="25.00%", answer_value=0.25, unit="%", tolerance=0.01)
        # 正文里顺带出现 25%，但首行主值/结构化答案值并不是 25% -> 旧判定会误判为对，新判定必须判错
        ans = Answer(text="公司营业收入为 1,000,000,000 元，较上年增加 250,000,000 元。\n同比增长 25.00%")
        self.assertFalse(judge_numeric(ans, gold))
        # 结构化答案值命中才算对
        self.assertTrue(judge_numeric(Answer(text="同比增长率为 25.00%", answer_value=0.25), gold))
        # LLM 风格答案只看首行主值
        self.assertTrue(judge_numeric(Answer(text="同比增长率为 25.00%（1.25e9/1e9）"), gold))

    def test_numeric_converts_units_before_compare(self):
        # 同一金额可能按不同口径披露（gold 以百万元计、答案以元输出）：换算到元后再比才判对
        gold = _gold(answer="154,078 百万元", answer_value=154078.0, unit="百万元", tolerance=1e-6)
        self.assertTrue(judge_numeric(
            Answer(text="归母净利润为 154,078,000,000 元", answer_value=154_078_000_000.0, answer_unit="元"), gold,
        ))
        self.assertFalse(judge_numeric(
            Answer(text="归母净利润为 154,078,000 元", answer_value=154_078_000.0, answer_unit="元"), gold,
        ))

    def test_citation_checks_row_and_col(self):
        gold = _gold(answer="1", answer_value=1.0, citations=[
            {"source": "a.pdf", "page": 4, "table_name": "表1", "row": 3, "col": "2025年"},
        ])
        wrong_row = Answer(text="", citations=[Citation(source="a.pdf", page=4, table_name="表1", row=2, col="2025年")])
        wrong_col = Answer(text="", citations=[Citation(source="a.pdf", page=4, table_name="表1", row=3, col="2024年")])
        right = Answer(text="", citations=[Citation(source="a.pdf", page=4, table_name="表1", row=3, col="2025年")])
        self.assertTrue(judge_citation(wrong_row, gold, strict_cell=False))
        self.assertFalse(judge_citation(wrong_row, gold, strict_cell=True))
        self.assertFalse(judge_citation(wrong_col, gold, strict_cell=True))
        self.assertTrue(judge_citation(right, gold, strict_cell=True))
        # 多条 gold 引用需要全部覆盖
        gold2 = _gold(answer="1", answer_value=1.0, citations=[
            {"source": "a.pdf", "page": 4, "table_name": "表1", "row": 3, "col": "2025年"},
            {"source": "a.pdf", "page": 4, "table_name": "表1", "row": 3, "col": "2024年"},
        ])
        self.assertFalse(judge_citation(right, gold2, strict_cell=True))

    def test_factual_containment_and_f1(self):
        gold = _gold(answer="茅台酒及系列酒的生产与销售", category="factual")
        self.assertTrue(judge_factual(Answer(text="公司主要业务是茅台酒及系列酒的生产与销售。"), gold))
        self.assertTrue(judge_factual(Answer(text="公司主营茅台酒及系列酒的生产与销售"), gold))
        self.assertFalse(judge_factual(Answer(text="公司主要业务是白酒销售"), gold))
        self.assertFalse(judge_factual(Answer(text="资料中未找到相关信息，无法回答该问题。", mode="abstain"), gold))

    def test_factual_ignores_markdown_emphasis(self):
        gold = _gold(answer="直销和批发代理渠道", category="factual")
        self.assertTrue(judge_factual(Answer(text="销售模式为通过**直销**和**批发代理**渠道进行销售 [来源1]：\n- **直销渠道**"), gold))

    def test_unanswerable_requires_abstain(self):
        gold = _gold(answer="未披露", category="unanswerable")
        self.assertTrue(judge_abstention(Answer(text="资料中未找到相关信息", mode="abstain"), gold))
        self.assertFalse(judge_abstention(Answer(text="2025年研发费用为 1 亿元"), gold))


class TestLookupCalcAbstain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = FinSageEngine()
        cls.engine.ingest_file("sample_data/demo_report.md")

    def test_lookup_cell(self):
        ans = self.engine.answer("2025年销售费用是多少？")
        self.assertAlmostEqual(ans.answer_value, 100_000_000.0)
        self.assertEqual(ans.answer_unit, "元")
        self.assertEqual(ans.citations[0].table_name, "表1")
        self.assertEqual((ans.citations[0].row, ans.citations[0].col), (4, "2025年"))

    def test_delta_and_yoy_value(self):
        delta = self.engine.answer("2025年营业收入比2024年增加多少？")
        self.assertAlmostEqual(delta.answer_value, 250_000_000.0)
        self.assertEqual(delta.answer_unit, "元")
        yoy = self.engine.answer("2025年归母净利润同比增长率是多少？")
        self.assertAlmostEqual(yoy.answer_value, (180 - 140) / 140, places=4)
        self.assertEqual(yoy.answer_unit, "%")
        self.assertEqual(len(yoy.citations), 2)

    def test_abstain_on_unanswerable(self):
        ans = self.engine.answer("公司2025年的员工总数是多少人？")
        self.assertEqual(ans.mode, "abstain")
        self.assertTrue(ans.abstained)
        self.assertIsNone(ans.answer_value)

    def test_extractive_snippet_contains_answer(self):
        ans = self.engine.answer("公司的主营业务是什么？")
        self.assertNotEqual(ans.mode, "abstain")
        self.assertIn("智能终端设备的研发、生产与销售", ans.text)


class TestRetrievalConfig(unittest.TestCase):
    def test_bm25_only_skips_vector_index(self):
        engine = FinSageEngine(retrieval=RetrievalConfig(use_bm25=True, use_vector=False, reranker="none"))
        engine.ingest_file("sample_data/demo_report.md")
        self.assertEqual(len(engine.vector.chunks), 0)
        self.assertGreater(len(engine.retrieve("营业收入", top_k=5)), 0)

    def test_unknown_backends_raise(self):
        with self.assertRaises(ValueError):
            make_embedder("not-a-backend")
        items = [RetrievedItem(chunk=engine_chunk())]
        with self.assertRaises(ValueError):
            rerank("q", items, backend="not-a-reranker")

    def test_rerank_none_keeps_order(self):
        c1, c2 = engine_chunk("a"), engine_chunk("b")
        items = [RetrievedItem(chunk=c1, rrf_score=0.9), RetrievedItem(chunk=c2, rrf_score=0.5)]
        out = rerank("q", items, top_k=2, backend="none")
        self.assertEqual([it.chunk.chunk_id for it in out], ["a", "b"])

    def test_injected_embed_fn(self):
        calls = []

        def fake_embed(texts):
            calls.append(len(texts))
            return [[1.0, 0.0] for _ in texts]

        idx = VectorIndex(embed_fn=fake_embed)
        idx.build([engine_chunk("a"), engine_chunk("b")])
        self.assertEqual(calls, [2])
        hits = idx.search("q", top_k=1)
        self.assertEqual(hits[0][0].chunk_id, "a")


class TestCitationMarker(unittest.TestCase):
    def test_source_marker_is_not_treated_as_number(self):
        from finsage.citation import locate_citations
        from finsage.models import Chunk

        c0 = Chunk(chunk_id="c0", text="公司销售模式为直销和批发代理渠道", source="t.pdf", page=3)
        c1 = Chunk(chunk_id="c1", text="表1 2025年 数据 1", source="t.pdf", page=6)
        items = [RetrievedItem(chunk=c0), RetrievedItem(chunk=c1)]
        cits = locate_citations("公司销售模式为直销和批发代理渠道 [来源1]。", items)
        self.assertEqual([c.page for c in cits], [3])

    def test_number_match_still_works_with_marker(self):
        from finsage.citation import locate_citations
        from finsage.models import Chunk

        table_text = "[表1] 单位：元\n | 2025年 |\n营业收入 | 1,250,000,000 |"
        c0 = Chunk(chunk_id="t", text=table_text, source="t.pdf", page=4, table_name="表1", kind="table")
        items = [RetrievedItem(chunk=c0)]
        cits = locate_citations("2025年营业收入为 1,250,000,000 元 [来源1]。", items)
        self.assertEqual(cits[0].page, 4)
        self.assertEqual(cits[0].table_name, "表1")


def engine_chunk(cid: str = "c1"):
    from finsage.models import Chunk

    return Chunk(chunk_id=cid, text=f"文本 {cid} 营业收入", source="t.md", page=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

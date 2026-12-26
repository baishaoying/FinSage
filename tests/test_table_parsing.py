"""文本行表格解析回归测试：增减列识别、换行单位、叙述句误解析、国际/中国准则小节消歧。"""
from __future__ import annotations

import unittest

from finsage.graph.engine import FinSageEngine
from finsage.ingestion.chunker import build_chunks
from finsage.ingestion.pdf_parser import _build_text_cols, _infer_headerless, _parse_text_tables
from finsage.models import TableBlock


def _tables(text: str, source: str = "某公司2021年年度报告摘要.pdf", doc_year: int = 2021):
    return _parse_text_tables(text, page_no=1, source=source, start_no=0, doc_year=doc_year)


def _engine_for(tables, source: str) -> FinSageEngine:
    parsed = {"source": source, "pages": [{"page": 1, "text": "", "tables": tables}]}
    engine = FinSageEngine(use_llm=False)
    engine._merge_chunks(build_chunks(parsed))
    return engine


class TestChangeColumnDetection(unittest.TestCase):
    def test_three_year_columns_do_not_steal_change_column(self):
        """农业银行式：表头只有 3 个年份、数据 3 列（0.65/0.59/0.59），不能把首列年份当成增减列。"""
        text = (
            "2021年 2020年 2019年\n"
            "基本每股收益 0.65 0.59 0.59\n"
            "稀释每股收益 0.65 0.59 0.59\n"
        )
        tables = _tables(text)
        self.assertEqual(len(tables), 1)
        tb = tables[0]
        self.assertEqual(tb.headers, ["项目", "2021年", "2020年", "2019年"])
        self.assertEqual(tb.get_cell(0, "2021年"), "0.65")

    def test_percent_column_marks_change_column(self):
        """五粮液式：每股收益三列都很小，但「增减」列带 %，应识别为第 3 个数据列。"""
        text = (
            "2024年 2023年 2022年\n"
            "基本每股收益（元/股） 8.2062 7.7830 5.44% 6.876\n"
            "稀释每股收益（元/股） 8.2062 7.7830 5.44% 6.876\n"
        )
        tables = _tables(text, doc_year=2024)
        self.assertEqual(len(tables), 1)
        tb = tables[0]
        self.assertEqual(tb.headers, ["项目", "2024年", "2023年", "增减(%)", "2022年"])
        self.assertEqual(tb.get_cell(0, "2024年"), "8.2062")
        self.assertEqual(tb.get_cell(0, "增减(%)"), "5.44%")

    def test_small_value_column_picked_when_header_hints_change(self):
        """建设银行式：6 列全是小数，表头含「变化」，取平均绝对值最小的列作增减列。"""
        vals = [
            ["1.04", "1.02", "0.02", "1.11", "1.13", "1.13"],
            ["1.94", "2.04", "(0.10)", "2.16", "2.22", "2.11"],
        ]
        cols = _build_text_cols("2021年 2020年 变化+/(-) 2019年 2018年 2017年", 6, 2021, vals)
        self.assertEqual(cols, ["2021年", "2020年", "增减(%)", "2019年", "2018年", "2017年"])

    def test_cross_page_continuation_reuses_change_column(self):
        """长江电力式：第 1 页大数值行识别出增减列在第 3 列，第 2 页只剩每股收益行（数值都很小）时沿用。"""
        carry: dict = {"block_text": None, "unit": "", "section": ""}
        page1 = (
            "本年比上年\n"
            "2022年 2021年 2020年\n"
            "增减(%)\n"
            "总资产 327,268,285,047.33 328,563,281,639.20 -0.39 330,827,096,559.03\n"
            "营业收入 52,060,482,557.85 55,646,253,991.83 -6.44 57,783,367,039.83\n"
        )
        t1 = _parse_text_tables(page1, page_no=1, source="长江电力2022年年度报告摘要.pdf", start_no=0, carry=carry, doc_year=2022)
        self.assertEqual(len(t1), 1)
        self.assertEqual(t1[0].headers, ["项目", "2022年", "2021年", "增减(%)", "2020年"])
        page2 = (
            "基本每股收益（元／股 0.9370 1.1553 -18.89 1.1853\n"
            "稀释每股收益（元／股 0.9370 1.1553 -18.89 1.1853\n"
            "4.2 报告期分季度的主要会计数据\n"
        )
        t2 = _parse_text_tables(page2, page_no=2, source="长江电力2022年年度报告摘要.pdf", start_no=1, carry=carry, doc_year=2022)
        self.assertEqual(len(t2), 1)
        self.assertEqual(t2[0].headers, ["项目", "2022年", "2021年", "增减(%)", "2020年"])
        self.assertEqual(t2[0].get_cell(0, "2022年"), "0.9370")
        self.assertEqual(t2[0].get_cell(0, "增减(%)"), "-18.89")

    def test_no_change_column_without_hint_or_percent(self):
        """没有 % 也没有增减字样时，不凭空插入增减列。"""
        vals = [["0.86", "0.83", "0.90"], ["11.57", "11.35", "12.43"]]
        cols = _build_text_cols("2021年 2020年 2019年", 3, 2021, vals)
        self.assertEqual(cols, ["2021年", "2020年", "2019年"])


class TestSplitUnitAndNarrative(unittest.TestCase):
    def test_unit_split_across_two_lines(self):
        """建设银行式：「…以人民币百万」/「元列示） 2021年 …」两行拼起来才是完整单位。"""
        text = (
            "2.3 主要会计数据\n"
            "*（ 除特别注明外，以人民币百万\n"
            "元列示） 2021年 2020年 变化(%) 2019年\n"
            "营业收入 824,246 755,858 9.05 705,629\n"
            "营业利润 378,776 337,246 12.31 326,954\n"
        )
        tables = _tables(text)
        self.assertEqual(len(tables), 1)
        tb = tables[0]
        self.assertEqual(tb.unit, "百万元")
        self.assertEqual(tb.headers, ["项目", "2021年", "2020年", "增减(%)", "2019年"])
        self.assertEqual(tb.get_cell(0, "2021年"), "824,246")

    def test_narrative_sentences_not_parsed_as_table_rows(self):
        """广发证券 / 洛阳钼业式：正文叙述句里的数字不能变成表格数据。"""
        text = (
            "2024年 2023年 2022年\n"
            "营业收入 首次迈入两千亿门槛：2,130亿元，同比增长 14%\n"
            "归母净利润 首破百亿元大关：135亿元，同比增长 64%\n"
            "营业收入 3,949.73亿元，同比下降 21.38%；实现净利润 1,423.01亿元，同比下降 25.54%\n"
        )
        self.assertEqual(_tables(text, doc_year=2024), [])


class TestAccountingStandardSection(unittest.TestCase):
    TEXT = (
        "2.1 按国际财务报告会计准则编制的主要财务数据\n"
        "单位：人民币百万元\n"
        "2024年 2023年\n"
        "归属于母公司股东的净利润 164,684 161,416\n"
        "归属于母公司股东权益 1,515,132 1,451,086\n"
        "2.2 按中国企业会计准则编制的主要财务数据\n"
        "单位：人民币百万元\n"
        "2024年 2023年\n"
        "归属于母公司股东的净利润 164,676 161,414\n"
        "归属于母公司股东权益 1,515,371 1,451,333\n"
    )

    def test_section_label_captured(self):
        tables = _tables(self.TEXT, source="中国石油2024年年度报告摘要.pdf", doc_year=2024)
        self.assertEqual(len(tables), 2)
        self.assertIn("国际财务报告会计准则", tables[0].section)
        self.assertIn("中国企业会计准则", tables[1].section)

    def test_lookup_prefers_chinese_standard(self):
        tables = _tables(self.TEXT, source="中国石油2024年年度报告摘要.pdf", doc_year=2024)
        engine = _engine_for(tables, "中国石油2024年年度报告摘要.pdf")
        hit = engine.lookup_metric("归属于母公司股东的净利润", "2024年", source="中国石油2024年年度报告摘要.pdf")
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit["value"], 164676.0)
        self.assertEqual(hit["citations"][0].table_name, "表2")


class TestPerShareUnitDisplay(unittest.TestCase):
    def test_eps_row_without_unit_label_uses_yuan_per_share(self):
        """银行表格表头单位是「百万元」，但「基本每股收益」行标签不带单位，应按元/股展示。"""
        text = (
            "2021年 2020年 2019年\n"
            "营业收入 824,246 755,858 705,629\n"
            "基本每股收益 0.65 0.59 0.59\n"
        )
        tables = _tables(text)
        # 模拟「表头金额单位为百万元」的表格
        tables[0].unit = "百万元"
        engine = _engine_for(tables, "农业银行2021年年度报告摘要.pdf")
        hit = engine.lookup_metric("基本每股收益", "2021年", source="农业银行2021年年度报告摘要.pdf")
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit["value"], 0.65)
        self.assertEqual(hit["unit"], "元/股")


class TestCommonShareEquityGuard(unittest.TestCase):
    """「归属于本行普通股股东的股东权益」与「归属于上市公司股东的净资产」口径不同（前者扣除了其他权益工具）。"""

    @staticmethod
    def _table(source, headers, rows, unit="百万元"):
        return TableBlock(name="表1", source=source, page=3, headers=headers, rows=rows, unit=unit)

    def test_bank_common_share_equity_not_used_for_net_assets(self):
        """平安银行式：同表有「股东权益」与「归属于本行普通股股东的股东权益」两行，问归母净资产不能落到普通股行。"""
        src = "平安银行2024年年度报告摘要.pdf"
        tb = self._table(src, ["项目", "2024年12月31日", "2023年12月31日"], [
            ["股东权益", "494,842", "472,328"],
            ["归属于本行普通股股东的股东权益", "424,894", "402,384"],
        ])
        engine = _engine_for([tb], src)
        self.assertIsNone(engine.lookup_metric("归属于上市公司股东的净资产", "2024年12月31日", source=src))
        self.assertIsNone(engine.lookup_metric("归属于上市公司股东的净资产", "2024年末", source=src))

    def test_only_common_share_equity_row_still_used(self):
        """中兴通讯式：摘要只披露「归属于上市公司普通股股东的所有者权益」一行时仍按市场惯例沿用。"""
        src = "中兴通讯2021年年度报告摘要.pdf"
        tb = self._table(src, ["项目", "2021年末", "2020年末"], [
            ["资产总额", "168,763.4", "150,634.9"],
            ["归属于上市公司普通股股东的所有者权益", "51,482.1", "43,296.8"],
            ["归属于上市公司普通股股东的每股净资产", "10.88", "9.39"],
        ])
        engine = _engine_for([tb], src)
        hit = engine.lookup_metric("归属于上市公司股东的净资产", "2021年末", source=src)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit["value"], 51482.1)

    def test_common_share_net_profit_still_used(self):
        """问归母净利润时，普通股股东净利润行仍可用（银行/有永续债公司的常见写法）。"""
        src = "中兴通讯2021年年度报告摘要.pdf"
        tb = self._table(src, ["项目", "2021年", "2020年"], [
            ["归属于上市公司普通股股东的净利润", "6,812.9", "4,259.8"],
        ])
        engine = _engine_for([tb], src)
        hit = engine.lookup_metric("归属于上市公司股东的净利润", "2021年", source=src)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit["value"], 6812.9)


class TestAdjustedColumnOrder(unittest.TestCase):
    def test_headerless_5col_uses_yoy_consistency_to_order_qualifiers(self):
        """海尔智家2022式：无表头 5 列「本年 | 上年调整后 | 上年调整前 | 增减 | 上上年」，
        调整前/调整后顺序按「哪列的同比更接近增减列」判断（披露增减按调整后口径算）。"""
        rows = [
            ["总资产", "235,842,254,826.77", "217,741,133,577.31", "217,459,494,212.74", "8.31", "203,498,169,276.71"],
            ["营业收入", "243,513,563,670.73", "227,105,817,641.69", "227,556,143,618.17", "7.22", "209,723,430,081.03"],
            ["归母净利润", "14,710,923,491.99", "13,078,840,517.10", "13,067,038,271.85", "12.48", "8,883,129,055.16"],
        ]
        res = _infer_headerless(rows, 2022)
        self.assertIsNotNone(res)
        headers = res[0]
        self.assertEqual(headers, ["", "2022年", "2021年（调整后）", "2021年（调整前）", "增减(%)", "2020年"])


if __name__ == "__main__":
    unittest.main()

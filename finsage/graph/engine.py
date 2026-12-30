"""FinSageEngine：导入与检索的核心引擎。

不依赖 LangGraph 也能直接调用；若安装了 langgraph，则提供 build_graphs() 生成
可可视化的两张 StateGraph。这样既保证"clone 下来就能跑"，又体现课程的双图编排。
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from pathlib import Path

from ..citation import locate_citations
from ..config import LLMConfig, RetrievalConfig, settings
from ..ingestion import build_chunks, parse_markdown, parse_pdf, structure_table
from ..ingestion.table_extractor import find_row_by_label
from ..llm import ABSTAIN_PHRASE, LLMClient, LLMStreamInterrupted
from ..models import Answer, Chunk, Citation
from ..numeric import compute_delta, compute_ratio, compute_yoy, parse_number
from ..numeric.parser import extract_numbers
from ..observability import trace_var
from ..retrieval import BM25Index, VectorIndex, rerank, rrf_fuse, tokenize

logger = logging.getLogger(__name__)

_ABSTAIN_TEXT = "资料中未找到相关信息，无法回答该问题。"
_CITATION_MARK = re.compile(r"[\[【]\s*(?:来源|资料)?\s*\d+\s*[\]】]")
_ABSTAIN_HINTS = (ABSTAIN_PHRASE, "未找到相关", "未披露", "未提及", "没有披露", "无法回答", "无法确定", "资料不足", "没有找到")
# 解释型拒答的补充措辞（如「银行报表不含研发费用科目，年报中未单独披露」），仅在 relaxed 模式下、且上限放宽到 300 字时生效
_ABSTAIN_EXTRA_HINTS = (
    "未单独披露", "未单独列示", "未单独列报", "没有单独披露", "未在年报中披露", "未在报告中披露",
    "不含该科目", "不含该报表项目", "未披露该", "未披露相关", "无法提供", "无法给出", "未给出",
)
# 固定拒答话术：模型明确拒答时即使后面附了 500 字以内的解释（如「未披露负债合计，无法计算」）也算拒答
_EXPLICIT_ABSTAIN_HINTS = (ABSTAIN_PHRASE, "资料中未披露相关信息", "无法回答该问题")
_YOY_WORDS = ("同比", "增长率", "增长", "增长了多少", "增速", "涨幅", "增幅", "增长幅度")
# 多年份趋势 / 复合增长率（CAGR）问句识别
_TREND_WORDS = ("趋势", "近三年", "近3年", "近两年", "近2年", "近四年", "近4年", "三年", "历年", "逐年", "各年", "复合增长率", "年复合", "cagr")
_CAGR_WORDS = ("复合增长率", "年复合", "cagr")
# 从趋势问句里剥掉期间/疑问词后剩下的就是指标名
_METRIC_STRIP_WORDS = (
    "近四年", "近4年", "近三年", "近3年", "近两年", "近2年", "三年", "两年", "历年", "逐年", "各年",
    "年复合增长率", "复合增长率", "复合增速", "cagr", "CAGR", "年复合",
    "趋势", "变化", "情况", "分别是多少", "分别是", "分别", "是多少", "为多少", "多少", "怎么样", "怎样", "如何",
    "请问", "帮我", "查一下", "一下", "的", "是", "了", "呢", "吗", "从", "到", "至", "年",
    "？", "?", "，", ",", "、", " ",
)
_DELTA_WORDS = ("差额", "增加", "减少", "变化", "相差", "差多少", "差值", "多多少", "少多少")
# 跨公司差额问法（「A 和 B 的营收相差多少」→ 对比工具求差）
_DIFF_WORDS = ("相差", "差多少", "差额", "差值", "多多少", "少多少")
_LOOKUP_HINTS = ("多少", "是多少", "为多少", "金额", "数值", "几")
_QUARTER_WORDS = ("第一季度", "第二季度", "第三季度", "第四季度", "一季度", "二季度", "三季度", "四季度", "q1", "q2", "q3", "q4")
# 跨公司对比问句识别（无 LLM 的抽取式路径与 Agent 兜底共用）
_COMPARE_CUES = ("哪家", "哪个", "哪一", "谁更", "谁最", "更高", "最高", "比较", "对比", "分别", "谁高", "谁多", "谁大", "哪家高", "哪家多", "谁强")
_COMPARE_METRICS = (
    ("归属于上市公司股东的净利润", ("归属于上市公司股东的净利润", "归母净利润", "净利润")),
    # 比率类指标含「净资产 / 总资产」字样，必须排在金额类之前，否则「净资产收益率」会被误认成「净资产」
    ("净资产收益率", ("净资产收益率", "加权平均净资产收益率", "ROE")),
    ("总资产收益率", ("总资产收益率", "总资产回报率", "ROA")),
    ("归属于上市公司股东的净资产", ("归属于上市公司股东的净资产", "归母净资产", "净资产")),
    ("基本每股收益", ("基本每股收益", "每股收益", "EPS")),
    ("营业收入", ("营业收入", "营业总收入", "营收")),
    ("总资产", ("总资产", "资产总额")),
)
# 表头里带季度/月份信息（如「2025年10-12月」「第一季度」「2025年6月30日」）：按年查数时不能拿这些列顶替年度列
# 「2025年12月31日」「2025年末」「2025年╱2025年12月31日」是全年时点，不算季度/月份列
_QUARTER_HEADER_RE = re.compile(r"(季度|季|[Qq][1-4]|(?<!\d)(?:1-3|4-6|7-9|10-12|1-6|1-9)月)")
_MONTH_DAY_RE = re.compile(r"(?<!\d)(?:1[0-2]|[1-9])月(?!31日)")
# 增减/变动列（如「2025年末比2024年末增减(%)」）虽然带年份，但不是数据列
_CHANGE_HEADER_RE = re.compile(r"(增减|变动|同比|比上年|比年初|比上期|变化)")
# 指标名守卫：数值类问题里点名的指标若在召回片段中完全没出现（例如摘要只有「研发投入」「信息科技投入」
# 而没有「研发费用」，只有总资产/总负债而没有「资产负债率」），覆盖率再高也不能拿无关段落硬答
_GUARD_METRICS: tuple[tuple[str, ...], ...] = (
    ("研发费用", "研发开支", "研发支出"),
    ("研发投入",),
    ("资产负债率", "负债率"),
    ("毛利率",),
    ("净利率", "净利润率", "归母净利润率", "利润率"),
    # 摘要通常不披露的比率类指标：问到时若原文没有该词，不拿总资产/净利润金额硬答
    ("总资产收益率", "总资产回报率", "资产回报率"),
    ("市盈率", "市净率", "股息率", "股息收益率", "投入资本回报率", "分红率", "派息率"),
    ("员工总数", "员工人数", "在职员工"),
    ("商誉",),
    ("海外收入", "境外收入"),
    ("前五大客户", "前五名客户"),
    ("独立董事",),
    ("销售费用",),
    ("管理费用",),
    ("财务费用",),
    ("研发人员",),
    ("审计费用", "审计费"),
    ("现金分红总额", "现金分红总金额", "分红总额", "分红总金额"),
)
# 问句开头的语气词/动词（识别未知公司名时先剥掉）
_LEAD_FILLER_RE = re.compile(
    r"^(?:请问一下|请问|请帮我|帮我|帮忙|请|查一下|查询一下|查询|看一下|看看|分析一下|分析|对比一下|对比|比较一下|比较|那|那么|还有|另外|再|关于|和|与|及)+"
)
# 句首年份/期间定位（其之前的部分视为候选公司名）
_FIRST_PERIOD_RE = re.compile(r"20\d{2}\s*年|近[一二三四五两\d]年|第[一二三四1-4]季度|[Qq][1-4]")
# 无年份问句时的候选公司名（「腾讯控股的营业收入是多少？」）
_NOYEAR_LEAD_RE = re.compile(
    r"^([\u4e00-\u9fffA-Za-z0-9]{2,12}?)(?:的|营业收入|营业总收入|净利润|归母|总资产|净资产|基本每股)"
)
_COMPANY_SPLIT_RE = re.compile(r"[和与、,，及/]|对比|相比")
# 指标核心名词：行匹配时用于识别口径冲突（净利润 vs 净资产、基本 vs 稀释、每股净资产 vs 净资产）
_METRIC_NOUNS = (
    "归属于上市公司股东的净利润", "扣除非经常性损益后的净利润", "净利润", "利润总额", "营业利润",
    "净资产收益率", "总资产收益率", "每股净资产", "每股收益", "净资产", "总资产", "营业收入",
    "营业成本", "现金流量净额", "资产负债率", "毛利率", "净利率", "周转率", "研发费用",
    "销售费用", "管理费用", "财务费用", "货币资金", "应收账款", "存货",
    "负债合计", "负债总额", "股东权益", "所有者权益", "所得税费用",
)


def _is_quarter_header(header: str) -> bool:
    """表头是否为季度/月份/半年度等非全年列；「2025年12月31日」「2025年1-12月」视为全年。"""
    s = re.sub(r"\s+", "", header or "")
    s = s.replace("—", "-").replace("–", "-").replace("－", "-")
    if re.search(r"1-12月", s):
        return False
    if _QUARTER_HEADER_RE.search(s):
        return True
    return bool(_MONTH_DAY_RE.search(s))


def _metric_noun(text: str) -> str | None:
    """取文本中最长的指标核心名词（如「归属于上市公司股东的每股净资产」→「每股净资产」）。"""
    hits = [n for n in _METRIC_NOUNS if n in text]
    return max(hits, key=len) if hits else None


def _normalize_headers(headers: list[str]) -> list[str]:
    """把「2024年（调整前）| 调整后」这类分列的口径列表头补全年份，得到「2024年（调整后）」。

    年报因会计政策变更追溯调整时，常把同一年拆成「调整前 / 调整后」两列且后一列不重复写年份，
    补全后 _time_columns 才能按年份归组并优先取调整后/重述后的列。
    """
    out = list(headers)
    last_year: str | None = None
    for i, h in enumerate(out):
        s = re.sub(r"\s+", "", h or "")
        years = re.findall(r"(20\d{2})", s)
        if len(years) == 1:
            last_year = years[0]
            continue
        if years:
            continue
        if last_year and s in _ADJUSTED_HINTS + ("调整前", "重述前", "追溯前", "合并前"):
            out[i] = f"{last_year}年（{s}）"
    return out
# 疑问词/虚词字符：含这些字符的 bigram 视为问句噪声，不计入覆盖率
_QUESTION_CHARS = set("吗呢吧啊呀哪谁什怎几多时候请问您你")
# 常见财报口语 -> 报表行标签（按长度倒序替换，避免「归母净利润」误伤「扣非归母净利润」）
_ROW_SYNONYMS = {
    "扣非归母净利润": "归属于上市公司股东的扣除非经常性损益的净利润",
    "扣非净利润": "归属于上市公司股东的扣除非经常性损益的净利润",
    "归母净利润": "归属于上市公司股东的净利润",
    "归母净资产": "归属于上市公司股东的净资产",
    "经营现金流": "经营活动产生的现金流量净额",
    "净资产收益率": "加权平均净资产收益率",
    "每股收益": "基本每股收益",
    "营收": "营业收入",
}
# 公司俗称 → 摘要文件名里的公司简称（仅在语料里确实有该公司时生效；全称/简称本身仍走原有匹配）
_COMPANY_ALIASES: dict[str, str] = {
    "茅台": "贵州茅台", "汾酒": "山西汾酒", "老窖": "泸州老窖", "洋河": "洋河股份", "白药": "云南白药",
    "招行": "招商银行", "工行": "工商银行", "建行": "建设银行", "农行": "农业银行", "中行": "中国银行",
    "交行": "交通银行", "太保": "中国太保", "人寿": "中国人寿",
    "万科": "万科A", "京东方": "京东方A", "中兴": "中兴通讯", "中车": "中国中车",
    "中石油": "中国石油", "中石化": "中国石化", "神华": "中国神华", "中移动": "中国移动", "中电信": "中国电信",
    "宁德": "宁德时代", "海螺": "海螺水泥", "隆基": "隆基绿能", "通威": "通威股份",
    "格力": "格力电器", "美的": "美的集团", "海尔": "海尔智家", "海康": "海康威视",
    "海天": "海天味业", "药明": "药明康德", "立讯": "立讯精密", "万华": "万华化学",
    "三一": "三一重工", "上汽": "上汽集团", "爱尔": "爱尔眼科", "古井": "古井贡酒",
    "紫金": "紫金矿业", "宝钢": "宝钢股份", "双汇": "双汇发展", "伊利": "伊利股份",
    "迈瑞": "迈瑞医疗", "讯飞": "科大讯飞", "顺丰": "顺丰控股", "汇川": "汇川技术",
    "恒瑞": "恒瑞医药",
}

# 6 位 A 股代码 → 公司简称（与 scripts/fetch_batch.py 的下载名单一致；只在语料里有该公司时生效）
_STOCK_CODES: dict[str, str] = {
    "600519": "贵州茅台", "000333": "美的集团", "000858": "五粮液", "600036": "招商银行", "601318": "中国平安",
    "300750": "宁德时代", "002594": "比亚迪", "000651": "格力电器", "600887": "伊利股份", "600276": "恒瑞医药",
    "000002": "万科A", "600900": "长江电力", "601088": "中国神华", "603288": "海天味业", "601012": "隆基绿能",
    "300760": "迈瑞医疗", "600030": "中信证券", "002352": "顺丰控股", "600690": "海尔智家", "000568": "泸州老窖",
    "601166": "兴业银行", "600309": "万华化学", "000063": "中兴通讯", "002415": "海康威视", "601899": "紫金矿业",
    "600028": "中国石化", "601857": "中国石油", "000001": "平安银行", "600104": "上汽集团", "601668": "中国建筑",
    "601398": "工商银行", "601288": "农业银行", "601988": "中国银行", "601939": "建设银行", "601328": "交通银行",
    "600016": "民生银行", "002142": "宁波银行", "601601": "中国太保", "601628": "中国人寿", "601336": "新华保险",
    "000538": "云南白药", "600436": "片仔癀", "002304": "洋河股份", "000596": "古井贡酒", "600809": "山西汾酒",
    "000895": "双汇发展", "002714": "牧原股份", "600438": "通威股份", "688981": "中芯国际", "603501": "韦尔股份",
    "002371": "北方华创", "300124": "汇川技术", "300059": "东方财富", "601211": "国泰君安", "601688": "华泰证券",
    "000776": "广发证券", "600048": "保利发展", "600019": "宝钢股份", "603993": "洛阳钼业", "601225": "陕西煤业",
    "600941": "中国移动", "601728": "中国电信", "000725": "京东方A", "002475": "立讯精密", "603259": "药明康德",
    "300015": "爱尔眼科", "000661": "长春高新", "002027": "分众传媒", "601766": "中国中车", "600031": "三一重工",
    "002230": "科大讯飞", "688111": "金山办公", "300033": "同花顺", "600570": "恒生电子", "600585": "海螺水泥",
}
# 摘要只有全年数与分季度表，没有「上半年 / 前三季度」累计数：问句出现这些期间词时不能拿全年数作答
_PARTIAL_PERIOD_WORDS = ("上半年", "下半年", "半年度", "半年报", "前三季度", "前三个季度", "前两季度", "前二季度")
# 口语化盈利问法 → 净利润（未指明口径时再按归母口径处理）
_PROFIT_PHRASES = ("赚了多少钱", "赚多少钱", "赚了多少", "赚多少", "挣了多少钱", "挣多少钱", "挣了多少", "挣多少",
                   "盈利是多少", "盈利多少")


def _apply_profit_phrases(text: str) -> str:
    """把「赚了多少钱 / 盈利多少」等口语盈利问法换成「净利润是多少」（「盈利能力」等非金额问法不动）。"""
    s = text or ""
    for w in _PROFIT_PHRASES:
        s = s.replace(w, "净利润是多少")
    return re.sub(r"盈利(?!能力|水平|质量|状况|情况|模式|预测|同比|增长)", "净利润是多少", s)


# 英文缩写 / 口语指标名 → 中文指标名（英文按词边界匹配，避免误伤单词内部；中文用前后缀约束）
_METRIC_SYNONYMS: tuple[tuple[str, str], ...] = (
    (r"(?<![a-z0-9])roic(?![a-z0-9])", "投入资本回报率"),
    (r"(?<![a-z0-9])roe(?![a-z0-9])", "净资产收益率"),
    (r"(?<![a-z0-9])roa(?![a-z0-9])", "总资产收益率"),
    (r"(?<![a-z0-9])bvps(?![a-z0-9])", "每股净资产"),
    (r"(?<![a-z0-9])eps(?![a-z0-9])", "基本每股收益"),
    (r"(?<![a-z0-9])p\s*/\s*e(?![a-z0-9])", "市盈率"),
    (r"(?<![a-z0-9])p\s*/\s*b(?![a-z0-9])", "市净率"),
    (r"(?<![a-z0-9])gross\s+(?:profit\s+)?margin(?![a-z0-9])", "毛利率"),
    (r"(?<![a-z0-9])net\s+(?:profit\s+)?margin(?![a-z0-9])", "净利率"),
    (r"(?<![a-z0-9])operating\s+margin(?![a-z0-9])", "营业利润率"),
    (r"(?<![a-z0-9])dividend\s+yield(?![a-z0-9])", "股息率"),
    (r"(?<![a-z0-9])debt[\s-]*(?:to[\s-]*)?asset(?:\s+ratio)?(?![a-z0-9])", "资产负债率"),
    (r"研发开支|研发支出", "研发费用"),
    (r"净资产回报率|股东权益回报率", "净资产收益率"),
    (r"(?<!总)资产回报率", "总资产收益率"),
    (r"每股盈利|每股利润", "基本每股收益"),
    (r"(?<!资产)负债率", "资产负债率"),
)


def _apply_metric_synonyms(text: str) -> str:
    """把英文指标缩写（ROE / ROA / EPS / P/E / gross margin…）与口语指标名归一成中文标准指标名。"""
    s = text or ""
    for pattern, repl in _METRIC_SYNONYMS:
        s = re.sub(pattern, repl, s, flags=re.IGNORECASE)
    return s


def _metric_key(text: str) -> str:
    """指标名归一（口语别名 + 行标签写法），用于判断两个指标是否同一口径（如「营收」与「营业总收入」）。"""
    s = re.sub(r"\s+", "", str(text or ""))
    for alias in sorted(_ROW_SYNONYMS, key=len, reverse=True):
        s = s.replace(alias, _ROW_SYNONYMS[alias])
    return _canon_label(s)


def _norm(text: str) -> str:
    """去掉所有空白并转小写，便于中英文混排标签匹配。"""
    return re.sub(r"\s+", "", text or "").lower()


def _strip_paren(text: str) -> str:
    """去掉括号补充说明，如「基本每股收益（元／股）」-> 「基本每股收益」。"""
    return re.sub(r"[（(][^（()）]*[)）]", "", text)


_PERIOD_ROW_RE = re.compile(r"^(20\d{2}年?(末|度)?|\d{4}年?\d{0,2}月?(\d{0,2}日)?)$")
_ADJUSTED_HINTS = ("调整后", "重述后", "追溯后", "合并后")
_EPS_MIX_RE = re.compile(r"基本\s*[/、和及与]\s*稀释每股收益")
_EPS_PAREN_RE = re.compile(r"每股收益[（(](?:基本)?[、/和及与]?稀释[)）]")


def _canon_label(text: str) -> str:
    """统一常见财报行标签写法（银行/保险/央企的叫法差异），便于同一问题跨公司匹配。"""
    s = re.sub(r"\s+", "", text or "")
    # 去掉行标签末尾的脚注编号，如「每股收益（基本与稀释）3」「2023年1」「基本每股收益(1)」
    s = re.sub(r"[（(]\d+[)）]$", "", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff）)])[0-9]$", "", s)
    s = re.sub(r"^其中[：:]", "", s)
    # 交通银行：净利润（归属于母公司股东） / 股东权益（归属于母公司股东）
    s = re.sub(r"净利润[（(]归属于(?:母公司|本公司|本行)(?:普通股)?(?:股东|所有者)[)）]",
               "归属于上市公司股东的净利润", s)
    s = re.sub(r"股东权益[（(]归属于(?:母公司|本公司|本行)(?:普通股)?(?:股东|所有者)[)）]",
               "归属于上市公司股东的净资产", s)
    # 归属于母公司股东 / 本公司股东 / 本行股东 / 上市公司普通股股东 / 母公司所有者 -> 归属于上市公司股东
    s = re.sub(r"归属于(?:母公司|本公司|本行|上市公司)(?:普通股)?(?:股东|所有者)", "归属于上市公司股东", s)
    # 归属于上市公司股东权益 / 归属于上市公司股东的股东权益 / 所有者权益 -> 归属于上市公司股东的净资产
    s = re.sub(r"归属于上市公司股东的?(?:股东)?(?:所有者)?权益(?:合计)?", "归属于上市公司股东的净资产", s)
    s = re.sub(r"(?<!净)资产总计", "总资产", s)
    s = re.sub(r"(?<!净)资产总额", "总资产", s)
    s = s.replace("营业总收入", "营业收入")
    # 基本/稀释每股收益、每股收益（基本与稀释）、基本加权平均每股收益 -> 基本每股收益
    s = s.replace("基本加权平均每股收益", "基本每股收益").replace("稀释加权平均每股收益", "稀释每股收益")
    s = _EPS_MIX_RE.sub("基本每股收益", s)
    s = _EPS_PAREN_RE.sub("基本每股收益", s)
    return s


def _lcs_len(a: str, b: str) -> int:
    """最长公共子串长度（标签很短，直接 DP）。"""
    if not a or not b:
        return 0
    best = 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, start=1):
            if ca == cb:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def _num_close(a: float, b: float, rel: float = 0.01) -> bool:
    """数值近似相等（相对误差），并允许万元/亿元/千元等量纲换算与百分比-小数互换。"""
    if abs(a - b) <= max(abs(b) * rel, 1e-6):
        return True
    for scale in (1e-2, 1e2, 1e-3, 1e3, 1e-4, 1e4, 1e-5, 1e5, 1e-8, 1e8):
        if abs(a - b * scale) <= max(abs(b * scale) * rel, 1e-6):
            return True
    return False


# 表格单位 → 元 的换算系数（跨公司对比时统一口径）
_UNIT_TO_YUAN = {
    "元": 1.0,
    "千元": 1e3,
    "万元": 1e4,
    "百万元": 1e6,
    "千万元": 1e7,
    "亿元": 1e8,
    "十亿元": 1e9,
}


def _company_short_name(source: str) -> str:
    """从文件名提取公司简称：贵州茅台2025年年度报告摘要.pdf -> 贵州茅台。"""
    stem = Path(source).stem
    stem = re.sub(r"20\d{2}\s*年?.*$", "", stem).strip(" _-")
    return stem or Path(source).stem


def _source_year(source: str) -> int | None:
    """从文件名提取报告年度：贵州茅台2023年年度报告摘要.pdf -> 2023；没有年份返回 None。"""
    m = re.search(r"(20\d{2})", Path(source).stem)
    return int(m.group(1)) if m else None


def _parse_year_spec(spec: str | None) -> tuple[list[int] | None, int | None, int]:
    """解析年份范围写法：「2023-2025」「2023、2024、2025」「2025年」「近三年」。

    返回 (显式年份列表 | None, 截止年份 | None, 默认跨度)。
    """
    if not spec:
        return None, None, 3
    s = str(spec).strip().lower()
    span = 3
    if any(k in s for k in ("近两年", "近2年", "两年", "2年")):
        span = 2
    elif any(k in s for k in ("近四年", "近4年", "四年", "4年")):
        span = 4
    m = re.search(r"(20\d{2})\s*年?\s*(?:-|–|—|~|至|到)\s*(20\d{2})", s)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if a > b:
            a, b = b, a
        if 0 < b - a <= 5:
            return list(range(a, b + 1)), None, span
    years = re.findall(r"(20\d{2})", s)
    if len(years) >= 2:
        return sorted({int(y) for y in years}), None, span
    if len(years) == 1:
        return None, int(years[0]), span
    return None, None, span


class FinSageEngine:
    def __init__(
        self,
        chunks: list[Chunk] | None = None,
        retrieval: RetrievalConfig | None = None,
        llm: LLMConfig | None = None,
        use_llm: bool | None = None,
    ):
        self.chunks: list[Chunk] = chunks or []
        self.retrieval = retrieval or RetrievalConfig()
        self.bm25 = BM25Index()
        self.vector = VectorIndex(backend=self.retrieval.embedding_backend)
        # LLM 生成：默认跟随 settings（环境变量 / .env / 网页端设置）；use_llm=False 强制关闭
        if use_llm is False:
            self.llm: LLMClient | None = None
        elif llm is not None:
            client = LLMClient(llm)
            self.llm = client if client.enabled else None
        elif not settings.llm_enabled:
            self.llm = None
        else:
            client = LLMClient()
            self.llm = client if client.enabled else None
        if self.chunks:
            self._build_index()

    def refresh_llm(self) -> None:
        """按当前 settings 重建 LLM 客户端（网页端修改 LLM 设置后调用；关闭时置空）。"""
        if not settings.llm_enabled:
            self.llm = None
            return
        client = LLMClient()
        self.llm = client if client.enabled else None

    def _build_index(self) -> None:
        self.bm25.build(self.chunks)
        if self.retrieval.use_vector:
            self.vector.build(self.chunks)

    # ---------- 导入流程 ----------
    def ingest_file(self, path: str | Path) -> list[Chunk]:
        path = Path(path)
        if path.suffix.lower() == ".pdf":
            parsed = parse_pdf(path)
        else:
            parsed = parse_markdown(path)
        new_chunks = build_chunks(parsed)
        self._merge_chunks(new_chunks)
        return new_chunks

    def _merge_chunks(self, new_chunks: list[Chunk]) -> None:
        existing = {c.chunk_id for c in self.chunks}
        for ch in new_chunks:
            if ch.chunk_id not in existing:
                self.chunks.append(ch)
                existing.add(ch.chunk_id)
        self._build_index()

    def save_index(self, path: str | Path | None = None) -> Path:
        """原子写索引：先写同目录临时文件并 fsync，再 os.replace 替换，避免写到一半崩溃留下损坏索引。"""
        path = Path(path or settings.index_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "chunks": [c.to_dict() for c in self.chunks]}
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{id(self)}.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return path

    @classmethod
    def load_index(cls, path: str | Path | None = None) -> "FinSageEngine":
        path = Path(path or settings.index_path)
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("chunks", []), list):
            raise ValueError("索引文件格式无效：缺少 chunks 列表")
        chunks = [Chunk(**c) for c in data.get("chunks", [])]
        return cls(chunks)

    # ---------- 检索流程 ----------
    @property
    def sources(self) -> list[str]:
        """当前索引包含的文档来源（多文档语料时用于来源过滤与对比）。"""
        seen: list[str] = []
        for ch in self.chunks:
            if ch.source and ch.source not in seen:
                seen.append(ch.source)
        return seen

    def resolve_source(self, name: str | None, period: str | None = None) -> str | None:
        """把用户/模型给的公司名（如「贵州茅台」「茅台」「美的集团」）解析成文档来源。

        同一公司有多个年度文档（如 2021–2025 五份摘要）时：按 period / name 里的年份选对应年度；
        没给年份默认取最新年度。指定年份没有对应文档时，取其后最近的年度文档（摘要含上一年同比列）。
        """
        if not name:
            return None
        key = re.sub(r"\s+", "", str(name))
        if not key:
            return None
        sources = self.sources
        for s in sources:
            if key in (s, Path(s).stem):
                return s
        matched: list[str] = []
        for s in sources:
            if key in s or key in Path(s).stem:
                matched.append(s)
        if not matched:
            # 公司全称/带后缀的写法：取最长前缀命中，如「贵州茅台酒股份有限公司」→「贵州茅台…」
            for s in sources:
                stem = Path(s).stem
                for end in range(len(key), 1, -1):
                    if key[:end] in stem:
                        matched.append(s)
                        break
        if not matched:
            return None
        if len(matched) == 1:
            return matched[0]
        # 多年份文档：按年份消歧
        year = None
        m = re.search(r"(20\d{2})", str(period or "")) or re.search(r"(20\d{2})", key)
        if m:
            year = int(m.group(1))
        dated = sorted((_source_year(s), s) for s in matched if _source_year(s) is not None)
        if year is not None and dated:
            for y, s in dated:
                if y == year:
                    return s
            later = [(y, s) for y, s in dated if y > year]
            if later:
                return later[0][1]
            return dated[-1][1]
        if dated:
            return dated[-1][1]
        return matched[0]

    def _company_hits(self, text: str) -> list[tuple[int, str]]:
        """按出现顺序列出文本里提到的公司（值为文件名里的公司简称），支持全称与常见俗称（如「茅台」→「贵州茅台」）。"""
        q = text or ""
        names: list[str] = []
        for s in self.sources:
            n = _company_short_name(s)
            if n and n not in names:
                names.append(n)
        hits: dict[str, int] = {}
        for n in names:
            pos = q.find(n)
            if pos >= 0:
                hits[n] = pos
        for alias, canon in _COMPANY_ALIASES.items():
            if canon in names and canon not in hits:
                pos = q.find(alias)
                if pos >= 0:
                    hits[canon] = pos
        # 6 位 A 股代码（如「600519」→「贵州茅台」）；只在语料里有该公司时生效，且要求前后不是数字
        for code, canon in _STOCK_CODES.items():
            if canon in names and canon not in hits:
                m = re.search(rf"(?<!\d){code}(?!\d)", q)
                if m:
                    hits[canon] = m.start()
        return sorted(((pos, n) for n, pos in hits.items()), key=lambda x: x[0])

    def infer_source(self, question: str) -> str | None:
        """多文档语料下从问题文本推断公司对应的文档来源（模型/调用方漏传 company 时的兜底）。

        多年份语料（同公司多年度摘要）下同时按问句里的年份选文档；问句未提年份默认最新年度。
        """
        if len(self.sources) <= 1:
            return None
        q = question or ""
        hits = self._company_hits(q)
        if not hits:
            # 公司全称/带后缀的写法：取简称前缀在问句里的最长命中（如「贵州茅台酒股份有限公司」）
            for s in self.sources:
                name = _company_short_name(s)
                for end in range(len(name), 1, -1):
                    if name[:end] in q:
                        hits.append((q.find(name[:end]), name))
                        break
        if not hits:
            return None
        hits.sort(key=lambda x: x[0])
        m = re.search(r"(20\d{2})", q)
        period = f"{m.group(1)}年" if m else None
        return self.resolve_source(hits[0][1], period=period)

    def companies_in_question(self, question: str) -> list[str]:
        """按出现顺序列出问题里提到的公司对应的文档来源（多公司对比题用；多年份时按问句年份选文档）。"""
        q = question or ""
        m = re.search(r"(20\d{2})", q)
        period = f"{m.group(1)}年" if m else None
        out: list[str] = []
        for _pos, name in self._company_hits(q):
            src = self.resolve_source(name, period=period)
            if src and src not in out:
                out.append(src)
        return out

    @staticmethod
    def _metric_from_text(text: str) -> str | None:
        for canonical, aliases in _COMPARE_METRICS:
            if any(a in text for a in aliases):
                return canonical
        return None

    def _try_compare(self, question: str) -> dict | None:
        """识别「A 和 B 哪家更高 / A 的指标占 B 的比重 / A 的指标是 B 的多少倍」类跨公司问句并直接调用 compare_metric。"""
        if len(self.sources) < 2:
            return None
        q = _norm(question)
        is_share = "占" in q and any(k in q for k in ("比例", "占比", "比重", "百分之"))
        is_times = "倍" in q
        if not (any(c in q for c in _COMPARE_CUES) or any(k in q for k in _DIFF_WORDS)
                or is_share or is_times):
            return None
        companies = self.companies_in_question(question)
        if len(companies) < 2:
            return None
        m = re.search(r"(20\d{2})\s*年", q)
        period = f"{m.group(1)}年" if m else None
        op, metric, denominator = "value", None, None
        if any(k in q for k in ("同比增长率", "同比", "增速", "增长率")):
            op = "yoy"
            metric = self._metric_from_text(q)
        elif is_share:
            left, _, right = q.partition("占")
            metric = self._metric_from_text(left)
            denominator = self._metric_from_text(right)
            left_hits = self._company_hits(left)
            right_hits = self._company_hits(right)
            cross = bool(left_hits and right_hits and left_hits[0][1] != right_hits[0][1])
            if metric and cross:
                # 跨公司占比：A 的指标 ÷ B 的同指标（「茅台营业收入占五粮液的比重」）
                op, denominator = "share", None
            elif metric and denominator:
                op = "ratio"
        elif is_times:
            metric = self._metric_from_text(q)
            op = "times"
        else:
            metric = self._metric_from_text(q)
            if metric and any(k in q for k in _DIFF_WORDS):
                op = "diff"
        if not metric or (op == "ratio" and not denominator):
            return None
        res = self.compare_metric(metric, period, op=op, denominator=denominator, companies=companies)
        if not res:
            return None
        if op not in ("share", "times") and not res.get("winner"):
            return None
        return res

    def retrieve(self, question: str, top_k: int | None = None, source: str | None = None) -> list:
        cfg = self.retrieval
        k = top_k or cfg.top_k or settings.top_k
        ranked: dict[str, list] = {}
        if cfg.use_bm25:
            ranked["bm25"] = self.bm25.search(question, top_k=k * 2, source=source)
        if cfg.use_vector:
            ranked["vector"] = self.vector.search(question, top_k=k * 2, source=source)
        if not ranked:
            return []
        fused = rrf_fuse(ranked, k=cfg.rrf_k)
        return rerank(question, fused, top_k=k, backend=cfg.reranker)

    def coverage(self, question: str, items: list) -> float:
        """问题内容词（按 IDF 加权）在 top 召回切片中的覆盖率，用于拒答判定。"""
        q_terms = {t for t in tokenize(question) if not (set(t) & _QUESTION_CHARS)}
        if not q_terms:
            return 1.0
        ctx: set[str] = set()
        for it in items[:3]:
            ctx.update(tokenize(it.chunk.text))
        n = max(1, len(self.chunks))
        total = covered = 0.0
        for t in q_terms:
            df = self.bm25.df.get(t, 0)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            total += idf
            if t in ctx:
                covered += idf
        return covered / total if total else 1.0

    @staticmethod
    def _guarded_metric(question: str) -> tuple[str, ...] | None:
        """问题里点名的守卫指标词组（如「毛利率」「研发费用」「资产负债率」），没有则 None。"""
        q = question or ""
        best: tuple[str, ...] | None = None
        best_len = 0
        for group in _GUARD_METRICS:
            for term in group:
                if term in q and len(term) > best_len:
                    best, best_len = group, len(term)
        return best

    def _metric_missing(self, question: str, items: list) -> bool:
        """问题点名的指标（_GUARD_METRICS 中的词）在召回片段里是否完全没出现。

        用于数值类问题查表/计算失败后的拒答加强：摘要只写「研发投入」时问「研发费用」，
        或只披露总资产/总负债时问「资产负债率」，都不应靠覆盖率凑合给出无关段落。
        """
        best = self._guarded_metric(question)
        if best is None:
            return False
        ctx = "\n".join(it.chunk.text for it in items[:5])
        return not any(term in ctx for term in best)

    def _available_years(self, sources: list[str]) -> set[int]:
        """这些文档能覆盖的年份：文档年度及其上一年（摘要含上年同比列）+ 表格表头里出现的年份列（三年对比列）。"""
        cache = getattr(self, "_years_cache", None)
        if cache is None:
            cache = {}
            self._years_cache = cache
        key = tuple(sources)
        if key in cache:
            return cache[key]
        years: set[int] = set()
        doc_years: set[int] = set()
        for s in sources:
            y = _source_year(s)
            if y is not None:
                doc_years.add(y)
                years.add(y)
                years.add(y - 1)
        lo_y = (min(doc_years) - 4) if doc_years else 0
        hi_y = max(doc_years) if doc_years else 9999
        for s in sources:
            for tb in self._table_blocks(source=s):
                for h in tb.headers:
                    hs = (h or "").strip()
                    if not hs or len(hs) > 24:
                        continue
                    # 排除「2026年3月28日」这类披露/会议日期列（只有 12月31日 这种年末时点算年份列）
                    if re.search(r"(?<!\d)(?:1[0-2]|[1-9])月(?!31日)", hs):
                        continue
                    for m in re.findall(r"(20\d{2})\s*年", hs):
                        yi = int(m)
                        # 只认历史/当期实际数据列：未来年份（如「2026年经营计划」）不是已披露数据
                        if lo_y <= yi <= hi_y:
                            years.add(yi)
        cache[key] = years
        return years

    def _out_of_range_reason(self, question: str, source: str | None) -> str | None:
        """问句点名的年份不在语料覆盖范围（如问 2018 年或 2026 年）时拒答，不拿相邻年份的数字顶替。"""
        if not source:
            return None
        q = question or ""
        if any(k in q for k in _TREND_WORDS):
            return None  # 趋势题由 trend_metric 处理（显式年份越界时同样返回未命中）
        qy: list[int] = []
        for y in re.findall(r"(20\d{2})\s*年", q):
            if int(y) not in qy:
                qy.append(int(y))
        if not qy:
            return None
        srcs = self._trend_sources(source) or [source]
        avail = self._available_years(srcs)
        if not avail:
            return None
        missing = [y for y in qy if y not in avail]
        if not missing:
            return None
        return f"资料中未找到 {missing[0]} 年的数据（当前语料覆盖 {min(avail)}–{max(avail)} 年），无法回答该问题。"

    def _unknown_company_reason(self, question: str) -> str | None:
        """问句点名的公司不在语料里（如「腾讯控股」「华为」）时拒答，避免拿别家公司的数字或同名股东表硬答。"""
        if len(self.sources) <= 1:
            return None
        q = (question or "").strip()
        if not q:
            return None
        m = _FIRST_PERIOD_RE.search(q)
        if m:
            prefix = q[: m.start()]
        else:
            m2 = _NOYEAR_LEAD_RE.match(q)
            prefix = m2.group(1) if m2 else ""
        prefix = _LEAD_FILLER_RE.sub("", prefix).strip(" 　，,、：:的")
        if not prefix:
            return None
        names = {n for n in (_company_short_name(s) for s in self.sources) if n}
        tokens = [t.strip(" 　的") for t in _COMPANY_SPLIT_RE.split(prefix) if t.strip(" 　的")]
        for tok in tokens:
            # 6 位股票代码：在映射表且语料里有该公司才算已知，否则按未知公司拒答
            mcode = re.fullmatch(r"(?:sh|sz|bj)?(\d{6})(?:\.(?:sh|sz|bj))?", tok, flags=re.IGNORECASE)
            if mcode:
                code = mcode.group(1)
                if _STOCK_CODES.get(code) in names:
                    continue
                return f"资料中未包含股票代码「{code}」的财报数据（当前语料覆盖 {len(names)} 家 A 股上市公司），无法回答该问题。"
            if not re.search(r"[\u4e00-\u9fffA-Za-z]", tok):
                continue
            if any(tok == n or tok in n or n in tok for n in names):
                continue
            # 常见俗称（「茅台」「招行」等）能解析到语料里的公司，不算未知公司
            if any(alias in tok and canon in names for alias, canon in _COMPANY_ALIASES.items()):
                continue
            if any(k in tok for k in ("营业收入", "净利润", "总资产", "净资产", "每股", "同比", "增长", "占比", "趋势", "多少", "哪家", "哪些")):
                continue
            return f"资料中未包含「{tok}」的财报数据（当前语料覆盖 {len(names)} 家 A 股上市公司），无法回答该问题。"
        return None

    @staticmethod
    def _numeric_intent(question: str) -> bool:
        """问题是否在问数值（多少/占比/增长率/差额等）。"""
        if any(k in question for k in _LOOKUP_HINTS + _YOY_WORDS + _DELTA_WORDS):
            return True
        return "占" in question and ("比" in question or "比例" in question)

    @staticmethod
    def _looks_like_abstain(text: str, relaxed: bool = False) -> bool:
        """识别 LLM 的拒答回复（要求简短且含固定拒答话术）。

        - 明确出现固定拒答话术（「资料中未找到相关信息」「无法回答该问题」）时，即使后面附了
          500 字以内的解释（如「已查到总资产与净资产，但未披露负债合计，无法计算」）也算拒答；
        - relaxed=True 用于「工具未查到确定值、只有检索片段」的场合：模型可能用一段较长的话
          解释为什么答不了（如「年报中未单独披露研发费用，仅披露了信息科技投入…」），
          此时放宽到 300 字并接受「未单独披露/不含该科目」等措辞；
        - 已有确定性数值结论时保持 120 字上限，避免把带数据的正常答案误判为拒答。
        """
        t = _CITATION_MARK.sub("", (text or "").strip())
        if not t:
            return False
        if len(t) <= 500 and any(k in t for k in _EXPLICIT_ABSTAIN_HINTS):
            return True
        if len(t) <= 120:
            return any(k in t for k in _ABSTAIN_HINTS)
        if relaxed and len(t) <= 300:
            return any(k in t for k in _ABSTAIN_HINTS + _ABSTAIN_EXTRA_HINTS)
        return False

    @staticmethod
    def _numbers_grounded(text: str, context: str, calc_text: str, question: str) -> bool:
        """LLM 答案里的每个数字都必须能在【资料】/【确定性计算结果】/问题中找到出处。

        按绝对值比对：算式里的项可能带负号（如 1,250,000,000 − 1,000,000,000）。
        """
        clean = _CITATION_MARK.sub("", text)
        nums = extract_numbers(clean)
        if not nums:
            return True
        allowed = extract_numbers(context) + extract_numbers(calc_text) + extract_numbers(question)
        if not allowed:
            return False
        return all(any(_num_close(abs(n), abs(a)) for a in allowed) for n in nums)

    def _latest_year(self) -> int | None:
        """语料里最新的报告年度。"""
        years = [y for y in (_source_year(s) for s in self.sources) if y]
        return max(years) if years else None

    def _expand_relative_years(self, question: str) -> str:
        """把「去年 / 前年 / 今年」等相对年份换成具体年份（以语料最新年度为锚点；问句已有 20xx 年份时不改）。"""
        q = question or ""
        if re.search(r"20\d{2}", q):
            return q
        latest = self._latest_year()
        if latest is None:
            return q
        for word, year in (("前年", latest - 1), ("去年", latest), ("上年", latest),
                           ("今年", latest + 1), ("明年", latest + 2)):
            if word in q:
                q = q.replace(word, f"{year}年")
        return q

    def _ratio_same_metric(self, question: str) -> bool:
        """「A 占 B 的比例」中 A 与 B 归一后是同一指标（如营业收入占营业总收入）→ 占比恒为 100%，不应作答。"""
        m = re.search(r"(.+?)\s*占\s*(.+?)\s*的?(?:比例|比|占比)", question or "")
        if not m:
            return False
        a = _metric_key(self._strip_company_names(re.sub(r"20\d{2}\s*年?(?:末|度)?", "", m.group(1))))
        b = _metric_key(self._strip_company_names(re.sub(r"20\d{2}\s*年?(?:末|度)?", "", m.group(2))))
        return bool(a) and a == b

    def _prepare(self, question: str, source: str | None = None) -> dict:
        """问答前半段（确定性部分）：对比直答 / 召回 / 查表计算 / 拒答判定。

        返回 {"source", "cmp_res"?, "abstain"?, "items"?, "calc_text", "calc_exprs", "calc_cits",
        "value", "unit"}；answer() 与 answer_stream() 共用，保证流式与非流式结论一致。
        """
        question = self._expand_relative_years(question)
        question = _apply_profit_phrases(question)
        question = _apply_metric_synonyms(question)
        if source is None:
            source = self.infer_source(question)
        tr = trace_var.get()
        if tr is not None:
            tr["source"] = source or ""
        # 问句点名的公司不在语料里（如腾讯控股/华为）→ 直接拒答，避免误用别家或同名股东表的数据
        unknown = self._unknown_company_reason(question)
        if unknown is not None:
            if tr is not None:
                tr["route"] = "abstain"
                tr["abstain_reason"] = "unknown_company"
            return {"source": source, "abstain": unknown}
        # 摘要只有全年数与分季度表，没有「上半年 / 前三季度」累计数 → 拒答，不拿全年数顶替
        partial = next((w for w in _PARTIAL_PERIOD_WORDS if w in question), None)
        if partial is not None:
            if tr is not None:
                tr["route"] = "abstain"
                tr["abstain_reason"] = "partial_period"
            return {
                "source": source,
                "abstain": f"资料只披露全年数与分季度数据，没有「{partial}」累计口径，无法回答该问题；请改问全年或具体季度。",
            }
        # 问句点名的年份超出语料覆盖范围（如 2018 年 / 2026 年）→ 拒答，不拿相邻年份数字顶替
        oor = self._out_of_range_reason(question, source)
        if oor is not None:
            if tr is not None:
                tr["route"] = "abstain"
                tr["abstain_reason"] = "year_out_of_range"
            return {"source": source, "abstain": oor}
        # 跨公司对比问句：先走确定性对比工具（不依赖 LLM），多份年报同时入索引时生效
        cmp_res = self._try_compare(question)
        if cmp_res is not None:
            if tr is not None:
                tr["route"] = "compare"
            return {"source": source, "cmp_res": cmp_res}
        t_ret = time.perf_counter()
        items = self.retrieve(question, source=source)
        if tr is not None:
            tr["retrieve_ms"] = round((time.perf_counter() - t_ret) * 1000, 2)
            tr["recalled"] = len(items)
            tr["top_scores"] = [round(it.final_score, 4) for it in items[:5]]
        if not items:
            if tr is not None:
                tr["route"] = "abstain"
                tr["abstain_reason"] = "no_recall"
            return {"source": source, "abstain": _ABSTAIN_TEXT}

        if self._ratio_same_metric(question):
            if tr is not None:
                tr["route"] = "abstain"
                tr["abstain_reason"] = "ratio_same_metric"
            return {
                "source": source,
                "items": items,
                "abstain": "分子与分母是同一指标（口径归一后相同），占比恒为 100%，无法计算；请确认两项指标的口径是否不同。",
            }

        calc = self._try_trend(question, source)
        if calc is None:
            calc = self._try_calculation(question, items, source=source)
        if calc is None and "占" in question and any(k in question for k in ("比", "比例", "占比")):
            # 占比的分子分母分处不同表格（跨页续表）时，退回 compute_metric 的跨表取数
            m = re.search(r"(.+?)\s*占\s*(.+?)\s*的?(?:比例|比|占比)", question)
            if m:
                num_kw = re.sub(r"20\d{2}\s*年?(?:末|度)?", "", m.group(1)).strip()
                den_kw = re.sub(r"20\d{2}\s*年?(?:末|度)?", "", m.group(2)).strip()
                pm = re.search(r"(20\d{2})\s*年", question)
                period = f"{pm.group(1)}年" if pm else None
                res = self.compute_metric(
                    "ratio", self._strip_company_names(num_kw), period,
                    self._strip_company_names(den_kw), source=source,
                )
                if res is not None:
                    calc = (res["text"], res.get("expressions", []), res["citations"], res["value"], res["unit"])
        if calc is None:
            # 数值类问题：问的指标在召回片段里根本没出现 → 直接拒答（不靠覆盖率硬答）
            if self._numeric_intent(question) and self._metric_missing(question, items):
                if tr is not None:
                    tr["route"] = "abstain"
                    tr["abstain_reason"] = "metric_missing"
                return {"source": source, "items": items, "abstain": _ABSTAIN_TEXT}
            threshold = (
                settings.abstain_min_coverage_numeric
                if self._numeric_intent(question)
                else settings.abstain_min_coverage
            )
            cov = self.coverage(question, items)
            if tr is not None:
                tr["coverage"] = round(float(cov), 4)
            if cov < threshold:
                if tr is not None:
                    tr["route"] = "abstain"
                    tr["abstain_reason"] = "low_coverage"
                return {"source": source, "items": items, "abstain": _ABSTAIN_TEXT}
            calc_text, calc_exprs, calc_cits, value, unit = "", [], [], None, ""
        else:
            calc_text, calc_exprs, calc_cits, value, unit = calc
            if tr is not None:
                tr["route"] = "calc"
        return {
            "source": source,
            "items": items,
            "calc_text": calc_text,
            "calc_exprs": calc_exprs,
            "calc_cits": calc_cits,
            "value": value,
            "unit": unit,
        }

    def answer(self, question: str, source: str | None = None) -> Answer:
        """端到端问答：召回 → 拒答判定 → 数值计算 → LLM 生成 / 抽取式 → 引用溯源。

        source 指定文档来源（多文档语料）；不传时若问题里出现公司名会自动按公司过滤。
        """
        prep = self._prepare(question, source)
        if prep.get("cmp_res") is not None:
            cmp_res = prep["cmp_res"]
            return Answer(
                text=cmp_res["text"],
                citations=list(cmp_res.get("citations") or []),
                mode="extractive",
            )
        if prep.get("abstain"):
            return Answer(text=prep["abstain"], mode="abstain")
        items = prep["items"]
        calc_text, calc_exprs, calc_cits = prep["calc_text"], prep["calc_exprs"], prep["calc_cits"]
        value, unit = prep["value"], prep["unit"]

        context = "\n\n".join(f"[{i+1}] {it.chunk.text}" for i, it in enumerate(items))

        # LLM 生成（配置了 LLM_API_KEY 才启用）：拒答识别 + 数字 grounding 校验，任一不通过则降级
        if self.llm is not None:
            llm_text = self.llm.ask(question, context, calc_text)
            if llm_text:
                if self._looks_like_abstain(llm_text, relaxed=not calc_text):
                    return Answer(text=llm_text, mode="abstain")
                if self._numbers_grounded(llm_text, context, calc_text, question):
                    citations = calc_cits or locate_citations(llm_text, items)
                    return Answer(
                        text=llm_text,
                        citations=citations,
                        calculations=calc_exprs,
                        mode="llm",
                        answer_value=value,
                        answer_unit=unit,
                    )
                logger.warning("LLM 答案含无法溯源的数字，降级为抽取式：%s", llm_text[:80])

        if calc_text:
            text, mode = self._extractive_with_calc(items, calc_text, calc_cits), "extractive"
        else:
            text, mode = self._extractive(question, items), "extractive"

        citations = calc_cits or locate_citations(text, items)
        return Answer(
            text=text,
            citations=citations,
            calculations=calc_exprs,
            mode=mode,
            answer_value=value,
            answer_unit=unit,
        )

    def answer_stream(self, question: str, source: str | None = None):
        """流式问答：产出事件字典（供 API / 前端 SSE 使用），结论与 answer() 一致。

        事件类型：
        - {"type": "status", "stage": "retrieve" | "generate", ...}   阶段提示
        - {"type": "token", "text": "..."}                            文本增量（LLM 逐 token 或确定性答案分块）
        - {"type": "replace", "text": "...", "mode": "..."}           流式内容校验未通过，用兜底答案整体替换
        - {"type": "citations", "citations": [...], "calculations": [...]}
        - {"type": "done", "text": "...", "mode": "...", "answer_value": ..., "answer_unit": "...",
           "citations": [...], "calculations": [...]}
        """
        prep = self._prepare(question, source)
        yield {"type": "status", "stage": "retrieve", "source": prep.get("source")}
        if prep.get("cmp_res") is not None:
            cmp_res = prep["cmp_res"]
            yield from self._stream_final(
                cmp_res["text"], list(cmp_res.get("citations") or []), [], "extractive", None, "",
            )
            return
        if prep.get("abstain"):
            yield from self._stream_final(prep["abstain"], [], [], "abstain", None, "")
            return
        items = prep["items"]
        calc_text, calc_exprs, calc_cits = prep["calc_text"], prep["calc_exprs"], prep["calc_cits"]
        value, unit = prep["value"], prep["unit"]
        context = "\n\n".join(f"[{i+1}] {it.chunk.text}" for i, it in enumerate(items))

        # 流式 LLM 生成：逐 token 输出；结束后统一做拒答识别 + 数字 grounding 校验
        if self.llm is not None:
            yield {"type": "status", "stage": "generate"}
            buf: list[str] = []
            interrupted = False
            try:
                for delta in self.llm.ask_stream(question, context, calc_text):
                    buf.append(delta)
                    yield {"type": "token", "text": delta}
            except LLMStreamInterrupted:
                # 流式输出中途失败：已发出的 token 作废，下面用 replace 事件整体替换为确定性答案
                interrupted = True
                logger.warning("LLM 流式输出中断，丢弃已输出片段并降级为抽取式")
            llm_text = "" if interrupted else "".join(buf).strip()
            if llm_text:
                if self._looks_like_abstain(llm_text, relaxed=not calc_text):
                    yield {"type": "citations", "citations": [], "calculations": list(calc_exprs)}
                    yield {"type": "done", "text": llm_text, "mode": "abstain", "answer_value": None,
                           "answer_unit": "", "citations": [], "calculations": list(calc_exprs)}
                    return
                if self._numbers_grounded(llm_text, context, calc_text, question):
                    citations = calc_cits or locate_citations(llm_text, items)
                    cits_dict = [c.to_dict() for c in citations]
                    yield {"type": "citations", "citations": cits_dict, "calculations": list(calc_exprs)}
                    yield {"type": "done", "text": llm_text, "mode": "llm", "answer_value": value,
                           "answer_unit": unit, "citations": cits_dict, "calculations": list(calc_exprs)}
                    return
                logger.warning("流式 LLM 答案含无法溯源的数字，替换为抽取式：%s", llm_text[:80])

        # 未配置 LLM / 流式失败 / grounding 未通过：确定性答案分块输出（grounding 失败时先发 replace）
        if calc_text:
            text = self._extractive_with_calc(items, calc_text, calc_cits)
        else:
            text = self._extractive(question, items)
        citations = calc_cits or locate_citations(text, items)
        if self.llm is not None:
            yield {"type": "replace", "text": text, "mode": "extractive"}
            yield from self._stream_final(text, citations, calc_exprs, "extractive", value, unit, emit_tokens=False)
        else:
            yield from self._stream_final(text, citations, calc_exprs, "extractive", value, unit)

    @staticmethod
    def _stream_final(text: str, citations: list, calculations: list, mode: str,
                      value: float | None, unit: str, emit_tokens: bool = True):
        """收尾事件：分块输出正文（可选）+ citations 事件 + done 事件。"""
        if emit_tokens:
            step = 24
            for i in range(0, len(text), step):
                yield {"type": "token", "text": text[i:i + step]}
        cits_dict = [c.to_dict() for c in citations]
        calcs = list(calculations or [])
        yield {"type": "citations", "citations": cits_dict, "calculations": calcs}
        yield {"type": "done", "text": text, "mode": mode, "answer_value": value,
               "answer_unit": unit, "citations": cits_dict, "calculations": calcs}

    # ---------- 数值精准计算 ----------
    def _try_trend(self, question: str, source: str | None = None):
        """趋势 / 复合增长率问句：直接走 trend_metric（支持同公司多年度摘要跨文档取数）。"""
        if not any(k in question for k in _TREND_WORDS):
            return None
        op = "cagr" if any(k in question for k in _CAGR_WORDS) else "trend"
        metric = self._metric_phrase(question)
        if not metric:
            return None
        res = self.trend_metric(metric, self._years_spec_from_question(question), source=source, op=op)
        if res is None:
            return None
        return res["text"], res["expressions"], res["citations"], res["value"], res["unit"]

    def _try_calculation(self, question: str, items: list, source: str | None = None):
        """识别查表 / 同比 / 占比 / 差额类问题，用表格单元格精确作答。

        先只在检索召回的表格里找；多文档语料下检索可能把正文排在表格前面，召回里没有可用的表时
        退回该文档的全部表格再找一次（仍是确定性单元格定位，不引入额外误差）。
        返回 (结论文本, 表达式列表, 引用列表, answer_value, answer_unit)；无法计算时返回 None。
        """
        # 优先在该文档全部表格里按文档顺序定位（与 lookup_metric / 校验脚本一致，避免召回的
        # 分部/母公司表先命中）；只有多文档且问题没带公司名时才退回用检索召回的表格
        q_clean = self._strip_company_names(question)
        if source is not None or len(self.sources) == 1:
            all_tables = list(self._table_blocks(source=source))
            res = self._calc_from_question_tables(q_clean, all_tables)
            if res is not None:
                return res
        table_items = [it for it in items if it.chunk.kind == "table"]
        tables = []
        for it in table_items[:4]:
            tb = structure_table(_chunk_to_table(it.chunk))
            tb.unit = it.chunk.meta.get("unit") or tb.unit
            tb.section = it.chunk.meta.get("section") or tb.section or ""
            tables.append(tb)
        return self._calc_from_question_tables(q_clean, tables)

    def _strip_company_names(self, text: str) -> str:
        """去掉问题里的公司简称，避免行标签匹配被公司名干扰（如「泸州老窖集团有限责任公司」）。"""
        q = text or ""
        names = {_company_short_name(s) for s in self.sources if _company_short_name(s)}
        for s in self.sources:
            name = _company_short_name(s)
            if name and name in q:
                q = q.replace(name, "")
        for alias, canon in _COMPANY_ALIASES.items():
            if canon in names and alias in q:
                q = q.replace(alias, "")
        for code, canon in _STOCK_CODES.items():
            if canon in names:
                q = re.sub(rf"(?<!\d){code}(?!\d)", "", q)
        return q

    def _calc_from_question_tables(self, question: str, tables: list):
        if not tables:
            return None
        if any(k in question for k in _TREND_WORDS):
            # 趋势 / 复合增长率优先于同比（「复合增长率」里也含「增长率」）
            op = "cagr" if any(k in question for k in _CAGR_WORDS) else "trend"
        elif any(k in question for k in _YOY_WORDS):
            op = "yoy"
        elif "占" in question and ("比" in question or "比例" in question):
            op = "ratio"
        elif any(k in question for k in _DELTA_WORDS):
            op = "delta"
        elif any(k in question for k in _LOOKUP_HINTS):
            op = "lookup"
        else:
            return None
        # 先按「行标签完整包含」在所有表里找，全部落空再启用最长公共子串模糊匹配，
        # 避免「归属于上市公司股东的净利润」被同前缀的「…净资产」抢走。
        for allow_lcs in (False, True):
            res = self._calc_from_tables(tables, question, op, allow_lcs)
            if res is not None:
                return res
        return None

    def _metric_phrase(self, question: str) -> str:
        """从趋势类问句里剥掉公司名、年份、疑问词，得到指标名（如「近三年营业收入趋势」→「营业收入」）。"""
        q = self._strip_company_names(question)
        q = re.sub(r"20\d{2}\s*年?", "", q)
        for w in _METRIC_STRIP_WORDS:
            q = q.replace(w, "")
        return q.strip("的 ？?，,")

    @staticmethod
    def _years_spec_from_question(question: str) -> str:
        """从问句里取年份范围写法：2023-2025 / 近三年 / 2025年 / 空（默认近三年）。"""
        q = question or ""
        m = re.search(r"(20\d{2})\s*年?\s*(?:-|–|—|~|至|到)\s*(20\d{2})", q)
        if m:
            return f"{m.group(1)}-{m.group(2)}"
        for w in ("近四年", "近4年", "近三年", "近3年", "近两年", "近2年"):
            if w in q:
                return w
        years = re.findall(r"(20\d{2})\s*年", q)
        if years:
            return years[-1]
        return ""

    def _calc_from_tables(self, tables: list, question: str, op: str, allow_lcs: bool):
        if op == "lookup":
            # 同名指标可能在国际/中国两套准则小节各出现一次：按小节优先级（中国准则优先）挑，而非取第一张表
            hits: list[tuple[int, tuple]] = []
            for tb in tables:
                res = self._lookup_cell(tb, question, allow_lcs=allow_lcs,
                                        want_unit=self._requested_money_unit(question))
                if res is not None:
                    hits.append((self._section_rank(getattr(tb, "section", "")), res))
            if hits:
                hits.sort(key=lambda h: h[0])
                return hits[0][1]
            return None
        for tb in tables:
            if op in ("trend", "cagr"):
                metric = self._metric_phrase(question)
                if not metric:
                    continue
                res = self._trend_from_tables(
                    [tb], metric, self._years_spec_from_question(question), op, allow_lcs,
                )
                if res is not None:
                    return res["text"], res["expressions"], res["citations"], res["value"], res["unit"]
                continue

            # 按年份升序排列时间列，保证 [上期, 本期] 顺序正确
            time_cols = self._time_columns(tb.headers)
            if len(time_cols) < 2:
                continue
            prev_col, curr_col = time_cols[-2], time_cols[-1]

            if op == "ratio":
                # 占比：跨行取「分子指标 / 分母指标」，在同一本期列
                pair = self._match_ratio_rows(tb, question, allow_lcs=allow_lcs)
                if pair is None:
                    continue
                num_row, den_row = pair
                val, expr = compute_ratio(tb.get_cell(num_row, curr_col), tb.get_cell(den_row, curr_col))
                label = "占比"
                used = [(num_row, curr_col), (den_row, curr_col)]
            else:
                row_idx = self._match_row(tb, question, allow_lcs=allow_lcs)
                if row_idx is None:
                    continue
                v_prev, v_curr = tb.get_cell(row_idx, prev_col), tb.get_cell(row_idx, curr_col)
                if op == "yoy":
                    val, expr = compute_yoy(v_curr, v_prev)
                    label = "同比增长率"
                else:
                    val, expr = compute_delta(v_curr, v_prev)
                    label = "差额"
                used = [(row_idx, prev_col), (row_idx, curr_col)]

            if val is None:
                continue
            exprs = [f"{label}：{expr}"]
            cits = [
                Citation(source=tb.source, page=tb.page, table_name=tb.name,
                         row=r + 1, col=c, snippet=tb.get_cell(r, c) or "")
                for r, c in used
            ]
            if op == "delta":
                unit = tb.unit
                text = f"{label}为 {val:,.2f}{(' ' + unit) if unit else ''}（{expr}）"
            else:
                unit = "%"
                text = f"{label}为 {val * 100:.2f}%（{expr}）"
            return text, exprs, cits, val, unit
        return None

    @staticmethod
    def _requested_money_unit(question: str) -> str | None:
        """问句是否指定了金额单位（如「是多少亿元」「折合多少万元」），返回目标单位或 None。"""
        m = re.search(r"(?:多少|几|折合|换算成?|换成)\s*(亿|千万|百万|万|千)?\s*元", question or "")
        if not m:
            return None
        pre = m.group(1)
        return {"亿": "亿元", "千万": "千万元", "百万": "百万元", "万": "万元", "千": "千元", None: "元"}[pre]

    def _lookup_cell(self, tb, question: str, require_period: bool = False, allow_lcs: bool = True,
                     want_unit: str | None = None):
        """单单元格查表：问题命中某行标签 + 某列（年份/季度），直接返回该单元格数值。"""
        q = _norm(question)
        wants_quarter = any(k in q for k in _QUARTER_WORDS)
        row_idx = self._match_row(tb, question, allow_lcs=allow_lcs)
        if row_idx is None:
            return None
        col = self._match_column(tb, question)
        if wants_quarter and (col is None or not any(k in _norm(col) for k in ("季", "q"))):
            return None
        if col is None:
            if require_period:
                return None
            time_cols = self._time_columns(tb.headers)
            if not time_cols:
                return None
            col = time_cols[-1]
        cell = tb.get_cell(row_idx, col)
        val = parse_number(cell)
        if val is None:
            return None
        label = re.sub(r"\s+", "", tb.rows[row_idx][0]) if tb.rows[row_idx] else ""
        raw = cell or ""
        if "%" in raw or "%" in label:
            unit_out, shown = "%", f"{val:,.2f}%"
        else:
            # 行标签里写明单位（如「营业收入（元）」「基本每股收益（元/股）」）时以标签为准
            label_unit = ""
            if re.search(r"元[/／]股", label):
                label_unit = "元/股"
            elif "每股收益" in label or "每股盈利" in label:
                label_unit = "元/股"  # 银行/保险表格的「基本每股收益」行标签常不带单位，不能沿用表头的「百万元」
            elif "每股" in label:
                label_unit = "元"
            else:
                for u in ("百万元", "千万元", "十亿元", "亿元", "万元", "千元", "元"):
                    if u in label:
                        label_unit = u
                        break
            if label_unit:
                unit_out, shown = label_unit, f"{val:,.2f}"
            else:
                unit_out = tb.unit
                shown = f"{val:,.2f}{(' ' + unit_out) if unit_out else ''}"
        cit = Citation(source=tb.source, page=tb.page, table_name=tb.name, row=row_idx + 1, col=col, snippet=raw)
        exprs = [f"查表：{label} @ {col}"]
        note = ""
        if ("净利润" in q and "归属于上市公司股东的净利润" in label
                and not any(k in q for k in ("归母", "归属于", "扣非", "合并", "母公司", "少数股东"))):
            note = "（问题未指明口径，默认按归母口径）"
        if want_unit and want_unit != unit_out and unit_out in _UNIT_TO_YUAN and want_unit in _UNIT_TO_YUAN:
            conv = val * _UNIT_TO_YUAN[unit_out] / _UNIT_TO_YUAN[want_unit]
            text = f"{col}{label}为 {conv:,.2f} {want_unit}（原披露 {shown}，来源：{tb.name}）{note}"
            return text, exprs, [cit], conv, want_unit
        text = f"{col}{label}为 {shown}（来源：{tb.name}）{note}"
        return text, exprs, [cit], val, unit_out

    # ---------- 结构化工具（供 Agent 调用）----------
    def _table_blocks(self, source: str | None = None):
        """按文档顺序遍历所有表格切片，还原为结构化 TableBlock；source 不为空时只遍历该文档。"""
        for ch in self.chunks:
            if ch.kind != "table":
                continue
            if source is not None and ch.source != source:
                continue
            tb = structure_table(_chunk_to_table(ch))
            tb.headers = _normalize_headers(tb.headers)
            tb.unit = ch.meta.get("unit") or tb.unit
            tb.section = ch.meta.get("section") or tb.section or ""
            yield tb

    @staticmethod
    def _section_rank(section: str) -> int:
        """同名指标在国际/中国两套准则小节重复出现时的优先级：中国准则 > 无小节标签 > 国际准则。"""
        s = section or ""
        if not s:
            return 1
        if "中国" in s and "国际" not in s:
            return 0
        return 2

    def lookup_metric(self, metric: str, period: str | None = None, source: str | None = None) -> dict | None:
        """查表工具：返回指定指标在指定期间（年度/季度）的精确单元格值 + 单元格级引用。"""
        metric = _apply_metric_synonyms((metric or "").strip())
        if not metric:
            return None
        q = f"{metric} {period or ''}".strip()
        for allow_lcs in (False, True):
            hits: list[tuple[int, tuple]] = []
            for tb in self._table_blocks(source=source):
                res = self._lookup_cell(tb, q, require_period=bool(period), allow_lcs=allow_lcs)
                if res is not None:
                    hits.append((self._section_rank(getattr(tb, "section", "")), res))
            if hits:
                hits.sort(key=lambda h: h[0])
                text, exprs, cits, val, unit = hits[0][1]
                return {
                    "kind": "value",
                    "text": text,
                    "expressions": exprs,
                    "citations": cits,
                    "value": val,
                    "unit": unit,
                }
        return None

    def _trend_sources(self, source: str | None) -> list[str]:
        """趋势计算涉及的文档：单文档原样返回；多年份语料下展开为同公司全部年度文档。"""
        if source:
            if source in self.sources:
                company = _company_short_name(source)
            else:
                src = self.resolve_source(source)
                if not src:
                    return []
                company = _company_short_name(src)
            same = [s for s in self.sources if _company_short_name(s) == company]
            return same or [source]
        # 未指定来源：语料只包含一家公司（多个年度）时可用，多公司语料下无法确定
        names = {_company_short_name(s) for s in self.sources}
        if len(names) == 1:
            return list(self.sources)
        return []

    @staticmethod
    def _cell_unit(tb, label: str, raw: str) -> str:
        """单元格单位：行标签自带单位优先，其次表单位；含 % 则为百分比。"""
        if "%" in label or "%" in (raw or ""):
            return "%"
        if re.search(r"元[/／]股", label):
            return "元/股"
        for u in ("百万元", "千万元", "十亿元", "亿元", "万元", "千元", "元"):
            if u in label:
                return u
        return tb.unit or ""

    def trend_metric(
        self,
        metric: str,
        years: str | None = None,
        source: str | None = None,
        op: str = "trend",
    ) -> dict | None:
        """多年份趋势 / 复合增长率（CAGR）：同一指标按年份取多期值，算逐年同比与 CAGR。

        years 支持「2023-2025」「2023、2024、2025」「2025年」「近三年」或留空（默认近三年）。
        单份文档时用同表多个年份列；同公司多年份摘要（如 2021–2025 五份 PDF）时跨文档逐年取数
        （每年一个单元格引用），某年缺失会用相邻年度摘要的同比列兜底。
        返回 {"kind": "value", "text", "expressions", "citations", "value", "unit", "series", "cagr"}。
        """
        op = (op or "trend").strip().lower()
        metric = _apply_metric_synonyms((metric or "").strip())
        if op not in ("trend", "cagr") or not metric:
            return None
        srcs = self._trend_sources(source)
        if not srcs:
            return None
        if len(srcs) == 1:
            tables = list(self._table_blocks(source=srcs[0]))
            for allow_lcs in (False, True):
                res = self._trend_from_tables(tables, metric, years, op, allow_lcs)
                if res is not None:
                    res["op"] = op
                    return res
            return None
        # 多年份文档：优先跨文档逐年取数；失败再回退单文档多列
        for allow_lcs in (False, True):
            res = self._trend_across_sources(srcs, metric, years, op, allow_lcs)
            if res is not None:
                res["op"] = op
                return res
        for s in srcs:
            tables = list(self._table_blocks(source=s))
            for allow_lcs in (False, True):
                res = self._trend_from_tables(tables, metric, years, op, allow_lcs)
                if res is not None:
                    res["op"] = op
                    return res
        return None

    def _trend_across_sources(self, sources: list[str], metric: str, years_spec, op: str, allow_lcs: bool):
        """同公司多年份摘要的跨文档趋势：每年从对应年度文档取当年列，缺失时用相邻年度文档兜底。"""
        explicit, end_year, span = _parse_year_spec(years_spec)
        dated = sorted((y, s) for s in sources if (y := _source_year(s)) is not None)
        if len(dated) < 2:
            return None
        avail_years = sorted({y for y, _ in dated} | {y - 1 for y, _ in dated})
        if explicit:
            # 显式年份不按文档是否存在过滤：缺失年度的摘要可用相邻年度摘要的上年列兜底
            years = [y for y in explicit if 2000 <= y <= 2100]
        else:
            ys = [y for y in avail_years if not end_year or y <= end_year]
            years = ys[-span:]
        if len(years) < 2:
            return None

        series: list[dict] = []
        for y in years:
            # 先查该年度自己的摘要，再按年度接近程度查其他年度摘要（如 2021 摘要缺失时用 2022 摘要的上年列）
            order = [s for yy, s in dated if yy == y] + [
                s for yy, s in sorted(dated, key=lambda t: abs(t[0] - y)) if yy != y
            ]
            hit = None
            for s in order:
                tables = list(self._table_blocks(source=s))
                loc = self._locate_cell(tables, metric, f"{y}年", allow_lcs)
                if loc is None:
                    loc = self._locate_cell(tables, metric, f"{y}年末", allow_lcs)
                if loc is None:
                    continue
                tb, row_idx, col, raw = loc
                val = parse_number(raw)
                if val is None:
                    continue
                hit = (tb, row_idx, col, raw, val)
                break
            if hit is None:
                continue
            tb, row_idx, col, raw, val = hit
            label = re.sub(r"\s+", "", tb.rows[row_idx][0]) if tb.rows[row_idx] else metric
            series.append({
                "year": y, "col": col, "raw": raw, "value": val,
                "unit": self._cell_unit(tb, label, raw),
                "label": label, "tb": tb, "row_idx": row_idx,
            })
        if len(series) < 2:
            return None

        # 统一单位：各年单位一致直接使用；都是金额单位时换算到元再比较（如某年按万元披露）
        units = [s["unit"] for s in series]
        label = series[0]["label"]
        if len(set(units)) == 1:
            unit = units[0]
        elif all(u in _UNIT_TO_YUAN for u in units):
            for s in series:
                s["value"] = s["value"] * _UNIT_TO_YUAN[s["unit"]]
                s["unit"] = "元"
            unit = "元"
            # 换算到元后，去掉标签里原单位括号（如「营业收入（万元）」→「营业收入」），避免文案单位自相矛盾
            label = re.sub(
                r"[（(]\s*(?:人民币)?(?:百万元|千万元|十亿元|亿元|万元|千元|元)\s*[)）]", "", label
            ).strip() or label
        else:
            return None

        def fmt(v: float) -> str:
            if unit == "%":
                return f"{v:,.2f}%"
            return f"{v:,.2f}{(' ' + unit) if unit else ''}"

        lines = [f"{series[0]['year']}–{series[-1]['year']}年{label}趋势："]
        exprs: list[str] = []
        for i, s in enumerate(series):
            if i == 0:
                lines.append(f"- {s['year']}年：{fmt(s['value'])}")
                continue
            prev = series[i - 1]
            yv, yexpr = compute_yoy(str(s["value"]), str(prev["value"]))
            if yv is not None:
                lines.append(f"- {s['year']}年：{fmt(s['value'])}（同比 {yv * 100:+.2f}%）")
                exprs.append(f"同比（{s['year']}年）：{yexpr}")
            else:
                lines.append(f"- {s['year']}年：{fmt(s['value'])}")
        first, last = series[0], series[-1]
        n = len(series) - 1
        cagr: float | None = None
        if first["value"] > 0 and last["value"] > 0 and n >= 1:
            cagr = (last["value"] / first["value"]) ** (1.0 / n) - 1.0
            exprs.append(
                f"复合增长率（CAGR）：(({last['value']:,.2f} / {first['value']:,.2f}) ^ (1/{n}) - 1) = {cagr * 100:.2f}%"
            )
            lines.append(f"复合增长率（CAGR）：{cagr * 100:.2f}%（{first['year']}→{last['year']}，{n} 年）")
        cits = [
            Citation(
                source=s["tb"].source, page=s["tb"].page, table_name=s["tb"].name,
                row=s["row_idx"] + 1, col=s["col"], snippet=s["raw"],
            )
            for s in series
        ]
        if op == "cagr":
            if cagr is None:
                return None
            text = "\n".join([
                f"{series[0]['year']}–{series[-1]['year']}年{label}复合增长率（CAGR）为 {cagr * 100:.2f}%"
                f"（{n} 年，{fmt(first['value'])} → {fmt(last['value'])}）",
                *lines[1:],
            ])
            value, out_unit = cagr, "%"
        else:
            text = "\n".join(lines)
            value, out_unit = last["value"], unit
        return {
            "kind": "value",
            "text": text,
            "expressions": exprs,
            "citations": cits,
            "value": value,
            "unit": out_unit,
            "series": [{"period": f"{s['year']}年", "value": s["value"], "unit": unit} for s in series],
            "cagr": cagr,
        }

    def compute_metric(
        self,
        op: str,
        metric: str,
        period: str | None = None,
        denominator: str | None = None,
        source: str | None = None,
    ) -> dict | None:
        """计算工具：op ∈ {yoy, ratio, delta, trend, cagr}，返回精确值、算式与参与计算的原始单元格引用。"""
        op = (op or "").strip().lower()
        metric = _apply_metric_synonyms((metric or "").strip())
        denominator = _apply_metric_synonyms((denominator or "").strip()) or None
        if op not in ("yoy", "ratio", "delta", "trend", "cagr") or not metric:
            return None
        if op in ("trend", "cagr"):
            # period 在这里当作年份范围写法（如「2023-2025」「近三年」；留空取近三年）
            return self.trend_metric(metric, period, source=source, op=op)
        if op == "ratio" and (not denominator or _metric_key(metric) == _metric_key(denominator)):
            # 分子分母同义时占比恒为 100%，通常是规划器把带限定词的指标（如「海外营业收入」）
            # 退化成标准行标签，直接判定未命中。
            return None
        tables = list(self._table_blocks(source=source))
        # 先精确行标签包含，全部落空再模糊匹配；占比允许分子分母跨表（年报表格常跨页拆分）
        for allow_lcs in (False, True):
            res = self._compute_from_tables(tables, op, metric, period, denominator, allow_lcs)
            if res is not None:
                return res
            if op == "ratio":
                res = self._ratio_across_tables(tables, metric, denominator or "", period, allow_lcs)
                if res is not None:
                    return res
        return None

    def _trend_from_tables(self, tables, metric: str, years_spec, op: str, allow_lcs: bool):
        """在一组表格里做多年份趋势：找到指标行 + 年份列，取多期值、逐年同比与 CAGR。"""
        metric = (metric or "").strip()
        if not metric:
            return None
        explicit, end_year, span = _parse_year_spec(years_spec)
        for tb in tables:
            time_cols = self._time_columns(tb.headers)
            if len(time_cols) < 2:
                continue
            row_idx = self._match_row(tb, metric, allow_lcs=allow_lcs)
            if row_idx is None:
                continue
            year_col: dict[int, str] = {}
            for col in time_cols:
                m = re.search(r"(20\d{2})", col)
                if m and int(m.group(1)) not in year_col:
                    year_col[int(m.group(1))] = col
            if len(year_col) < 2:
                continue
            if explicit:
                years = [y for y in explicit if y in year_col]
            else:
                avail = sorted(year_col)
                if end_year:
                    avail = [y for y in avail if y <= end_year]
                years = avail[-span:]
            if len(years) < 2:
                continue
            series: list[dict] = []
            for y in years:
                col = year_col[y]
                raw = tb.get_cell(row_idx, col)
                val = parse_number(raw)
                if val is None:
                    continue
                series.append({"year": y, "col": col, "raw": raw, "value": val})
            if len(series) < 2:
                continue
            label = re.sub(r"\s+", "", tb.rows[row_idx][0]) if tb.rows[row_idx] else ""
            if "%" in label or any("%" in s["raw"] for s in series):
                unit = "%"
            else:
                label_unit = ""
                if re.search(r"元[/／]股", label):
                    label_unit = "元/股"
                else:
                    for u in ("百万元", "千万元", "十亿元", "亿元", "万元", "千元", "元"):
                        if u in label:
                            label_unit = u
                            break
                unit = label_unit or tb.unit or ""

            def fmt(v: float) -> str:
                if unit == "%":
                    return f"{v:,.2f}%"
                return f"{v:,.2f}{(' ' + unit) if unit else ''}"

            lines = [f"{series[0]['year']}–{series[-1]['year']}年{label}趋势："]
            exprs: list[str] = []
            for i, s in enumerate(series):
                if i == 0:
                    lines.append(f"- {s['year']}年：{fmt(s['value'])}")
                    continue
                prev = series[i - 1]
                yv, yexpr = compute_yoy(str(s["value"]), str(prev["value"]))
                if yv is not None:
                    lines.append(f"- {s['year']}年：{fmt(s['value'])}（同比 {yv * 100:+.2f}%）")
                    exprs.append(f"同比（{s['year']}年）：{yexpr}")
                else:
                    lines.append(f"- {s['year']}年：{fmt(s['value'])}")
            first, last = series[0], series[-1]
            n = len(series) - 1
            cagr: float | None = None
            if first["value"] > 0 and last["value"] > 0 and n >= 1:
                cagr = (last["value"] / first["value"]) ** (1.0 / n) - 1.0
                exprs.append(
                    f"复合增长率（CAGR）：(({last['value']:,.2f} / {first['value']:,.2f}) ^ (1/{n}) - 1) = {cagr * 100:.2f}%"
                )
                lines.append(f"复合增长率（CAGR）：{cagr * 100:.2f}%（{first['year']}→{last['year']}，{n} 年）")
            cits = [
                Citation(
                    source=tb.source, page=tb.page, table_name=tb.name,
                    row=row_idx + 1, col=s["col"], snippet=s["raw"],
                )
                for s in series
            ]
            if op == "cagr":
                if cagr is None:
                    return None  # 首期或末期非正，无法计算复合增长率
                text = "\n".join([
                    f"{series[0]['year']}–{series[-1]['year']}年{label}复合增长率（CAGR）为 {cagr * 100:.2f}%"
                    f"（{n} 年，{fmt(first['value'])} → {fmt(last['value'])}）",
                    *lines[1:],
                ])
                value, out_unit = cagr, "%"
            else:
                text = "\n".join(lines)
                value, out_unit = last["value"], unit
            return {
                "kind": "value",
                "text": text,
                "expressions": exprs,
                "citations": cits,
                "value": value,
                "unit": out_unit,
                "series": [{"period": f"{s['year']}年", "value": s["value"], "unit": unit} for s in series],
                "cagr": cagr,
            }
        return None

    def _locate_cell(self, tables, label: str, period: str | None, allow_lcs: bool):
        """在（可能跨页拆分的）多张表中定位某指标某期间的单元格：(table, row_idx, col, raw)。"""
        for tb in tables:
            time_cols = self._time_columns(tb.headers)
            if not time_cols:
                continue
            if period:
                col = self._match_column(tb, period) or self._year_col(time_cols, period)
            else:
                col = time_cols[-1]
            if not col:
                continue
            row_idx = self._match_row(tb, label, allow_lcs=allow_lcs)
            if row_idx is None:
                continue
            raw = tb.get_cell(row_idx, col)
            if parse_number(raw) is None:
                continue
            return tb, row_idx, col, raw
        return None

    def _ratio_across_tables(self, tables, metric: str, denominator: str, period: str | None, allow_lcs: bool):
        """占比的分子/分母分处不同表格（如跨页续表）时的兜底计算，引用分别指向两个单元格。"""
        num = self._locate_cell(tables, metric, period, allow_lcs)
        den = self._locate_cell(tables, denominator, period, allow_lcs)
        if num is None or den is None:
            return None
        if num[0] is den[0] and num[1] == den[1]:
            return None
        val, expr = compute_ratio(num[3], den[3])
        if val is None:
            return None
        cits = [
            Citation(source=tb.source, page=tb.page, table_name=tb.name, row=ri + 1, col=col, snippet=raw)
            for tb, ri, col, raw in (num, den)
        ]
        return {
            "kind": "value",
            "text": f"占比为 {val * 100:.2f}%（{expr}）",
            "expressions": [f"占比：{expr}"],
            "citations": cits,
            "value": val,
            "unit": "%",
        }

    def _compute_from_tables(self, tables, op: str, metric: str, period: str | None,
                             denominator: str | None, allow_lcs: bool):
        for tb in tables:
            time_cols = self._time_columns(tb.headers)
            if len(time_cols) < 2:
                continue
            if period:
                col = self._match_column(tb, period) or self._year_col(time_cols, period)
                if col not in time_cols or time_cols.index(col) == 0:
                    continue
                curr_col, prev_col = col, time_cols[time_cols.index(col) - 1]
            else:
                prev_col, curr_col = time_cols[-2], time_cols[-1]

            if op == "ratio":
                num_row = self._match_row(tb, metric, allow_lcs=allow_lcs)
                den_row = self._match_row(tb, denominator or "", allow_lcs=allow_lcs)
                if num_row is None or den_row is None or num_row == den_row:
                    continue
                val, expr = compute_ratio(tb.get_cell(num_row, curr_col), tb.get_cell(den_row, curr_col))
                label, used = "占比", [(num_row, curr_col), (den_row, curr_col)]
            else:
                row_idx = self._match_row(tb, metric, allow_lcs=allow_lcs)
                if row_idx is None:
                    continue
                v_prev, v_curr = tb.get_cell(row_idx, prev_col), tb.get_cell(row_idx, curr_col)
                if op == "yoy":
                    val, expr = compute_yoy(v_curr, v_prev)
                    label = "同比增长率"
                else:
                    val, expr = compute_delta(v_curr, v_prev)
                    label = "差额"
                used = [(row_idx, prev_col), (row_idx, curr_col)]
            if val is None:
                continue
            exprs = [f"{label}：{expr}"]
            cits = [
                Citation(source=tb.source, page=tb.page, table_name=tb.name,
                         row=r + 1, col=c, snippet=tb.get_cell(r, c) or "")
                for r, c in used
            ]
            if op == "delta":
                unit = tb.unit
                text = f"{label}为 {val:,.2f}{(' ' + unit) if unit else ''}（{expr}）"
            else:
                unit = "%"
                text = f"{label}为 {val * 100:.2f}%（{expr}）"
            return {
                "kind": "value",
                "text": text,
                "expressions": exprs,
                "citations": cits,
                "value": val,
                "unit": unit,
            }
        return None

    def compare_metric(
        self,
        metric: str,
        period: str | None = None,
        op: str = "value",
        denominator: str | None = None,
        companies: list[str] | None = None,
    ) -> dict | None:
        """多文档对比工具：对同一指标在各公司年报中取数（value / yoy / ratio），统一口径后给出高低结论。

        返回 {"kind": "compare", "text", "citations", "items", "winner", ...}；无法对比（命中不足两家、
        指定公司不存在、口径不一致且无法换算）时返回 None 或不可排序的清单。
        """
        op = (op or "value").strip().lower()
        if op not in ("value", "yoy", "ratio", "diff", "share", "times"):
            return None
        metric = _apply_metric_synonyms((metric or "").strip())
        denominator = _apply_metric_synonyms((denominator or "").strip()) or None
        if not metric:
            return None

        sources = list(self.sources)
        if companies:
            picked: list[str] = []
            for c in companies:
                src = self.resolve_source(str(c), period=period)
                if src is None:
                    return None  # 明确指定了公司但语料里没有 → 判定未命中，避免拿别家数据顶替
                if src not in picked:
                    picked.append(src)
            sources = picked
        else:
            # 未指定公司：同公司多年份文档时每家公司取一个年度（按 period 或最新年度），避免同一公司重复对比
            picked = []
            for s in sources:
                name = _company_short_name(s)
                src = self.resolve_source(name, period=period)
                if src and src not in picked:
                    picked.append(src)
            sources = picked
        if len(sources) < 2:
            return None

        rows: list[dict] = []
        for src in sources:
            if op in ("value", "diff", "share", "times"):
                hit = self.lookup_metric(metric, period, source=src)
            elif op == "yoy":
                hit = self.compute_metric("yoy", metric, period, source=src)
            else:
                hit = self.compute_metric("ratio", metric, period, denominator, source=src)
            if not hit:
                # 参与对比的任一家缺数时不排名（否则可能漏掉真正最高的一家），交给上层回退/拒答
                return None
            val, unit = hit["value"], hit["unit"]
            mult = _UNIT_TO_YUAN.get(unit) if op in ("value", "diff", "share", "times") else None
            comparable = val * mult if mult else (val if op in ("yoy", "ratio") or unit == "%" else None)
            rows.append({
                "source": src,
                "name": _company_short_name(src),
                "value": val,
                "unit": unit,
                "comparable": comparable,
                "citations": list(hit.get("citations") or []),
            })
        if len(rows) < 2 or (op in ("diff", "share", "times") and len(rows) != 2):
            return None

        period_txt = f"{period}" if period else ""
        if op in ("share", "times"):
            # 跨公司占比 / 倍数：A 的同指标 ÷ B 的同指标（按出现顺序，A 在前）
            if any(r["comparable"] is None for r in rows) or not rows[1]["comparable"]:
                return None
            num, den = rows[0], rows[1]
            ratio = num["comparable"] / den["comparable"]
            if all(r["unit"] == "%" for r in rows):
                lines = [f"- {r['name']}：{r['value']:.2f}%" for r in rows]
                expr = f"{num['value']:.2f}% ÷ {den['value']:.2f}% = {ratio:.4f}"
            else:
                max_abs = max(abs(r["comparable"]) for r in rows)
                if max_abs >= 1e8:
                    disp_unit, div = "亿元", 1e8
                elif max_abs >= 1e4:
                    disp_unit, div = "万元", 1e4
                else:
                    disp_unit, div = "元", 1.0
                lines = [
                    f"- {r['name']}：{r['comparable'] / div:,.2f} {disp_unit}（原始披露 {r['value']:,.2f} {r['unit']}）".strip()
                    for r in rows
                ]
                expr = f"{num['comparable']:,.2f} ÷ {den['comparable']:,.2f} = {ratio:.4f}"
            header = f"按统一口径对比 {period_txt}{metric}：" if period else f"按统一口径对比{metric}："
            if op == "share":
                concl = (f"结论：{num['name']}{period_txt}{metric}占{den['name']}同指标的 {ratio * 100:.2f}%"
                         f"（算式：{expr}，即 {ratio * 100:.2f}%）。")
            else:
                concl = (f"结论：{num['name']}{period_txt}{metric}是{den['name']}的 {ratio:.2f} 倍"
                         f"（算式：{expr}）。")
            return {
                "kind": "compare",
                "text": "\n".join([header, *lines, concl]),
                "expressions": [expr],
                "citations": [c for r in rows for c in r["citations"]],
                "items": [
                    {"source": r["source"], "name": r["name"], "value": r["value"], "unit": r["unit"],
                     "display": f"{r['value'] * 100:.2f}%" if r["unit"] == "%" else f"{r['value']:,.2f} {r['unit']}".strip()}
                    for r in rows
                ],
                "winner": None,
                "winner_name": None,
            }

        label = {"value": metric, "yoy": f"{metric}同比增长率", "ratio": f"{metric}占比", "diff": f"{metric}差额"}[op]
        can_rank = all(r["comparable"] is not None for r in rows)
        pct_mode = can_rank and all(r["unit"] == "%" for r in rows)
        lines: list[str] = []
        winner = None
        ranked: list[dict] = []
        if op in ("value", "diff") and can_rank and pct_mode:
            # 比率类指标（净资产收益率等，单位 %）：直接按百分数比高低
            for r in rows:
                r["display"] = f"{r['value']:.2f}%"
                lines.append(f"- {r['name']}：{r['display']}")
            header = f"对比 {period_txt}{label}："
            ranked = sorted(rows, key=lambda r: r["comparable"], reverse=True)
            winner = ranked[0] if ranked[0]["comparable"] > ranked[1]["comparable"] else None
        elif op in ("value", "diff") and can_rank:
            # 先统一换算到元，再按量级决定展示单位（亿元 / 万元 / 元）
            max_abs = max(abs(r["comparable"]) for r in rows)
            if max_abs >= 1e8:
                disp_unit, div = "亿元", 1e8
            elif max_abs >= 1e4:
                disp_unit, div = "万元", 1e4
            else:
                disp_unit, div = "元", 1.0
            for r in rows:
                r["display"] = f"{r['comparable'] / div:,.2f} {disp_unit}"
                lines.append(f"- {r['name']}：{r['display']}（原始披露 {r['value']:,.2f} {r['unit']}）".strip())
            header = f"按统一口径（{disp_unit}）对比 {period_txt}{label}："
            ranked = sorted(rows, key=lambda r: r["comparable"], reverse=True)
            winner = ranked[0] if ranked[0]["comparable"] > ranked[1]["comparable"] else None
        elif can_rank:
            for r in rows:
                r["display"] = f"{r['value'] * 100:.2f}%"
                lines.append(f"- {r['name']}：{r['display']}")
            header = f"对比 {period_txt}{label}："
            ranked = sorted(rows, key=lambda r: r["comparable"], reverse=True)
            winner = ranked[0] if ranked[0]["comparable"] > ranked[1]["comparable"] else None
        else:
            for r in rows:
                r["display"] = f"{r['value']:,.2f}{(' ' + r['unit']) if r['unit'] else ''}"
                lines.append(f"- {r['name']}：{r['display']}")
            header = f"对比 {period_txt}{label}（口径不一致，无法排序）："

        if winner is not None:
            others = [r for r in ranked if r is not winner]
            other_txt = "、".join(f"{o['name']} {o['display']}" for o in others)
            word = "最高" if len(ranked) >= 3 else "更高"
            concl = f"结论：{winner['name']}{word}（{winner['display']} > {other_txt}）。"
        elif can_rank:
            same_txt = "、".join(f"{r['name']} {r['display']}" for r in rows)
            concl = f"结论：各公司{label}相同（{same_txt}）。"
        else:
            concl = "结论：披露口径不一致，无法直接比较高低。"

        if op == "diff" and can_rank and len(ranked) == 2 and not pct_mode:
            hi, lo = ranked[0], ranked[1]
            diff_amt = hi["comparable"] - lo["comparable"]
            header = f"按统一口径（{disp_unit}）对比 {period_txt}{metric}："
            concl = (f"结论：{hi['name']}比{lo['name']}多 {diff_amt / div:,.2f} {disp_unit}"
                     f"（{hi['comparable'] / div:,.2f} − {lo['comparable'] / div:,.2f}）。")

        text = "\n".join([header, *lines, concl])
        return {
            "kind": "compare",
            "text": text,
            "expressions": [],
            "citations": [c for r in rows for c in r["citations"]],
            "items": [
                {"source": r["source"], "name": r["name"], "value": r["value"], "unit": r["unit"], "display": r["display"]}
                for r in rows
            ],
            "winner": winner["source"] if winner else None,
            "winner_name": winner["name"] if winner else None,
        }

    @staticmethod
    def _year_col(time_cols: list[str], period: str) -> str | None:
        """期间写法与列名不一致时按年份对齐，如「2025年末」↔「2025年」。"""
        m = re.search(r"(20\d{2})", period or "")
        if not m:
            return None
        year = m.group(1)
        for c in time_cols:
            if year in c:
                return c
        return None

    @staticmethod
    def _time_columns(headers: list[str]) -> list[str]:
        """从表头中提取年度列并按年份升序排列。

        排除季度/月份列（如 2025年10-12月）与增减/变动列（如 2025年末比2024年末增减(%)）；
        同一年份有多列（调整前/调整后、重述前/重述后）时优先取调整后/重述后的列；
        一个表头里挤了多个年份（表格被误并成单列）时不当作期间列。
        """
        by_year: dict[int, list[str]] = {}
        for h in headers:
            if _CHANGE_HEADER_RE.search(h) or _is_quarter_header(h):
                continue
            years = re.findall(r"(20\d{2})", h)
            if len(years) != 1:
                continue
            by_year.setdefault(int(years[0]), []).append(h)
        out: list[str] = []
        for year in sorted(by_year):
            cands = by_year[year]
            pref = next((c for c in cands if any(k in c for k in _ADJUSTED_HINTS)), cands[0])
            out.append(pref)
        return out

    @staticmethod
    def _match_column(tb, question: str) -> str | None:
        """按表头匹配列：表头核心词（去括号）出现在问题里取最长；否则按年份对齐。"""
        q = _norm(question)
        wants_quarter = any(k in q for k in _QUARTER_WORDS)
        best: tuple[int, str] | None = None
        for h in tb.headers:
            if _CHANGE_HEADER_RE.search(h):
                continue
            if not wants_quarter and _is_quarter_header(h):
                continue  # 问的是年度数据，季度/月份列不能顶替
            core = _strip_paren(_norm(h))
            if not core:
                continue
            if core in q and (best is None or len(core) > best[0]):
                best = (len(core), h)
        if best is not None:
            return best[1]
        m = re.search(r"(20\d{2})", q)
        if m:
            year = m.group(1)
            cands = [
                h for h in tb.headers
                if year in h and not _CHANGE_HEADER_RE.search(h)
                and (wants_quarter or not _is_quarter_header(h))
            ]
            if cands:
                return next((h for h in cands if any(k in h for k in _ADJUSTED_HINTS)), cands[0])
        return None

    @staticmethod
    def _label_norm(raw: str) -> str:
        """行标签归一：先去掉脚注标记（如「营业收入注1」「基本每股收益(1)」），再做口语简称替换与口径归一
        （保留括号里的限定，如「净利润（归属于母公司股东）」），最后去括号补充说明并再次归一。"""
        cleaned = re.sub(r"(?:注\s*\d+|[（(]\s*\d{1,2}\s*[)）])\s*$", "", str(raw or "").strip())
        full = _norm(cleaned)
        for alias in sorted(_ROW_SYNONYMS, key=len, reverse=True):
            canonical = _ROW_SYNONYMS[alias]
            if alias in full and canonical not in full:
                full = full.replace(alias, canonical)
        canon = _canon_label(full)
        stripped = _canon_label(_strip_paren(canon))
        return stripped or canon

    @staticmethod
    def _row_compatible(label: str, variant: str, allow_truncated: bool = False) -> bool:
        """行标签与问题口径是否相容：拦截扣非/归母/基本稀释/指标名词冲突的误配。"""
        if "扣除非" in label and "扣除非" not in variant:
            return False
        if "归属于上市公司股东" in variant and "归属于上市公司股东" not in label:
            return False
        if "基本" in variant and "稀释" in label and "基本" not in label:
            return False
        if "稀释" in variant and "基本" in label and "稀释" not in label:
            return False
        ln, vn = _metric_noun(label), _metric_noun(variant)
        if vn and ln and vn != ln:
            return False
        if vn and not ln:
            # 问题有明确指标名词而标签没有：只接受被换行截断的长前缀（如「归属于上市公司股东的净」），
            # 拒绝「资产」这类过短碎片；且只在模糊匹配轮启用，避免截断标签抢在完整行前面
            return allow_truncated and len(label) >= 8 and label in variant
        if vn and len(label) < len(vn):
            return False  # 标签只是指标名词的碎片（如「资产」之于「总资产」）
        return True

    @staticmethod
    def _match_row(tb, question: str, allow_lcs: bool = True) -> int | None:
        """匹配行标签：口语同义词归一 + 行标签写法归一 → 完整标签包含 → 最长公共子串（≥4 字）。

        纯数字/期间标签（如被误当数据行的「2025年」「2025年12月31日」）不算指标行；
        标签与问题口径冲突（净利润/净资产、基本/稀释、扣非/非扣非）时跳过。
        """
        q = _norm(question)
        # 问「净利润率 / 毛利率」等比率时不能落到金额行（如「净利润」）；「同比增长率 / 复合增长率」是增速问法，不算
        q_rate = q
        for w in ("复合增长率", "增长率"):
            q_rate = q_rate.replace(w, "")
        q_asks_rate = "率" in q_rate
        q_syn = q
        for alias in sorted(_ROW_SYNONYMS, key=len, reverse=True):
            canonical = _ROW_SYNONYMS[alias]
            if alias in q_syn and canonical not in q_syn:
                q_syn = q_syn.replace(alias, canonical)
        # 只问「净利润」、没指明口径时默认按归母口径（与对比工具一致），避免只回退成整段摘录
        if "净利润" in q_syn and not any(k in q_syn for k in ("归母", "归属于", "扣非", "合并", "母公司", "少数股东")):
            q_syn = q_syn.replace("净利润", "归属于上市公司股东的净利润")
        variants = tuple({q, q_syn, _canon_label(q), _canon_label(q_syn)})
        rows: list[tuple[int, str, str]] = []  # (idx, label, raw_label)
        for idx, row in enumerate(tb.rows):
            if not row:
                continue
            raw = _norm(row[0])
            raw_label = _strip_paren(raw)
            if len(re.findall(r"[\u4e00-\u9fff]", raw_label)) < 2 or _PERIOD_ROW_RE.match(raw_label):
                continue
            rows.append((idx, FinSageEngine._label_norm(row[0]), raw_label))
        # 「归属于本行普通股股东的股东权益」扣除了其他权益工具，口径不同于「归属于上市公司股东的净资产」；
        # 表里同时有「股东权益」这类非普通股权益行时（如平安银行），问净资产不能用普通股行顶替；
        # 只有普通股权益一行时（如中兴通讯）仍按市场惯例沿用
        equity_q = (
            any(k in q for k in ("净资产", "股东权益", "所有者权益", "权益"))
            and "净利润" not in q and "普通股" not in q and "每股" not in q
        )
        has_plain_equity = any(
            "普通股" not in rl and "每股" not in rl
            and any(k in rl for k in ("股东权益", "所有者权益", "净资产"))
            for _i, _l, rl in rows
        )
        skip_common = equity_q and has_plain_equity
        best: tuple[tuple[int, int, int], int] | None = None
        for idx, label, raw_label in rows:
            if not label:
                continue
            if q_asks_rate and "率" not in label:
                continue
            if skip_common and "普通股" in raw_label:
                continue
            matched = [
                v for v in variants
                if label in v and FinSageEngine._row_compatible(label, v, allow_truncated=allow_lcs)
            ]
            if not matched:
                continue
            # 命中标签越长越具体；同长度时取更接近问题（总长度更短）的标签，避免「扣非后的基本每股收益」压过「基本每股收益」
            score = (len(label), -len(raw_label), -idx)
            if best is None or score > best[0]:
                best = (score, idx)
        if best is not None or not allow_lcs:
            return best[1] if best is not None else None
        best_lcs = (0, None)
        for idx, label, _raw_label in rows:
            if not label:
                continue
            if q_asks_rate and "率" not in label:
                continue
            if skip_common and "普通股" in _raw_label:
                continue
            compat = [v for v in variants if FinSageEngine._row_compatible(label, v, allow_truncated=True)]
            if not compat:
                continue
            # 最长公共子串只在汉字上比较，避免「2025」「集团」这类数字/公司名片段凑够 4 字误配
            l_zh = re.sub(r"[^\u4e00-\u9fff]", "", label)
            if len(l_zh) < 4:
                continue
            n = max(_lcs_len(l_zh, re.sub(r"[^\u4e00-\u9fff]", "", v)) for v in compat)
            if n >= 4 and n > best_lcs[0]:
                best_lcs = (n, idx)
        return best_lcs[1]

    @staticmethod
    def _match_ratio_rows(tb, question: str, allow_lcs: bool = True) -> tuple[int, int] | None:
        """识别「A 占 B 的比例」中的分子行与分母行。"""
        m = re.search(r"(.+?)\s*占\s*(.+?)\s*的?(?:比例|比)", question)
        if not m:
            return None
        num_kw, den_kw = m.group(1), m.group(2)
        # 去掉问题里修饰性的年份/数字
        num_kw = re.sub(r"20\d{2}\s*年?", "", num_kw).strip()
        den_kw = re.sub(r"20\d{2}\s*年?", "", den_kw).strip()
        num_row = find_row_by_label(tb, num_kw) if num_kw else None
        den_row = find_row_by_label(tb, den_kw) if den_kw else None
        if num_row is None:
            num_row = FinSageEngine._match_row(tb, num_kw, allow_lcs=allow_lcs)
        if den_row is None:
            den_row = FinSageEngine._match_row(tb, den_kw, allow_lcs=allow_lcs)
        if num_row is None or den_row is None or num_row == den_row:
            return None
        return num_row, den_row

    @staticmethod
    def _best_snippet(question: str, chunk: Chunk, max_chars: int = 300) -> str:
        """从切片里挑与问题词元重叠最高的句子/表格行，而不是整段截断。"""
        q_terms = set(tokenize(question))
        if chunk.kind == "table":
            lines = [ln for ln in chunk.text.splitlines() if ln.strip()]
            if len(lines) <= 2:
                return "\n".join(lines)[:max_chars]
            title, header, body = lines[0], lines[1], lines[2:]
            scored = []
            for i, ln in enumerate(body):
                scored.append((len(q_terms & set(tokenize(ln))), -i, ln))
            scored.sort(reverse=True)
            picked = [title, header] + [ln for _, _, ln in scored[:2]]
            return "\n".join(picked)[:max_chars]
        text = chunk.text.replace("\n", "")
        # 去掉 PDF 每页重复的页眉（如「XX公司2025年年度报告摘要」）
        text = re.sub(r"^[^。；！？]{0,40}年度报告摘要", "", text)
        sentences = [s.strip() for s in re.split(r"(?<=[。；！？])", text) if s.strip()]
        if not sentences:
            return text[:max_chars]
        scored = []
        for i, s in enumerate(sentences):
            scored.append((len(q_terms & set(tokenize(s))), -i, s))
        scored.sort(reverse=True)
        picked: list[str] = []
        total = 0
        for _, _, s in scored[:2]:
            if picked and total + len(s) > max_chars:
                break
            picked.append(s)
            total += len(s)
        picked.sort(key=sentences.index)
        return "".join(picked)[:max_chars]

    @staticmethod
    def _extractive(question: str, items: list) -> str:
        top = items[0].chunk
        snippet = FinSageEngine._best_snippet(question, top)
        loc = f"《{top.source}》" + (f"第{top.page}页" if top.page else "")
        return f"根据{loc}的相关内容：\n{snippet}"

    @staticmethod
    def _extractive_with_calc(items: list, calc_text: str, calc_cits: list) -> str:
        ref = calc_cits[0] if calc_cits else None
        if ref is not None:
            loc = f"《{ref.source}》" + (f"第{ref.page}页" if ref.page else "") + (f" · {ref.table_name}" if ref.table_name else "")
        else:
            top = items[0].chunk
            loc = f"《{top.source}》" + (f"第{top.page}页" if top.page else "")
        return f"{calc_text}\n\n依据：{loc}。"

    # ---------- LangGraph 可视化双图（可选依赖）----------
    def build_graphs(self):
        """安装 langgraph 后返回 (import_graph, query_graph) 两张 StateGraph。"""
        from langgraph.graph import END, START, StateGraph
        from .state import ImportState, QueryState

        def node_parse(state: ImportState) -> ImportState:
            return {"chunks": self.ingest_file(state["file_path"]), "source": Path(state["file_path"]).name}

        def node_index(state: ImportState) -> ImportState:
            return {"n_chunks": len(self.chunks)}

        ig = StateGraph(ImportState)
        ig.add_node("parse", node_parse)
        ig.add_node("index", node_index)
        ig.add_edge(START, "parse")
        ig.add_edge("parse", "index")
        ig.add_edge("index", END)

        def node_recall(state: QueryState) -> QueryState:
            return {"retrieved": self.retrieve(state["question"])}

        def node_answer(state: QueryState) -> QueryState:
            return {"answer": self.answer(state["question"])}

        qg = StateGraph(QueryState)
        qg.add_node("recall", node_recall)
        qg.add_node("answer", node_answer)
        qg.add_edge(START, "recall")
        qg.add_edge("recall", "answer")
        qg.add_edge("answer", END)
        return ig.compile(), qg.compile()


def _chunk_to_table(chunk: Chunk):
    """从表格切片文本还原 TableBlock（用于计算）。"""
    from ..models import TableBlock
    lines = chunk.text.splitlines()
    headers = [h.strip() for h in lines[1].split("|")] if len(lines) > 1 else []
    rows = [[c.strip() for c in ln.split("|")] for ln in lines[2:]]
    return TableBlock(
        name=chunk.table_name or "表",
        source=chunk.source,
        page=chunk.page,
        headers=headers,
        rows=rows,
    )

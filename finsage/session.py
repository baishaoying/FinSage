"""多轮会话记忆：把省略 / 指代型追问补全为独立问题，供连续对话使用。

解决的问题（都是财报问答里常见的追问方式）：
- 省略指标：「那2024年呢？」「同比增长率呢？」→ 沿用上一轮的指标；
- 省略公司：「那美的集团呢？」「2024年呢？」→ 沿用上一轮的指标 / 期间 / 计算口径；
- 代词指代：「它2024年的研发费用是多少？」「该公司同比增长率呢？」→ 替换为上一轮的公司简称；
- 多文档语料下问题没写公司名时，沿用上一轮的公司（单文档不需要）。

用法：
    conv = Conversation()
    ans = conv.ask(engine, "贵州茅台2025年营业收入是多少？")
    ans = conv.ask(engine, "2024年呢？")          # 自动补全为「贵州茅台2024年营业收入是多少？」
    ans = conv.ask(engine, "同比增长率呢？")       # 自动补全为「贵州茅台2025年营业收入同比增长率是多少？」
    ans = conv.ask(agent, "那美的集团呢？")        # Agent 同样可用
    print(conv.last_resolved)
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .graph.engine import _METRIC_STRIP_WORDS, FinSageEngine, _company_short_name
from .models import Answer

_PRONOUNS = ("这家公司", "该公司", "它", "其")
# 计算口径词（用于从追问里识别 op，也用于从指标短语里剥掉）
_OP_PHRASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("同比增长率", ("同比增长率", "同比增速", "同比增长了多少", "同比增长", "增速")),
    ("同比", ("同比",)),
    ("占比", ("占比", "比例", "比重")),
    ("差额", ("差额", "变化", "增加", "减少")),
)
_OP_STRIP = (
    "同比增长率", "同比增速", "同比增长了多少", "同比增长", "增长率", "增速", "同比",
    "占比", "比例", "比重", "差额", "变化", "增加", "减少",
)
# 追问里的语气词 / 比较词
_SESSION_FILLER = (
    "那么", "那", "还有", "换成", "改为", "再看", "看看", "请问", "帮我", "查一下", "一下",
    "呢", "吗", "的", "是多少", "为多少", "多少", "如何", "怎么样", "怎样",
    "哪家", "哪个", "哪一", "谁更", "谁最", "更高", "最高", "比较", "对比", "分别",
)
_PERIOD_RE = re.compile(r"(20\d{2}\s*年(?:末|度)?|20\d{2}\s*年第[一二三四1-4]季度|第[一二三四1-4]季度|[Qq][1-4])")


@dataclass
class Turn:
    """一轮问答记录：原始问题、补全后的问题、答案与抽取出的对话要素。"""

    question: str
    resolved: str
    answer: str
    mode: str = "extractive"
    company: str | None = None
    metric: str | None = None
    period: str | None = None
    op: str | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)


class Conversation:
    """带有限轮数的会话记忆（默认保留最近 6 轮）。"""

    def __init__(self, max_turns: int = 6):
        self.max_turns = max(1, int(max_turns))
        self.turns: list[Turn] = []
        self.last_resolved: str = ""

    # ---------- 追问补全 ----------
    def resolve(self, question: str, engine: FinSageEngine) -> str:
        """把省略 / 指代型追问补全成独立问题；独立问题原样返回（多文档时补公司名）。"""
        q = (question or "").strip()
        if not q:
            return q
        prev = self.turns[-1] if self.turns else None
        multi_doc = len(engine.sources) > 1

        comps = engine.companies_in_question(q)
        company: str | None = _company_short_name(comps[0]) if comps else None
        # 代词指代 → 替换为上一轮公司
        if not company and prev is not None and prev.company:
            hit = next((p for p in _PRONOUNS if p in q), None)
            if hit:
                company = prev.company
                q = q.replace(hit, company)
        # 多文档下没写公司名 → 沿用上一轮公司（单文档只有一个来源，不需要）
        if not company and multi_doc and prev is not None and prev.company:
            company = prev.company

        metric = self._extract_metric(q, engine)
        period = self._extract_period(q)
        op = self._extract_op(q)

        if metric:
            # 有明确指标 → 独立问题；仅处理「多文档补公司」与「呢」省略期间两种补全
            if "呢" in q and not period and prev is not None and prev.period:
                return self._compose(company if (multi_doc or comps) else None, prev.period, metric, op)
            if company and not comps and multi_doc and company not in q:
                return f"{company}{q}"
            return q

        # 没有指标名 → 追问，沿用上一轮的指标 / 期间 / 口径
        if prev is None or not prev.metric:
            return q
        metric = prev.metric
        period = period or prev.period
        if company is None and multi_doc:
            company = prev.company
        if op is None:
            op = prev.op
        return self._compose(company if (multi_doc or comps) else None, period, metric, op)

    @staticmethod
    def _compose(company: str | None, period: str | None, metric: str, op: str | None) -> str:
        head = f"{company or ''}{period or ''}{metric}"
        if "占" in metric and op in (None, "占比"):
            return f"{head}的比例是多少？"
        if op in ("同比增长率", "同比"):
            return f"{head}同比增长率是多少？"
        if op == "占比":
            return f"{head}占比是多少？"
        if op == "差额":
            return f"{head}与上期的差额是多少？"
        return f"{head}是多少？"

    @staticmethod
    def _extract_metric(question: str, engine: FinSageEngine) -> str | None:
        """从问题里剥掉公司名 / 年份 / 口径词 / 语气词，剩下的就是指标名（无则返回 None）。"""
        q = question or ""
        for p in _PRONOUNS:
            q = q.replace(p, "")
        q = engine._strip_company_names(q)
        q = re.sub(r"20\d{2}\s*年?(?:末|度)?", "", q)
        for w in _OP_STRIP + _SESSION_FILLER + _METRIC_STRIP_WORDS:
            q = q.replace(w, "")
        q = re.sub(r"[\s？?，,。、：:；;（）()\"'“”]", "", q)
        return q if len(q) >= 2 else None

    @staticmethod
    def _extract_period(question: str) -> str | None:
        m = _PERIOD_RE.search(question or "")
        if not m:
            return None
        return re.sub(r"\s+", "", m.group(1))

    @staticmethod
    def _extract_op(question: str) -> str | None:
        q = question or ""
        for phrase, keys in _OP_PHRASES:
            if any(k in q for k in keys):
                return phrase
        return None

    # ---------- 记录与执行 ----------
    def record(self, question: str, resolved: str, answer: Answer, engine: FinSageEngine) -> Turn:
        src = answer.citations[0].source if answer.citations else engine.infer_source(resolved)
        turn = Turn(
            question=question,
            resolved=resolved,
            answer=answer.text,
            mode=answer.mode,
            company=_company_short_name(src) if src else None,
            metric=self._extract_metric(resolved, engine),
            period=self._extract_period(resolved),
            op=self._extract_op(resolved),
            citations=[c.to_dict() for c in answer.citations],
        )
        self.turns.append(turn)
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]
        return turn

    def ask(self, runner: Any, question: str) -> Answer:
        """用 engine 或 FinSageAgent 回答一句追问，并把本轮记入会话。"""
        engine: FinSageEngine = getattr(runner, "engine", runner)
        resolved = self.resolve(question, engine)
        self.last_resolved = resolved
        if hasattr(runner, "run"):
            ans = runner.run(resolved)
        else:
            ans = runner.answer(resolved)
        self.record(question, resolved, ans, engine)
        return ans

    def reset(self) -> None:
        self.turns.clear()
        self.last_resolved = ""

    def history(self) -> list[dict[str, Any]]:
        """导出会话历史（供 API 返回或调试）。"""
        return [
            {
                "question": t.question, "resolved": t.resolved, "answer": t.answer,
                "mode": t.mode, "company": t.company, "metric": t.metric,
                "period": t.period, "op": t.op,
            }
            for t in self.turns
        ]

    # ---------- 持久化（供 API 可选 SQLite 存储） ----------
    def to_dict(self) -> dict[str, Any]:
        return {
            "max_turns": self.max_turns,
            "last_resolved": self.last_resolved,
            "turns": [asdict(t) for t in self.turns],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Conversation":
        conv = cls(max_turns=int(data.get("max_turns") or 6))
        conv.last_resolved = str(data.get("last_resolved") or "")
        turns: list[Turn] = []
        for raw in data.get("turns") or []:
            if not isinstance(raw, dict):
                continue
            known = {k: raw.get(k) for k in ("question", "resolved", "answer", "mode", "company", "metric", "period", "op")}
            turns.append(Turn(
                question=str(known.get("question") or ""),
                resolved=str(known.get("resolved") or ""),
                answer=str(known.get("answer") or ""),
                mode=str(known.get("mode") or "extractive"),
                company=known.get("company"),
                metric=known.get("metric"),
                period=known.get("period"),
                op=known.get("op"),
                citations=list(raw.get("citations") or []),
            ))
        conv.turns = turns[-conv.max_turns:]
        return conv

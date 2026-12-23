"""Agentic RAG：LLM 规划（Function Calling）→ 并行工具执行 → 多轮再规划 → 生成 → 校验 的状态机。

状态图（LangGraph StateGraph；未安装 langgraph 时自动退化为顺序执行）：

    START ─► plan ─(有工具调用)─► act ─┐
              ▲                       │
              └───────────────────────┘   （工具结果回填给模型，进入下一轮；最多 max_rounds 轮）
              │
              └─(无工具调用 / 达到轮次上限)─► respond ─► END

工具（均为确定性实现，见 FinSageEngine）：
- lookup_table(metric, period)      查表：某指标某期间的精确单元格值 + 单元格级引用
- compute_metric(op, metric, ...)   计算：同比(yoy) / 占比(ratio) / 差额(delta)
- search_documents(query)           全文检索：供事实类问题生成答案（LLM 生成 + grounding 校验）
- abstain                           资料不足时拒答

多轮与并行：
- 模型可以在同一轮一次返回多个 tool_calls（例如同时查营业收入与归母净利润），
  Agent 用线程池并行执行（AGENT_PARALLEL_TOOLS=0 可关闭），结果按调用顺序回填为 role=tool 消息；
- 模型看到工具结果后可以继续调用工具（例如先查表、再算同比），直到给出自然语言结论或达到轮次上限
  （AGENT_MAX_ROUNDS，默认 3）；达到上限后再问一次模型（不带 tools）做总结，模型不总结则用确定性结果汇总；
- 任何工具未命中、LLM 失败或 grounding 不通过都会回退到引擎现有管线（确定性计算 + 覆盖率拒答 + 抽取式）。
"""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from .citation import locate_citations
from .config import settings
from .graph.engine import FinSageEngine
from .llm import ABSTAIN_PHRASE, LLMClient
from .models import Answer

logger = logging.getLogger(__name__)

_ABSTAIN_TEXT = "资料中未找到相关信息，无法回答该问题。"
_ABSTAIN_HINTS = (ABSTAIN_PHRASE, "未找到相关", "未披露", "未提及", "没有披露", "无法回答", "无法确定", "资料不足", "没有找到")
_CONTEXT_TOP_N = 3          # 回填给模型的检索片段数
_CONTEXT_SNIPPET = 600      # 每个片段截断字符数
_MAX_CONTEXT_ITEMS = 8      # 多轮累积后最多保留的片段数

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_table",
            "description": "查询财报表格中某个指标在指定期间的数值（如 营业收入、归属于上市公司股东的净利润、总资产、基本每股收益），返回精确数值与单元格引用",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "description": "报表指标名，如 营业收入、归母净利润、总资产"},
                    "period": {"type": "string", "description": "期间，如 2025年、2024年、第三季度；不确定时留空取最新期"},
                },
                "required": ["metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_metric",
            "description": "对财报指标做确定性计算：yoy=同比增长率，ratio=占比(需 denominator)，delta=与上期的差额",
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["yoy", "ratio", "delta"], "description": "计算类型"},
                    "metric": {"type": "string", "description": "指标名，如 营业收入、归母净利润"},
                    "period": {"type": "string", "description": "期间，如 2025年；留空取最新期"},
                    "denominator": {"type": "string", "description": "ratio 时的分母指标，如 营业收入"},
                },
                "required": ["op", "metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "在年报全文中检索相关段落，用于回答文字类/事实类问题（主营业务、销售模式、联系方式、审计机构等）",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "检索关键词或改写后的问题"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "abstain",
            "description": "当资料中没有相关信息、无法回答时使用，不要猜测",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string", "description": "拒答原因"}},
                "required": ["reason"],
            },
        },
    },
]

PLANNER_PROMPT = """你是中文财报问答系统的规划器。你可以调用工具获取财报数据，一次可以调用多个工具，也可以根据工具结果继续调用，直到能回答用户问题。

工具选择规则：
- 问某个指标的具体数值（多少 / 是多少）→ lookup_table
- 问同比增长率 / 增速 / 增长率 → compute_metric(op=yoy)
- 问 A 占 B 的比例 / 占比 → compute_metric(op=ratio, denominator=B)
- 问增加/减少/变化了多少（金额差额）→ compute_metric(op=delta)
- 问题涉及多个指标、多个年份或多个期间时，在同一轮并行发起多个工具调用（如同时查营业收入与归母净利润）
- 如果问题里的指标带限定词（如 海外、境内、某子公司、某产品），而该限定指标不是报表里的标准行，不要用标准指标顶替（例如把「海外营业收入占比」写成 营业收入/营业收入），应改用 search_documents 或 abstain
- 问文字类 / 事实类问题（是什么、是谁、哪些、何时、多少个）→ search_documents
- 资料里明显没有披露的信息（如未披露的指标、未发生的会议）→ abstain

拿到工具结果后：
- 数值 / 计算类结果已是确定性结果，直接采用，不要自行重算或改写数字；
- 工具提示未命中时，可换指标全称、指定期间，或改用其他工具；仍无法回答则只回复"资料中未找到相关信息，无法回答该问题。"
- 回答文字类问题时用 [来源N] 标注资料编号。"""


class AgentState(TypedDict, total=False):
    question: str
    messages: list[dict[str, Any]]      # 规划器的多轮对话历史（assistant tool_calls + tool 结果）
    calls: list[dict[str, Any]]         # 本轮规划出的工具调用
    results: list[dict[str, Any]]       # 本轮工具执行结果
    evidence: list[dict[str, Any]]      # 跨轮累积的工具结果
    round: int                          # 已执行的工具轮次
    final_text: str                     # 模型给出的自然语言结论（直接作答或总结）
    answer: Answer


def _langgraph_available() -> bool:
    try:
        import langgraph.graph  # noqa: F401
        return True
    except Exception:  # pragma: no cover - 取决于本地依赖
        return False


class FinSageAgent:
    """LLM 工具调用 Agent：多轮 plan → act（可并行）→ respond 的 LangGraph 状态机。"""

    def __init__(
        self,
        engine: FinSageEngine,
        llm: LLMClient | None = None,
        use_graph: bool | None = None,
        max_rounds: int | None = None,
        parallel: bool | None = None,
    ):
        self.engine = engine
        self.llm = llm if llm is not None else engine.llm
        if self.llm is None or not self.llm.enabled:
            raise ValueError("FinSageAgent 需要 LLM：请配置 LLM_API_KEY / LLM_BASE_URL 或传入已启用的 LLMClient")
        self.use_graph = _langgraph_available() if use_graph is None else bool(use_graph)
        self.max_rounds = max(0, int(settings.agent_max_rounds if max_rounds is None else max_rounds))
        self.parallel = settings.agent_parallel_tools if parallel is None else bool(parallel)
        self._compiled = None

    # ---------- 状态机节点 ----------
    def _plan(self, state: AgentState) -> dict[str, Any]:
        question = state["question"]
        rnd = int(state.get("round") or 0)
        history = list(state.get("messages") or [])
        messages = [
            {"role": "system", "content": PLANNER_PROMPT},
            {"role": "user", "content": question},
        ] + history

        if rnd >= self.max_rounds:
            # 轮次用尽：不再提供工具，让模型基于已有工具结果做总结
            msg = self.llm.chat_message(messages)
            return {"calls": [], "final_text": (msg or {}).get("content", "") or ""}

        msg = self.llm.chat_message(messages, tools=TOOLS, tool_choice="auto")
        if msg is None:
            return {"calls": [], "final_text": ""}
        calls = msg.get("tool_calls") or []
        if calls:
            return {"calls": calls, "final_text": ""}
        content = (msg.get("content") or "").strip()
        return {"calls": [], "final_text": content}

    def _act(self, state: AgentState) -> dict[str, Any]:
        rnd = int(state.get("round") or 0)
        calls = [
            dict(c, id=c.get("id") or f"call_{rnd}_{i}", name=c.get("name", ""), arguments=c.get("arguments") or {})
            for i, c in enumerate(state.get("calls") or [])
        ]
        results = self._execute_calls(calls, state["question"])
        history = list(state.get("messages") or [])
        # 回填 assistant(tool_calls) + 每个调用对应的 tool 消息，供下一轮规划使用
        history.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": json.dumps(c.get("arguments") or {}, ensure_ascii=False),
                    },
                }
                for c in calls
            ],
        })
        for c, r in zip(calls, results):
            history.append({"role": "tool", "tool_call_id": c["id"], "content": self._format_result(c, r)})
        evidence = list(state.get("evidence") or []) + results
        return {
            "results": results,
            "evidence": evidence,
            "messages": history,
            "round": int(state.get("round") or 0) + 1,
        }

    def _respond(self, state: AgentState) -> dict[str, Any]:
        question = state["question"]
        evidence = list(state.get("evidence") or [])
        final_text = (state.get("final_text") or "").strip()

        values = self._dedupe_values([r for r in evidence if r.get("kind") == "value"])
        contexts = [r for r in evidence if r.get("kind") == "context"]
        abstains = [r for r in evidence if r.get("kind") == "abstain"]
        items = self._merge_items(contexts)
        query = " ".join(str(r.get("query") or "") for r in contexts if r.get("query"))

        # 1) 模型给出了自然语言结论（直接作答，或看到工具结果后的总结）
        if final_text:
            if not evidence:
                return {"answer": self._answer_direct(question, final_text)}
            # 模型明确表示资料中没有相关信息 → 直接拒答（即使工具查到了别的指标，也不能拿来顶替）
            if self.engine._looks_like_abstain(final_text):
                return {"answer": Answer(text=final_text, mode="abstain")}
            context_text = "\n\n".join(it.chunk.text for it in items)
            # 允许的数字出处 = 检索片段 + 工具结果（含引用定位里的页码/行号，模型总结时常会带上）
            calc_text = "\n".join(self._format_result({"name": r.get("tool", "")}, r) for r in values)
            if self.engine._numbers_grounded(final_text, context_text, calc_text, question):
                citations = self._value_citations(values) or locate_citations(final_text, items)
                return {"answer": self._make_answer(final_text, question, values, citations)}
            logger.warning("Agent 生成答案含无法溯源的数字，改用确定性汇总：%s", final_text[:80])

        # 2) 工具已给出确定值：数值与引用直接来自确定性工具，不由 LLM 改写
        if values:
            text = "\n".join(str(r.get("text") or "") for r in values)
            citations = self._value_citations(values)
            if items:
                ctx_ans = self._answer_from_context(question, items, query)
                if not ctx_ans.abstained:
                    text = f"{text}\n\n{ctx_ans.text}"
                    citations = citations + list(ctx_ans.citations)
            ans = self._make_answer(text, question, values, citations)
            ans.calculations = [e for r in values for e in (r.get("expressions") or [])]
            return {"answer": ans}

        # 3) 只有检索片段：覆盖率判定 + LLM 生成 + grounding
        if items:
            return {"answer": self._answer_from_context(question, items, query)}

        # 4) 显式拒答
        if abstains:
            return {"answer": Answer(text=_ABSTAIN_TEXT, mode="abstain")}

        # 5) 工具全部未命中 / LLM 失败：回退到引擎现有管线
        return {"answer": self.engine.answer(question)}

    # ---------- 工具执行 ----------
    def _execute_calls(self, calls: list[dict[str, Any]], question: str) -> list[dict[str, Any]]:
        """执行一轮里的全部工具调用；多个调用时并行执行，结果顺序与调用顺序一致。"""
        if not calls:
            return []
        if len(calls) == 1 or not self.parallel:
            return [self._execute_call(c, question) for c in calls]
        with ThreadPoolExecutor(max_workers=min(4, len(calls))) as pool:
            return list(pool.map(lambda c: self._execute_call(c, question), calls))

    def _execute_call(self, call: dict[str, Any], question: str) -> dict[str, Any]:
        name = call.get("name", "")
        args = call.get("arguments") or {}
        if not isinstance(args, dict):
            args = {}
        try:
            if name == "lookup_table":
                res = self.engine.lookup_metric(str(args.get("metric") or ""), args.get("period"))
            elif name == "compute_metric":
                res = self.engine.compute_metric(
                    str(args.get("op") or ""),
                    str(args.get("metric") or ""),
                    args.get("period"),
                    args.get("denominator"),
                )
                if res is not None:
                    res["op"] = str(args.get("op") or "").strip().lower()
            elif name == "search_documents":
                query = str(args.get("query") or "").strip() or question
                items = self.engine.retrieve(query)
                res = {"kind": "context", "items": items, "query": query}
            elif name == "abstain":
                res = {"kind": "abstain", "reason": str(args.get("reason") or "")}
            else:
                logger.warning("未知工具：%s", name)
                res = None
        except Exception as exc:  # 单个工具异常不影响整轮
            logger.warning("工具 %s 执行失败：%s", name, exc)
            res = None
        if res is None:
            return {"kind": "none", "tool": name}
        res.setdefault("tool", name)
        return res

    @staticmethod
    def _format_result(call: dict[str, Any], res: dict[str, Any]) -> str:
        """把工具结果序列化为 role=tool 消息内容（给模型看，控制在合理长度内）。"""
        kind = res.get("kind")
        if kind == "value":
            cits = res.get("citations") or []
            loc = ""
            if cits:
                c = cits[0]
                loc = f"（来源：《{c.source}》第{c.page}页 {c.table_name} 第{c.row}行 {c.col}列）"
            return f"{res.get('text', '')}{loc}"
        if kind == "context":
            items = res.get("items") or []
            if not items:
                return "未检索到相关段落。"
            parts = []
            for i, it in enumerate(items[:_CONTEXT_TOP_N]):
                ch = it.chunk
                loc = f"《{ch.source}》第{ch.page}页" if ch.page else f"《{ch.source}》"
                parts.append(f"[{i + 1}] {loc} {ch.text[:_CONTEXT_SNIPPET]}")
            return "\n".join(parts)
        if kind == "abstain":
            return "已判定资料中没有相关信息，应拒答。"
        if call.get("name") == "search_documents":
            return "未检索到相关段落。"
        return "未在表格中匹配到该指标或期间（可尝试指标全称、指定年份/季度，或改用 search_documents / abstain）。"

    # ---------- 生成与校验 ----------
    def _answer_from_context(self, question: str, items: list, query: str = "") -> Answer:
        if not items:
            return Answer(text=_ABSTAIN_TEXT, mode="abstain")
        threshold = (
            settings.abstain_min_coverage_numeric
            if self.engine._numeric_intent(question)
            else settings.abstain_min_coverage
        )
        # 覆盖率取「原问题」与「规划器改写后的检索词」两者的较高值：
        # 改写词（如「审计机构 会计师事务所 聘请」）本就来自同一语义，不应因措辞不同被误拒答。
        cov = self.engine.coverage(question, items)
        if query and query != question:
            cov = max(cov, self.engine.coverage(query, items))
        if cov < threshold:
            return Answer(text=_ABSTAIN_TEXT, mode="abstain")
        context = "\n\n".join(f"[{i+1}] {it.chunk.text}" for i, it in enumerate(items))
        text = self.llm.ask(question, context)
        if text:
            if self.engine._looks_like_abstain(text):
                return Answer(text=text, mode="abstain")
            if self.engine._numbers_grounded(text, context, "", question):
                return Answer(text=text, citations=locate_citations(text, items), mode="agent")
            logger.warning("Agent 生成答案含无法溯源的数字，降级为抽取式：%s", text[:80])
        snippet = self.engine._extractive(question, items)
        return Answer(text=snippet, citations=locate_citations(snippet, items), mode="extractive")

    def _answer_direct(self, question: str, content: str) -> Answer:
        items = self.engine.retrieve(question)
        if not content:
            return self.engine.answer(question)
        if self.engine._looks_like_abstain(content):
            return Answer(text=content, mode="abstain")
        context = "\n\n".join(f"[{i+1}] {it.chunk.text}" for i, it in enumerate(items))
        if self.engine._numbers_grounded(content, context, "", question):
            return Answer(text=content, citations=locate_citations(content, items), mode="agent")
        return self.engine.answer(question)

    # ---------- 结果汇总 ----------
    @staticmethod
    def _dedupe_values(values: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for v in values:
            key = str(v.get("text") or "")
            if key in seen:
                continue
            seen.add(key)
            out.append(v)
        return out

    @staticmethod
    def _merge_items(contexts: list[dict[str, Any]]) -> list:
        seen: set[str] = set()
        out: list = []
        for r in contexts:
            for it in r.get("items") or []:
                cid = str(getattr(it.chunk, "chunk_id", id(it.chunk)))
                if cid in seen:
                    continue
                seen.add(cid)
                out.append(it)
                if len(out) >= _MAX_CONTEXT_ITEMS:
                    return out
        return out

    @staticmethod
    def _value_citations(values: list[dict[str, Any]]) -> list:
        return [c for v in values for c in (v.get("citations") or [])]

    @staticmethod
    def _expected_op(question: str) -> str | None:
        """问题的计算意图（与引擎 _try_calculation 的判定顺序一致），用于从多个工具结果里挑主答案。"""
        if any(k in question for k in ("同比", "增长率", "增长", "增长了多少")):
            return "yoy"
        if "占" in question and ("比" in question or "比例" in question):
            return "ratio"
        if any(k in question for k in ("差额", "增加", "减少", "变化")):
            return "delta"
        return None

    def _primary_value(self, question: str, values: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not values:
            return None
        if len(values) == 1:
            return values[0]
        op = self._expected_op(question)
        if op:
            for v in values:
                if v.get("op") == op:
                    return v
            for v in values:
                if v.get("tool") == "compute_metric":
                    return v
        return values[0]

    def _make_answer(self, text: str, question: str, values: list[dict[str, Any]], citations: list) -> Answer:
        primary = self._primary_value(question, values)
        return Answer(
            text=text,
            citations=list(citations),
            mode="agent",
            answer_value=primary.get("value") if primary else None,
            answer_unit=(primary.get("unit", "") if primary else ""),
        )

    # ---------- 状态图 ----------
    @staticmethod
    def _route(state: AgentState) -> str:
        return "act" if state.get("calls") else "respond"

    def build_graph(self):
        """构建 LangGraph StateGraph：plan ⇄ act（多轮），无工具调用时 → respond → END。"""
        from langgraph.graph import END, START, StateGraph

        g = StateGraph(AgentState)
        g.add_node("plan", self._plan)
        g.add_node("act", self._act)
        g.add_node("respond", self._respond)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", self._route, {"act": "act", "respond": "respond"})
        g.add_edge("act", "plan")
        g.add_edge("respond", END)
        return g.compile()

    def run(self, question: str) -> Answer:
        """执行状态机并返回最终答案。"""
        if self.use_graph:
            try:
                if self._compiled is None:
                    self._compiled = self.build_graph()
                out = self._compiled.invoke({"question": question})
                return out["answer"]
            except ImportError:  # pragma: no cover - langgraph 缺失时退化
                self.use_graph = False
                self._compiled = None
        return self._run_sequential(question)

    def _run_sequential(self, question: str) -> Answer:
        state: AgentState = {
            "question": question,
            "messages": [],
            "calls": [],
            "evidence": [],
            "round": 0,
            "final_text": "",
        }
        while True:
            state.update(self._plan(state))  # type: ignore[arg-type]
            if not state.get("calls"):
                break
            state.update(self._act(state))  # type: ignore[arg-type]
        state.update(self._respond(state))  # type: ignore[arg-type]
        return state["answer"]

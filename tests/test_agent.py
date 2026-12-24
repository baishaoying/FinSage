"""Agentic RAG 测试：mock OpenAI 兼容服务端返回工具调用，验证单轮/多轮/并行工具、回退与用量统计。"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finsage.agent import FinSageAgent  # noqa: E402
from finsage.config import LLMConfig  # noqa: E402
from finsage.graph import FinSageEngine  # noqa: E402


def _ok(content: str) -> tuple[int, dict]:
    return 200, {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": "mock-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _tool_calls(calls: list[tuple[str, dict]]) -> tuple[int, dict]:
    return 200, {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": "mock-model",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                    }
                    for i, (name, args) in enumerate(calls)
                ],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _tool_call(name: str, args: dict) -> tuple[int, dict]:
    return _tool_calls([(name, args)])


def _has_tool_result(body: dict) -> bool:
    return any(m.get("role") == "tool" for m in body.get("messages", []))


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        self.server.requests.append(body)  # type: ignore[attr-defined]
        status, payload = self.server.responder(body)  # type: ignore[attr-defined]
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def _responder(tool: str | None, args: dict | None = None, content: str = ""):
    """模拟真实模型：首轮（尚无工具结果）返回工具调用；看到工具结果后返回 content（默认空 → 确定性汇总）。"""
    def respond(body):
        if body.get("tool_choice") == "none":
            return _ok(content)
        if "tools" not in body:
            return _ok(content)
        if _has_tool_result(body):
            return _ok(content)
        if tool is None:
            return _ok(content or "资料中未找到相关信息")
        return _tool_call(tool, args or {})
    return respond


class TestAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.server.requests = []
        cls.server.responder = lambda body: _ok("")
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base_url = f"http://127.0.0.1:{cls.port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.server.requests.clear()

    def _agent(self, responder, use_graph: bool = True, **kwargs) -> FinSageAgent:
        self.server.responder = responder
        engine = FinSageEngine(llm=LLMConfig(api_key="test-key", base_url=self.base_url, model="mock-model"))
        engine.ingest_file("sample_data/demo_report.md")
        return FinSageAgent(engine, use_graph=use_graph, **kwargs)

    def _multi_agent(self, responder, use_graph: bool = True, **kwargs) -> FinSageAgent:
        """两份年报同时在索引里：贵州茅台（元）与美的集团（千元）。"""
        self.server.responder = responder
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        (d / "贵州茅台2025年年度报告摘要.md").write_text(
            "# 贵州茅台 2025 年年度报告摘要\n\n## 主要财务数据\n\n"
            "| 项目 | 2025年 | 2024年 | 单位 |\n| --- | --- | --- | --- |\n"
            "| 营业收入 | 1,000,000,000 | 900,000,000 | 元 |\n"
            "| 归母净利润 | 500,000,000 | 450,000,000 | 元 |\n\n"
            "## 其他\n\n公司董事会秘书为张三。\n",
            encoding="utf-8",
        )
        (d / "美的集团2025年年度报告摘要.md").write_text(
            "# 美的集团 2025 年年度报告摘要\n\n## 主要财务数据\n\n"
            "| 项目 | 2025年 | 2024年 | 单位 |\n| --- | --- | --- | --- |\n"
            "| 营业收入 | 2,000,000 | 1,500,000 | 千元 |\n"
            "| 归母净利润 | 200,000 | 180,000 | 千元 |\n\n"
            "## 其他\n\n公司董事会秘书为李四。\n",
            encoding="utf-8",
        )
        engine = FinSageEngine(llm=LLMConfig(api_key="test-key", base_url=self.base_url, model="mock-model"))
        engine.ingest_file(str(d / "贵州茅台2025年年度报告摘要.md"))
        engine.ingest_file(str(d / "美的集团2025年年度报告摘要.md"))
        return FinSageAgent(engine, use_graph=use_graph, **kwargs)

    # ---------- 单轮工具 ----------
    def test_lookup_tool(self):
        agent = self._agent(_responder("lookup_table", {"metric": "营业收入", "period": "2025年"}))
        ans = agent.run("2025年营业收入是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 1_250_000_000.0)
        self.assertEqual(ans.answer_unit, "元")
        self.assertEqual((ans.citations[0].row, ans.citations[0].col), (1, "2025年"))
        self.assertEqual(agent.llm.usage["calls"], 2)  # 规划 + 看到结果后的收尾
        self.assertGreater(agent.llm.usage["total_tokens"], 0)

    def test_compute_tool(self):
        agent = self._agent(_responder("compute_metric", {"op": "yoy", "metric": "营业收入", "period": "2025年"}))
        ans = agent.run("2025年营业收入同比增长率是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 0.25, places=4)
        self.assertEqual(ans.answer_unit, "%")
        self.assertEqual(len(ans.citations), 2)
        self.assertIn("25.00%", ans.text)

    def test_ratio_tool(self):
        agent = self._agent(_responder("compute_metric", {
            "op": "ratio", "metric": "研发费用", "period": "2025年", "denominator": "营业收入",
        }))
        ans = agent.run("2025年研发费用占营业收入的比例是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 0.15, places=4)

    def test_trend_tool_via_agent(self):
        agent = self._agent(_responder("compute_metric", {
            "op": "cagr", "metric": "营业收入", "period": "2024-2025",
        }))
        ans = agent.run("2024年到2025年营业收入复合增长率是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 0.25, places=4)
        self.assertEqual(ans.answer_unit, "%")
        self.assertIn("复合增长率", ans.text)
        self.assertGreaterEqual(len(ans.citations), 2)  # 两年单元格引用
        # trend 结果的主答案取最新一期数值
        agent2 = self._agent(_responder("compute_metric", {
            "op": "trend", "metric": "营业收入", "period": "近三年",
        }))
        ans2 = agent2.run("近三年营业收入趋势如何？")
        self.assertEqual(ans2.mode, "agent")
        self.assertAlmostEqual(ans2.answer_value, 1_250_000_000.0)
        self.assertIn("2024年", ans2.text)

    def test_agent_conversation_followup(self):
        from finsage.session import Conversation

        questions: list[str] = []

        def respond(body):
            if "tools" not in body:
                return _ok("")
            if _has_tool_result(body):
                return _ok("")
            questions.append(body["messages"][-1]["content"])
            return _tool_call("lookup_table", {"metric": "营业收入", "period": "2025年"})

        conv = Conversation()
        agent = self._agent(respond)
        a1 = agent.run("2025年营业收入是多少？", conversation=conv)
        self.assertEqual(a1.mode, "agent")
        self.assertEqual(conv.last_resolved, "2025年营业收入是多少？")
        agent.run("那2024年呢？", conversation=conv)
        self.assertEqual(conv.last_resolved, "2024年营业收入是多少？")
        self.assertIn("2024年营业收入是多少", questions[-1])
        ans3 = conv.ask(agent, "同比增长率呢？")
        self.assertEqual(ans3.mode, "agent")
        self.assertEqual(conv.last_resolved, "2024年营业收入同比增长率是多少？")
        self.assertIn("2024年营业收入同比增长率是多少", questions[-1])
        self.assertEqual(len(conv.turns), 3)
        self.assertEqual(conv.turns[0].metric, "营业收入")

    def test_search_tool_then_generate(self):
        agent = self._agent(_responder("search_documents", {"query": "实际控制人"},
                                       content="公司实际控制人为示例集团 [来源1]。"))
        ans = agent.run("公司的实际控制人是谁？")
        self.assertEqual(ans.mode, "agent")
        self.assertIn("示例集团", ans.text)
        self.assertTrue(ans.citations)
        self.assertEqual(agent.llm.usage["calls"], 2)  # plan + 看检索结果后生成

    def test_abstain_tool(self):
        agent = self._agent(_responder("abstain", {"reason": "摘要未披露员工人数"}))
        ans = agent.run("公司2025年的员工总数是多少人？")
        self.assertEqual(ans.mode, "abstain")
        self.assertTrue(ans.abstained)

    def test_tool_miss_falls_back_to_engine(self):
        agent = self._agent(_responder("lookup_table", {"metric": "员工总数", "period": "2025年"}))
        ans = agent.run("公司2025年的员工总数是多少人？")
        # lookup 未命中 → 回退引擎管线 → 覆盖率不足拒答
        self.assertEqual(ans.mode, "abstain")

    def test_planner_direct_content(self):
        agent = self._agent(_responder(None, content="公司主营业务为智能终端设备的研发、生产与销售。[来源1]"))
        ans = agent.run("公司的主营业务是什么？")
        self.assertEqual(ans.mode, "agent")
        self.assertIn("智能终端设备的研发、生产与销售", ans.text)
        self.assertTrue(ans.citations)

    # ---------- 并行工具调用 ----------
    def test_parallel_tool_calls(self):
        calls = [
            ("lookup_table", {"metric": "营业收入", "period": "2025年"}),
            ("lookup_table", {"metric": "归母净利润", "period": "2025年"}),
        ]

        def respond(body):
            if "tools" not in body or _has_tool_result(body):
                return _ok("")
            return _tool_calls(calls)

        agent = self._agent(respond)
        ans = agent.run("2025年营业收入和归母净利润分别是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertIn("1,250,000,000", ans.text)
        self.assertIn("180,000,000", ans.text)
        self.assertGreaterEqual(len(ans.citations), 2)
        self.assertEqual(agent.llm.usage["calls"], 2)
        # 同轮两个工具调用只产生 1 条 assistant(tool_calls) + 2 条 tool 消息，且顺序与调用一致
        second = self.server.requests[1]
        roles = [m["role"] for m in second["messages"]]
        self.assertEqual(roles.count("assistant"), 1)
        self.assertEqual(roles.count("tool"), 2)
        tool_msgs = [m for m in second["messages"] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["call_0", "call_1"])
        self.assertIn("营业收入", tool_msgs[0]["content"])
        self.assertIn("净利润", tool_msgs[1]["content"])
        # 单题运行统计（评测/可观测性）
        self.assertEqual(agent.last_run_stats["rounds"], 1)
        self.assertEqual(agent.last_run_stats["tool_calls"], 2)
        self.assertEqual(agent.last_run_stats["parallel_rounds"], 1)
        self.assertEqual(agent.last_run_stats["tools"], {"lookup_table": 2})

    def test_model_abstain_text_overrides_tool_value(self):
        # 模型查到营业收入后仍判断「海外收入未披露」→ 必须拒答，不能拿营业收入顶替
        def respond(body):
            if "tools" not in body:
                return _ok("")
            if _has_tool_result(body):
                return _ok("资料中未找到相关信息，无法回答该问题。\n\n（说明：年报中未披露海外收入数据，仅有营业收入总额 1,250,000,000 元。）")
            return _tool_call("lookup_table", {"metric": "营业收入", "period": "2025年"})

        agent = self._agent(respond)
        ans = agent.run("2025年公司海外收入占比是多少？")
        self.assertEqual(ans.mode, "abstain")
        self.assertTrue(ans.abstained)
        self.assertIsNone(ans.answer_value)

    def test_long_explanatory_abstain_without_tool_value(self):
        # 工具没查到确定值（lookup 未命中、只有检索片段）时，模型用 120 字以上的话解释「未单独披露」
        # 也应判为拒答（招商银行无研发费用科目，真实 DeepSeek 曾因超过 120 字上限被漏判）
        long_text = (
            "招商银行2025年年报摘要中未单独披露“研发费用”这一报表项目（银行报表格式中不含该科目），"
            "仅披露了信息科技投入129.01亿元（占本公司营业收入4.31%）及研发人员11,051人等科技投入相关信息，"
            "因此无法给出研发费用的具体金额，也无法与同业研发费用直接对比。"
        )
        self.assertGreater(len(long_text), 120)
        self.assertLessEqual(len(long_text), 300)

        def respond(body):
            if "tools" not in body:
                return _ok("")
            if _has_tool_result(body):
                return _ok(long_text)
            return _tool_calls([
                ("lookup_table", {"metric": "短期借款", "period": "2025年"}),
                ("search_documents", {"query": "短期借款 研发费用 披露"}),
            ])

        agent = self._agent(respond)
        ans = agent.run("2025年公司的短期借款是多少？")
        self.assertEqual(ans.mode, "abstain")
        self.assertTrue(ans.abstained)

    def test_long_answer_with_tool_value_not_treated_as_abstain(self):
        # 已有确定性数值结论时不启用 relaxed：长答案里顺带提到「未单独披露」不能被误判为拒答
        long_text = (
            "2025年公司营业收入为1,250,000,000元，该数据来自年报摘要合并利润表。"
            "需要说明的是，年报摘要未单独披露海外收入与分季度明细数据，"
            "但营业收入总额等主要指标均已完整披露，可据此分析公司整体经营与收入规模情况，"
            "相关数据均可在年报摘要的合并利润表中核对，便于投资者判断经营趋势与盈利能力变化。"
        )
        self.assertGreater(len(long_text), 120)

        def respond(body):
            if "tools" not in body:
                return _ok("")
            if _has_tool_result(body):
                return _ok(long_text)
            return _tool_call("lookup_table", {"metric": "营业收入", "period": "2025年"})

        agent = self._agent(respond)
        ans = agent.run("2025年营业收入是多少？")
        self.assertNotEqual(ans.mode, "abstain")
        self.assertIn("1,250,000,000", ans.text)

    def test_explicit_abstain_phrase_with_explanation_overrides_values(self):
        # 模型查到总资产后仍明确拒答（固定话术 + 120 字以上解释）→ 必须拒答，不能把总资产当答案
        explicit = (
            "资料中未找到相关信息，无法回答该问题。\n\n"
            "（说明：年报摘要披露了 2025 年末总资产 2,000,000,000 元，但未披露负债合计或资产负债率，"
            "仅凭总资产无法推算该指标；摘要中亦未单独列示负债总额与资产负债率数据，因此无法给出该指标的数值，"
            "建议查阅完整年度报告中的合并资产负债表与相关附注。）"
        )
        self.assertGreater(len(explicit), 120)
        self.assertLessEqual(len(explicit), 500)

        def respond(body):
            if "tools" not in body:
                return _ok("")
            if _has_tool_result(body):
                return _ok(explicit)
            return _tool_call("lookup_table", {"metric": "总资产", "period": "2025年"})

        agent = self._agent(respond)
        ans = agent.run("2025年的资产负债率是多少？")
        self.assertEqual(ans.mode, "abstain")
        self.assertTrue(ans.abstained)
        self.assertIsNone(ans.answer_value)

    def test_guarded_metric_not_substituted_by_other_tool_values(self):
        # 问「毛利率」但工具只查到营业收入/营业成本（毛利率未披露）→ 不能拿营业收入顶替作答，直接拒答
        def respond(body):
            if "tools" not in body:
                return _ok("")
            if _has_tool_result(body):
                return _ok("")
            return _tool_calls([
                ("lookup_table", {"metric": "营业收入", "period": "2025年"}),
                ("lookup_table", {"metric": "营业成本", "period": "2025年"}),
            ])

        agent = self._agent(respond)
        ans = agent.run("2025年毛利率是多少？")
        self.assertEqual(ans.mode, "abstain")
        self.assertTrue(ans.abstained)
        self.assertIsNone(ans.answer_value)

    def test_guarded_metric_answer_kept_when_value_matches(self):
        # 工具结果本身就是问的指标（销售费用）时正常作答，不被守卫误拦
        def respond(body):
            if "tools" not in body:
                return _ok("")
            if _has_tool_result(body):
                return _ok("")
            return _tool_call("lookup_table", {"metric": "销售费用", "period": "2025年"})

        agent = self._agent(respond)
        ans = agent.run("2025年销售费用是多少？")
        self.assertNotEqual(ans.mode, "abstain")
        self.assertAlmostEqual(ans.answer_value, 100_000_000.0)
        self.assertIn("销售费用", ans.text)

    def test_looks_like_abstain_relaxed_boundaries(self):
        short = "资料中未找到相关信息，无法回答该问题。"
        long_plain = "公司2025年营业收入为1,250,000,000元，" + "经营情况整体保持稳定，" * 10
        long_explain = "年报中未单独披露研发费用科目，" + "银行报表格式与一般工商企业不同，" * 10
        self.assertTrue(FinSageEngine._looks_like_abstain(short))
        self.assertFalse(FinSageEngine._looks_like_abstain(long_plain, relaxed=True))
        self.assertTrue(FinSageEngine._looks_like_abstain(long_explain, relaxed=True))
        self.assertFalse(FinSageEngine._looks_like_abstain(long_explain, relaxed=False))
        # 超过 300 字的超长解释不再按拒答处理（避免误伤长答案）
        self.assertFalse(FinSageEngine._looks_like_abstain(long_explain * 3, relaxed=True))

    def test_parallel_disabled_keeps_same_answer(self):
        calls = [
            ("lookup_table", {"metric": "营业收入", "period": "2025年"}),
            ("compute_metric", {"op": "yoy", "metric": "营业收入", "period": "2025年"}),
        ]

        def respond(body):
            if "tools" not in body or _has_tool_result(body):
                return _ok("")
            return _tool_calls(calls)

        p = self._agent(respond, parallel=True).run("2025年营业收入同比增长率是多少？")
        self.server.requests.clear()
        s = self._agent(respond, parallel=False).run("2025年营业收入同比增长率是多少？")
        self.assertEqual(p.mode, s.mode)
        self.assertAlmostEqual(p.answer_value, s.answer_value)
        self.assertAlmostEqual(p.answer_value, 0.25, places=4)  # 多结果时按问题意图选 yoy 作为主答案

    # ---------- 多轮规划 ----------
    def test_multi_round_tools(self):
        def respond(body):
            if "tools" not in body:
                return _ok("")
            n_tool = sum(1 for m in body.get("messages", []) if m.get("role") == "tool")
            if n_tool == 0:
                return _tool_call("lookup_table", {"metric": "营业收入", "period": "2025年"})
            if n_tool == 1:
                return _tool_call("compute_metric", {"op": "yoy", "metric": "营业收入", "period": "2025年"})
            return _ok("2025年营业收入为 1,250,000,000 元，同比增长率为 25.00% [来源1]。")

        agent = self._agent(respond)
        ans = agent.run("2025年营业收入是多少，同比增长率是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 0.25, places=4)  # 主答案按计算意图取 yoy
        self.assertIn("25.00%", ans.text)
        self.assertEqual(agent.llm.usage["calls"], 3)  # 第 1 轮规划 + 第 2 轮规划 + 总结
        # 第 2 次请求应带上第 1 轮的工具结果，且 assistant(tool_calls) 在 tool 消息之前
        second = self.server.requests[1]
        roles = [m["role"] for m in second["messages"]]
        self.assertIn("assistant", roles)
        self.assertEqual(second["messages"][-1]["role"], "tool")
        self.assertEqual(second["messages"][-1]["tool_call_id"], "call_0")
        self.assertEqual(agent.last_run_stats["rounds"], 2)
        self.assertEqual(agent.last_run_stats["tools"], {"lookup_table": 1, "compute_metric": 1})

    def test_max_rounds_caps_tool_loop(self):
        def respond(body):
            if "tools" not in body or body.get("tool_choice") == "none":
                return _ok("")
            return _tool_call("lookup_table", {"metric": "营业收入", "period": "2025年"})

        agent = self._agent(respond, max_rounds=2)
        ans = agent.run("2025年营业收入是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 1_250_000_000.0)
        self.assertEqual(agent.llm.usage["calls"], 3)  # 2 轮工具 + 1 次总结
        self.assertEqual(self.server.requests[-1].get("tool_choice"), "none")  # 总结轮显式禁用工具

    def test_dsml_tool_markup_not_leaked(self):
        # 模型把工具调用标记当正文输出（DeepSeek DSML 泄漏）时丢弃，回退引擎管线
        markup = '<｜｜DSML｜｜ calls><｜｜DSML｜｜ invoke name="search_documents"><｜｜DSML｜｜ parameter name="query">员工总数'

        def respond(body):
            if body.get("tool_choice") == "none" or _has_tool_result(body):
                return _ok(markup)
            return _tool_call("search_documents", {"query": "员工总数"})

        agent = self._agent(respond)
        ans = agent.run("公司2025年的员工总数是多少人？")
        self.assertNotIn("DSML", ans.text)
        self.assertEqual(ans.mode, "abstain")

    # ---------- 工具结果缓存与上下文压缩 ----------
    def test_repeat_tool_call_uses_cache_and_short_circuits(self):
        def respond(body):
            if "tools" not in body:
                return _ok("")
            n_tool = sum(1 for m in body.get("messages", []) if m.get("role") == "tool")
            if n_tool == 0:
                return _tool_call("lookup_table", {"metric": "营业收入", "period": "2025年"})
            if n_tool == 1:
                return _tool_call("lookup_table", {"metric": "营业收入", "period": "2025年"})  # 完全重复
            return _ok("2025年营业收入为 1,250,000,000 元 [来源1]。")

        agent = self._agent(respond)
        ans = agent.run("2025年营业收入是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 1_250_000_000.0)
        third = self.server.requests[2]
        tool_msgs = [m for m in third["messages"] if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertIn("完全相同", tool_msgs[1]["content"])
        self.assertNotIn("1,250,000,000", tool_msgs[1]["content"])  # 重复调用不再塞入完整结果
        self.assertEqual(agent.last_run_stats["cache_hits"], 1)
        self.assertEqual(agent.last_run_stats["repeat_calls"], 1)
        self.assertEqual(agent.last_run_stats["tool_calls"], 2)

    def test_tool_cache_reused_across_questions(self):
        agent = self._agent(_responder("lookup_table", {"metric": "营业收入", "period": "2025年"}))
        a1 = agent.run("2025年营业收入是多少？")
        a2 = agent.run("公司2025年营业收入是多少？")
        self.assertAlmostEqual(a1.answer_value, 1_250_000_000.0)
        self.assertAlmostEqual(a2.answer_value, 1_250_000_000.0)
        self.assertEqual(agent.last_run_stats["cache_hits"], 1)   # 第 2 题命中缓存
        self.assertEqual(agent.last_run_stats["repeat_calls"], 0)  # 跨题命中不算本次重复

    def test_cache_can_be_disabled(self):
        agent = self._agent(_responder("lookup_table", {"metric": "营业收入", "period": "2025年"}), cache_size=0)
        agent.run("2025年营业收入是多少？")
        agent.run("2025年营业收入是多少？")
        self.assertEqual(agent.last_run_stats["cache_hits"], 0)

    def test_history_compression_shrinks_old_tool_results(self):
        def respond(body):
            if "tools" not in body:
                return _ok("")
            n_tool = sum(1 for m in body.get("messages", []) if m.get("role") == "tool")
            if n_tool == 0:
                return _tool_call("search_documents", {"query": "实际控制人"})
            if n_tool == 1:
                return _tool_call("lookup_table", {"metric": "营业收入", "period": "2025年"})
            return _ok("")

        agent = self._agent(respond, history_budget=200)
        ans = agent.run("公司的实际控制人是谁？2025年营业收入是多少？")
        self.assertEqual(ans.mode, "agent")
        second_tool = [m for m in self.server.requests[1]["messages"] if m["role"] == "tool"][0]
        third_tools = [m for m in self.server.requests[2]["messages"] if m["role"] == "tool"]
        self.assertEqual(len(third_tools), 2)
        # 更早一轮的检索结果被压成一行摘要；最近一轮的查表结果保持完整
        self.assertLess(len(third_tools[0]["content"]), len(second_tool["content"]))
        self.assertIn("已压缩", third_tools[0]["content"])
        self.assertIn("1,250,000,000", third_tools[1]["content"])
        self.assertGreater(agent.last_run_stats["compressed_chars"], 0)
        self.assertEqual(agent.last_run_stats["rounds"], 2)

    # ---------- 图 / 顺序一致性 ----------
    def test_graph_and_sequential_paths_agree(self):
        responder = _responder("lookup_table", {"metric": "营业收入", "period": "2025年"})
        g = self._agent(responder, use_graph=True).run("2025年营业收入是多少？")
        self.server.requests.clear()
        s = self._agent(responder, use_graph=False).run("2025年营业收入是多少？")
        self.assertEqual(g.mode, s.mode)
        self.assertAlmostEqual(g.answer_value, s.answer_value)

    def test_multi_round_graph_and_sequential_agree(self):
        def respond(body):
            if "tools" not in body:
                return _ok("")
            n_tool = sum(1 for m in body.get("messages", []) if m.get("role") == "tool")
            if n_tool == 0:
                return _tool_call("lookup_table", {"metric": "营业收入", "period": "2025年"})
            return _tool_call("compute_metric", {"op": "yoy", "metric": "营业收入", "period": "2025年"})

        g = self._agent(respond, use_graph=True).run("2025年营业收入同比增长率是多少？")
        self.server.requests.clear()
        s = self._agent(respond, use_graph=False).run("2025年营业收入同比增长率是多少？")
        self.assertEqual(g.mode, s.mode)
        self.assertAlmostEqual(g.answer_value, s.answer_value)
        self.assertAlmostEqual(g.answer_value, 0.25, places=4)

    def test_requires_llm(self):
        engine = FinSageEngine(llm=LLMConfig(api_key="", base_url=self.base_url, model="mock"), use_llm=False)
        with self.assertRaises(ValueError):
            FinSageAgent(engine)

    # ---------- 多文档：company 过滤与 compare_metric ----------
    def test_company_scoped_lookup(self):
        agent = self._multi_agent(_responder("lookup_table", {
            "metric": "营业收入", "period": "2025年", "company": "美的集团",
        }))
        ans = agent.run("美的集团2025年营业收入是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 2_000_000.0)  # 千元，不是茅台的 10 亿元
        self.assertEqual(ans.answer_unit, "千元")
        self.assertIn("美的集团", ans.citations[0].source)

    def test_company_scoped_search(self):
        agent = self._multi_agent(_responder(
            "search_documents", {"query": "董事会秘书", "company": "美的集团"},
            content="公司董事会秘书为李四 [来源1]。",
        ))
        ans = agent.run("美的集团的董事会秘书是谁？")
        self.assertEqual(ans.mode, "agent")
        self.assertIn("李四", ans.text)
        self.assertEqual(ans.citations[0].source, "美的集团2025年年度报告摘要.md")

    def test_compare_metric_tool(self):
        agent = self._multi_agent(_responder("compare_metric", {
            "metric": "营业收入", "period": "2025年", "op": "value",
            "companies": ["贵州茅台", "美的集团"],
        }))
        ans = agent.run("贵州茅台和美的集团2025年营业收入哪家更高？")
        self.assertEqual(ans.mode, "agent")
        self.assertIn("美的集团更高", ans.text)  # 20 亿元 > 10 亿元（千元/元 统一口径）
        self.assertIsNone(ans.answer_value)      # 对比题没有单一数值答案
        self.assertEqual({c.source for c in ans.citations}, {"贵州茅台2025年年度报告摘要.md", "美的集团2025年年度报告摘要.md"})

    def test_compare_metric_infers_companies_from_question(self):
        # 模型漏传 companies 时只对比问题里提到的公司（不能把索引里其他公司也算进来）
        self.server.responder = _responder("compare_metric", {"metric": "营业收入", "period": "2025年", "op": "value"})
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        for name, rev in (("贵州茅台", "1,000,000,000"), ("美的集团", "2,000,000"), ("五粮液", "3,000,000,000")):
            unit = "千元" if name == "美的集团" else "元"
            (d / f"{name}2025年年度报告摘要.md").write_text(
                f"# {name} 2025 年年度报告摘要\n\n| 项目 | 2025年 | 单位 |\n| --- | --- | --- |\n"
                f"| 营业收入 | {rev} | {unit} |\n",
                encoding="utf-8",
            )
        engine = FinSageEngine(llm=LLMConfig(api_key="test-key", base_url=self.base_url, model="mock-model"))
        for f in sorted(d.glob("*.md")):
            engine.ingest_file(str(f))
        agent = FinSageAgent(engine)
        ans = agent.run("贵州茅台和美的集团2025年营业收入哪家更高？")
        self.assertIn("美的集团更高", ans.text)
        self.assertNotIn("五粮液", ans.text)
        self.assertEqual(
            {c.source for c in ans.citations},
            {"贵州茅台2025年年度报告摘要.md", "美的集团2025年年度报告摘要.md"},
        )

    def test_compare_metric_ignores_llm_rewrite(self):
        # 对比题：即使模型在总结里改了结论，也以确定性对比结果为准
        def respond(body):
            if "tools" not in body:
                return _ok("")
            if _has_tool_result(body):
                return _ok("贵州茅台更高。")
            return _tool_call("compare_metric", {"metric": "营业收入", "period": "2025年"})

        agent = self._multi_agent(respond)
        ans = agent.run("贵州茅台和美的集团2025年营业收入哪家更高？")
        self.assertEqual(ans.mode, "agent")
        self.assertIn("美的集团更高", ans.text)
        self.assertNotIn("贵州茅台更高", ans.text)

    def test_planner_request_carries_tool_schemas(self):
        agent = self._agent(_responder("lookup_table", {"metric": "营业收入", "period": "2025年"}))
        agent.run("2025年营业收入是多少？")
        body = self.server.requests[0]
        names = sorted(t["function"]["name"] for t in body["tools"])
        self.assertEqual(names, ["abstain", "compare_metric", "compute_metric", "lookup_table", "search_documents"])
        self.assertEqual(body["tool_choice"], "auto")

    # ---------- 失败模式回归 ----------
    def test_search_coverage_uses_planner_query(self):
        # 原问题措辞（审计机构）在语料里没有，但规划器改写后的检索词命中 → 不应误拒答
        agent = self._agent(_responder(
            "search_documents", {"query": "主营业务 智能终端设备"},
            content="公司主营业务为智能终端设备的研发、生产与销售 [来源1]。",
        ))
        ans = agent.run("公司聘请的审计机构是哪家？")
        self.assertEqual(ans.mode, "agent")
        self.assertIn("智能终端设备", ans.text)
        self.assertTrue(ans.citations)

    def test_ratio_same_row_rejected(self):
        engine = FinSageEngine(llm=LLMConfig(api_key="", base_url=self.base_url, model="mock"), use_llm=False)
        engine.ingest_file("sample_data/demo_report.md")
        self.assertIsNone(engine.compute_metric("ratio", "营业收入", "2025年", "营业收入"))
        self.assertIsNone(engine.compute_metric("ratio", "营收", "2025年", "营业收入"))  # 同义词归一到同一行
        # 规划器把「海外营业收入占比」退化成 营业收入/营业收入 → 工具未命中 → 回退引擎 → 覆盖率不足拒答
        agent = self._agent(_responder("compute_metric", {
            "op": "ratio", "metric": "营业收入", "period": "2025年", "denominator": "营业收入",
        }))
        ans = agent.run("2025年公司海外市场的营业收入占比是多少？")
        self.assertEqual(ans.mode, "abstain")
        self.assertNotIn("100.00%", ans.text)

    def test_exact_label_preferred_over_lcs_across_tables(self):
        # 两张表分别列「…净资产」「…净利润」：模糊匹配不能让同前缀的净资产抢走净利润
        import tempfile
        md = (
            "# 测试公司 2025 年年度报告摘要\n\n"
            "## 一、资产负债情况\n\n"
            "| 项目 | 2025年末 | 2024年末 |\n| --- | --- | --- |\n"
            "| 归属于上市公司股东的净资产 | 200 | 160 |\n\n"
            "## 二、主要财务数据\n\n"
            "| 项目 | 2025年 | 2024年 |\n| --- | --- | --- |\n"
            "| 归属于上市公司股东的净利润 | 40 | 30 |\n"
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "report.md"
            p.write_text(md, encoding="utf-8")
            engine = FinSageEngine(use_llm=False)
            engine.ingest_file(str(p))
        hit = engine.lookup_metric("归属于上市公司股东的净利润", "2025年")
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit["value"], 40.0)
        yoy = engine.compute_metric("yoy", "归属于上市公司股东的净利润", "2025年")
        self.assertIsNotNone(yoy)
        self.assertAlmostEqual(yoy["value"], 0.3333, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)

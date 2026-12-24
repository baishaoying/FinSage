"""运维能力测试：JSON 日志、请求 ID、指标、鉴权、SQLite 会话持久化、前端页面与评测看板接口。"""
from __future__ import annotations

import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finsage.config import settings  # noqa: E402
from finsage.graph import FinSageEngine  # noqa: E402
from finsage.observability import JsonFormatter, Metrics, request_id_var  # noqa: E402
from finsage.session import Conversation  # noqa: E402
from finsage.session_store import SqliteSessionStore  # noqa: E402


class TestObservability(unittest.TestCase):
    def test_json_formatter_fields(self):
        fmt = JsonFormatter()
        rec = logging.LogRecord("finsage.test", logging.INFO, __file__, 1, "hello %s", ("world",), None)
        rec.fields = {"k": 1}
        token = request_id_var.set("req-abc")
        try:
            payload = json.loads(fmt.format(rec))
        finally:
            request_id_var.reset(token)
        self.assertEqual(payload["msg"], "hello world")
        self.assertEqual(payload["request_id"], "req-abc")
        self.assertEqual(payload["k"], 1)
        self.assertIn("ts", payload)

    def test_metrics_snapshot(self):
        m = Metrics()
        m.inc("a_total")
        m.inc("a_total", 2)
        for v in (10, 20, 30, 40, 50):
            m.observe("lat", v)
        snap = m.snapshot()
        self.assertEqual(snap["counters"]["a_total"], 3)
        h = snap["histograms"]["lat"]
        self.assertEqual(h["count"], 5)
        self.assertEqual(h["mean"], 30.0)
        self.assertEqual(h["p50"], 30.0)
        self.assertEqual(h["max"], 50.0)


class TestSessionStore(unittest.TestCase):
    def test_sqlite_roundtrip(self):
        from finsage.models import Answer

        with tempfile.TemporaryDirectory() as d:
            store = SqliteSessionStore(Path(d) / "s.db")
            engine = FinSageEngine(use_llm=False)
            engine.ingest_file("sample_data/demo_report.md")
            conv = Conversation()
            conv.ask(engine, "2025年营业收入是多少？")
            conv.ask(engine, "那2024年呢？")
            store.save("s1", conv)
            self.assertEqual(store.count(), 1)
            loaded = store.load("s1")
            self.assertIsNotNone(loaded)
            self.assertEqual(len(loaded.turns), 2)
            self.assertEqual(loaded.turns[-1].resolved, "2024年营业收入是多少？")
            self.assertEqual(loaded.last_resolved, "2024年营业收入是多少？")
            self.assertTrue(store.delete("s1"))
            self.assertIsNone(store.load("s1"))
            store.close()


class TestApiOps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from fastapi.testclient import TestClient  # noqa: F401
        except Exception:  # pragma: no cover
            raise unittest.SkipTest("fastapi/httpx 未安装")
        import finsage.api as api

        cls.api = api
        cls.engine = FinSageEngine(use_llm=False)
        cls.engine.ingest_file("sample_data/demo_report.md")
        api._engine = cls.engine
        api._sessions.clear()
        cls._saved_key = settings.api_key
        cls._saved_db = settings.session_db
        settings.api_key = ""
        settings.session_db = ""
        api._session_store = None
        from fastapi.testclient import TestClient

        cls.client = TestClient(api.create_app())

    @classmethod
    def tearDownClass(cls):
        settings.api_key = cls._saved_key
        settings.session_db = cls._saved_db
        cls.api._session_store = None
        cls.api._sessions.clear()

    def setUp(self):
        settings.api_key = ""
        self.client.headers.pop("X-API-Key", None)

    def test_index_page_served(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("FinSage", r.text)
        self.assertIn("/static/app.js", r.text)
        r2 = self.client.get("/static/app.js")
        self.assertEqual(r2.status_code, 200)
        self.assertIn("sendQuestion", r2.text)

    def test_health_details(self):
        body = self.client.get("/health").json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["status"], "ok")
        for k in ("version", "chunks", "documents", "companies", "llm_enabled", "auth_required", "session_store", "uptime_s"):
            self.assertIn(k, body)
        self.assertEqual(body["documents"], 1)
        self.assertEqual(body["session_store"], "memory")
        self.assertFalse(body["auth_required"])

    def test_metrics_and_request_id(self):
        self.client.post("/query", json={"question": "2025年营业收入是多少？"})
        r = self.client.get("/metrics")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("http_requests_total", body["counters"])
        self.assertGreaterEqual(body["counters"]["queries_total"], 1)
        self.assertIn("answers_mode_extractive_total", body["counters"])
        self.assertIn("query_latency_ms", body["histograms"])
        self.assertIn("retrieve_latency_ms", body["histograms"])
        self.assertIn("top_score", body["histograms"])
        self.assertIn("X-Request-ID", r.headers)
        r2 = self.client.get("/health", headers={"X-Request-ID": "my-req-1"})
        self.assertEqual(r2.headers["X-Request-ID"], "my-req-1")

    def test_query_trace_included(self):
        body = self.client.post("/query", json={"question": "2025年营业收入是多少？"}).json()
        self.assertIn("trace", body)
        self.assertIn("retrieve_ms", body["trace"])
        self.assertIn("latency_ms", body)

    def test_api_key_auth(self):
        settings.api_key = "secret-key"
        self.assertEqual(self.client.post("/query", json={"question": "2025年营业收入是多少？"}).status_code, 401)
        r = self.client.post("/query", json={"question": "2025年营业收入是多少？"}, headers={"X-API-Key": "secret-key"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.client.get("/metrics").status_code, 401)
        self.assertEqual(self.client.get("/metrics", headers={"Authorization": "Bearer secret-key"}).status_code, 200)
        self.assertEqual(self.client.get("/health").status_code, 200)  # 健康检查不鉴权
        settings.api_key = ""

    def test_evals_dashboard(self):
        r = self.client.get("/api/evals")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("reports", body)
        self.assertIn("datasets", body)
        self.assertIn("verification", body)
        names = [d["file"] for d in body["datasets"]]
        self.assertIn("dataset_multiyear.json", names)
        for d in body["datasets"]:
            self.assertEqual(sum(d["by_category"].values()), d["total"])

    def test_agent_mode_requires_llm(self):
        r = self.client.post("/query", json={"question": "2025年营业收入是多少？", "agent": True})
        self.assertEqual(r.status_code, 400)
        self.assertIn("LLM", r.json()["detail"])

    def test_sqlite_session_persistence_across_restart(self):
        api = self.api
        with tempfile.TemporaryDirectory() as d:
            settings.session_db = str(Path(d) / "sessions.db")
            api._session_store = None
            api._sessions.clear()
            r1 = self.client.post("/query", json={"question": "2025年营业收入是多少？", "session_id": "persist-1"})
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(self.client.get("/health").json()["session_store"], "sqlite")
            # 模拟服务重启：清空内存会话与存储单例
            api._sessions.clear()
            if api._session_store is not None:
                api._session_store.close()
            api._session_store = None
            r2 = self.client.post("/query", json={"question": "那2024年呢？", "session_id": "persist-1"})
            self.assertEqual(r2.json()["resolved_question"], "2024年营业收入是多少？")
            self.assertAlmostEqual(r2.json()["answer_value"], 1_000_000_000.0)
            hist = self.client.get("/sessions/persist-1").json()
            self.assertEqual(len(hist["turns"]), 2)
            if api._session_store is not None:
                api._session_store.close()
            settings.session_db = ""
            api._session_store = None
            api._sessions.clear()

    def test_session_store_failure_falls_back_to_memory(self):
        # 会话库不可用（如把目录当文件路径 / 磁盘只读）时降级为内存会话，服务不 500
        api = self.api
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "not_a_db"
            bad.mkdir()
            settings.session_db = str(bad)
            api._session_store = None
            api._session_store_failed = False
            api._sessions.clear()
            try:
                r = self.client.get("/health")
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["session_store"], "memory")
                r2 = self.client.post("/query", json={"question": "2025年营业收入是多少？", "session_id": "fallback-1"})
                self.assertEqual(r2.status_code, 200)
                self.assertTrue(api._session_store_failed)
            finally:
                settings.session_db = ""
                api._session_store = None
                api._session_store_failed = False
                api._sessions.clear()


class TestAgentTrace(unittest.TestCase):
    def test_trace_records_tool_calls(self):
        from finsage.agent import FinSageAgent

        class _StubLLM:
            enabled = True
            usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "failures": 0}

            def __init__(self):
                self.calls = 0

            def chat_message(self, messages, tools=None, tool_choice="auto"):
                self.calls += 1
                if self.calls == 1:
                    return {"content": "", "tool_calls": [{
                        "id": "c1", "name": "lookup_table",
                        "arguments": {"company": "示例", "metric": "营业收入", "period": "2025年"},
                    }]}
                return {"content": "", "tool_calls": []}

        engine = FinSageEngine(use_llm=False)
        engine.ingest_file("sample_data/demo_report.md")
        agent = FinSageAgent(engine, llm=_StubLLM(), use_graph=False, max_rounds=2)
        ans = agent.run("2025年营业收入是多少？")
        self.assertNotEqual(ans.mode, "abstain")
        trace = agent.last_run_stats.get("trace") or []
        self.assertEqual(len(trace), 1)
        self.assertEqual(trace[0]["tool"], "lookup_table")
        self.assertEqual(trace[0]["round"], 1)
        self.assertIn("arguments", trace[0])
        self.assertIn("summary", trace[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)

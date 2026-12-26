"""稳定性 / 故障注入测试：上传限制与原子索引、索引损坏兜底、请求边界与并发、SSE 心跳与断开、
LLM 重试/熔断/流式中断、会话并发与 SQLite 参数、异常信息不泄露、Agent 线程隔离与缓存 TTL。
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import sys
import tempfile
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finsage.config import LLMConfig, settings  # noqa: E402
from finsage.graph import FinSageEngine  # noqa: E402
from finsage.llm import LLMClient, LLMStreamInterrupted  # noqa: E402
from finsage.observability import JsonFormatter, log_event, metrics  # noqa: E402
from finsage.session import Conversation  # noqa: E402
from finsage.session_store import SqliteSessionStore  # noqa: E402

DEMO = ROOT / "sample_data" / "demo_report.md"


def _client(api, **kwargs):
    from fastapi.testclient import TestClient

    return TestClient(api.create_app(), **kwargs)


class _ApiBase(unittest.TestCase):
    """每个测试类独立的临时索引/语料目录与引擎，避免互相污染。"""

    @classmethod
    def setUpClass(cls):
        try:
            from fastapi.testclient import TestClient  # noqa: F401
        except Exception:  # pragma: no cover
            raise unittest.SkipTest("fastapi/httpx 未安装")
        import finsage.api as api

        cls.api = api
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.saved = {
            "index_path": settings.index_path,
            "corpus_dir": settings.corpus_dir,
            "api_key": settings.api_key,
            "session_db": settings.session_db,
        }
        settings.api_key = ""
        settings.session_db = ""
        settings.index_path = cls.dir / "index.json"
        settings.corpus_dir = cls.dir / "corpus"
        cls.engine = FinSageEngine(use_llm=False)
        cls.engine.ingest_file(DEMO)
        cls.engine.save_index(settings.index_path)
        api.reset_engine_state()
        api._engine = cls.engine
        api._sessions.clear()
        api._session_locks.clear()
        api._query_sem = None
        api._query_sem_size = 0
        cls.client = _client(api, raise_server_exceptions=False)

    @classmethod
    def tearDownClass(cls):
        api = cls.api
        for k, v in cls.saved.items():
            setattr(settings, k, v)
        api.reset_engine_state()
        api._sessions.clear()
        api._session_locks.clear()
        api._query_sem = None
        api._query_sem_size = 0
        cls.tmp.cleanup()

    def tearDown(self):
        # 还原每个用例可能改动的配置项
        settings.query_max_chars = 2000
        settings.query_max_concurrency = 8
        settings.query_timeout_s = 30.0
        settings.slow_query_ms = 2000.0
        settings.sse_heartbeat_s = 15.0
        settings.ingest_max_bytes = 50 * 1024 * 1024
        settings.llm_max_retries = 2
        settings.llm_retry_backoff = 0.5
        settings.llm_circuit_threshold = 5
        settings.llm_circuit_cooldown = 30.0
        settings.llm_stream_first_token_timeout = 30.0
        settings.llm_stream_total_timeout = 120.0
        self.api._query_sem = None
        self.api._query_sem_size = 0


# ---------- 原子写索引 / 加载校验 ----------

class TestIndexIO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.engine = FinSageEngine(use_llm=False)
        self.engine.ingest_file(DEMO)

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_index_atomic_no_tmp_left(self):
        p = self.dir / "store.json"
        self.engine.save_index(p)
        self.assertTrue(p.exists())
        self.assertEqual(list(self.dir.glob("*.tmp")), [])
        loaded = FinSageEngine.load_index(p)
        self.assertEqual(len(loaded.chunks), len(self.engine.chunks))

    def test_save_index_failure_keeps_old_file(self):
        p = self.dir / "store.json"
        self.engine.save_index(p)
        old = p.read_text(encoding="utf-8")
        with mock.patch("finsage.graph.engine.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.engine.save_index(p)
        self.assertEqual(p.read_text(encoding="utf-8"), old)
        self.assertEqual(list(self.dir.glob("*.tmp")), [])

    def test_load_index_rejects_bad_format(self):
        bad = self.dir / "bad.json"
        bad.write_text("[1, 2, 3]", encoding="utf-8")
        with self.assertRaises(ValueError):
            FinSageEngine.load_index(bad)
        corrupt = self.dir / "corrupt.json"
        corrupt.write_text("{not json", encoding="utf-8")
        with self.assertRaises(ValueError):
            FinSageEngine.load_index(corrupt)


# ---------- /ingest 上传加固 ----------

class TestIngestResilience(_ApiBase):
    def _files(self, name: str, data: bytes):
        return {"file": (name, data, "application/octet-stream")}

    def test_rejects_bad_extension(self):
        r = self.client.post("/ingest", files=self._files("evil.exe", b"x"))
        self.assertEqual(r.status_code, 400)
        self.assertIn("不支持的文件类型", r.json()["detail"])
        self.assertGreaterEqual(metrics.counter("ingest_rejected_total"), 1)

    def test_rejects_empty_and_oversize(self):
        r = self.client.post("/ingest", files=self._files("empty.md", b""))
        self.assertEqual(r.status_code, 400)
        self.assertIn("为空", r.json()["detail"])
        settings.ingest_max_bytes = 64
        r2 = self.client.post("/ingest", files=self._files("big.md", b"# t\n" + b"x" * 200))
        self.assertEqual(r2.status_code, 413)
        self.assertIn("过大", r2.json()["detail"])
        leftovers = [p.name for p in settings.corpus_dir.glob("*.uploading")] if settings.corpus_dir.exists() else []
        self.assertEqual(leftovers, [])

    def test_ingest_success_writes_corpus_and_index(self):
        data = DEMO.read_bytes()
        name = "韧性测试2025年年度报告摘要.md"
        r = self.client.post("/ingest", files=self._files(name, data))
        self.assertEqual(r.status_code, 200)
        self.assertGreater(r.json()["chunks"], 0)
        self.assertTrue((settings.corpus_dir / name).exists())
        self.assertIn(name, [s for s in self.engine.sources])
        idx = json.loads(settings.index_path.read_text(encoding="utf-8"))
        self.assertTrue(any(c.get("source") == name for c in idx["chunks"]))

    def test_ingest_parse_failure_restores_backup_and_old_index(self):
        name = "备份恢复测试2025年年度报告摘要.md"
        good = DEMO.read_bytes()
        r = self.client.post("/ingest", files=self._files(name, good))
        self.assertEqual(r.status_code, 200)
        old_index = settings.index_path.read_text(encoding="utf-8")
        with mock.patch.object(self.engine, "ingest_file", side_effect=RuntimeError("secret-parse-error")):
            r2 = self.client.post("/ingest", files=self._files(name, b"broken content"))
        self.assertEqual(r2.status_code, 400)
        self.assertNotIn("secret-parse-error", r2.text)
        self.assertIn("解析失败", r2.json()["detail"])
        self.assertEqual((settings.corpus_dir / name).read_bytes(), good)
        self.assertEqual(settings.index_path.read_text(encoding="utf-8"), old_index)
        self.assertEqual(list(settings.corpus_dir.glob("*.bak")), [])
        self.assertEqual(list(settings.corpus_dir.glob("*.uploading")), [])
        self.assertGreaterEqual(metrics.counter("ingest_failures_total"), 1)

    def test_concurrent_ingest_serialized(self):
        def upload(i: int) -> int:
            c = _client(self.api, raise_server_exceptions=False)
            name = f"并发导入{i}2025年年度报告摘要.md"
            return c.post("/ingest", files=self._files(name, DEMO.read_bytes())).status_code

        with ThreadPoolExecutor(max_workers=3) as ex:
            codes = list(ex.map(upload, range(3)))
        self.assertEqual(codes, [200, 200, 200])
        idx = json.loads(settings.index_path.read_text(encoding="utf-8"))
        sources = {c.get("source") for c in idx["chunks"]}
        for i in range(3):
            self.assertIn(f"并发导入{i}2025年年度报告摘要.md", sources)


# ---------- 索引损坏 / 空索引兜底 ----------

class TestIndexUnavailable(_ApiBase):
    def _use_corrupt_index(self):
        bad = self.dir / "corrupt_index.json"
        bad.write_text("{broken", encoding="utf-8")
        settings.index_path = bad
        self.api.reset_engine_state()

    def test_health_and_query_report_index_failure(self):
        self._use_corrupt_index()
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        body = h.json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["status"], "index_load_failed")
        self.assertTrue(body["error"])
        self.assertEqual(body["chunks"], 0)
        self.assertEqual(self.client.get("/health/live").status_code, 200)
        self.assertEqual(self.client.get("/health/ready").status_code, 503)
        self.assertEqual(self.client.post("/query", json={"question": "2025年营业收入是多少？"}).status_code, 503)
        self.assertEqual(self.client.post("/ingest", files={"file": ("a.md", b"# t", "text/markdown")}).status_code, 503)
        m = self.client.get("/metrics")
        self.assertEqual(m.status_code, 200)
        self.assertIn("error", m.json()["index"])

    def test_load_failure_is_cached(self):
        self._use_corrupt_index()
        with mock.patch.object(self.api.FinSageEngine, "load_index", side_effect=ValueError("bad index")) as m:
            for _ in range(2):
                with self.assertRaises(self.api.EngineUnavailable):
                    self.api.get_engine()
        self.assertEqual(m.call_count, 1)
        self.api.reset_engine_state()

    def test_recovery_after_index_fixed(self):
        self._use_corrupt_index()
        self.assertEqual(self.client.get("/health/ready").status_code, 503)
        self.engine.save_index(settings.index_path)
        self.api.reset_engine_state()
        r = self.client.get("/health/ready")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ok"])
        r2 = self.client.post("/query", json={"question": "2025年营业收入是多少？"})
        self.assertEqual(r2.status_code, 200)

    def test_empty_index_returns_503_but_allows_bootstrap(self):
        settings.index_path = self.dir / "missing_index.json"
        self.api.reset_engine_state()
        h = self.client.get("/health").json()
        self.assertFalse(h["ok"])
        self.assertEqual(h["status"], "empty_index")
        self.assertEqual(self.client.get("/health/ready").status_code, 503)
        r = self.client.post("/query", json={"question": "2025年营业收入是多少？"})
        self.assertEqual(r.status_code, 503)
        self.assertIn("索引为空", r.json()["detail"])
        r2 = self.client.post("/ingest", files={"file": ("初始化2025年年度报告摘要.md", DEMO.read_bytes(), "text/markdown")})
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(self.client.get("/health/ready").status_code, 200)


# ---------- 请求边界 / 并发 / 超时 / 异常信息 ----------

class TestRequestGuards(_ApiBase):
    def test_empty_and_too_long_question(self):
        self.assertEqual(self.client.post("/query", json={"question": "   "}).status_code, 400)
        settings.query_max_chars = 10
        r = self.client.post("/query", json={"question": "2025年营业收入是多少？" * 3})
        self.assertEqual(r.status_code, 400)
        self.assertIn("过长", r.json()["detail"])

    def test_concurrency_limit_returns_429(self):
        settings.query_max_concurrency = 1
        entered, release = threading.Event(), threading.Event()
        orig = self.engine.answer

        def slow(question, source=None):
            entered.set()
            release.wait(3.0)
            return orig(question, source=source)

        with mock.patch.object(self.engine, "answer", side_effect=slow):
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(
                    lambda: _client(self.api, raise_server_exceptions=False).post(
                        "/query", json={"question": "2025年营业收入是多少？"},
                    )
                )
                self.assertTrue(entered.wait(3.0))
                r2 = self.client.post("/query", json={"question": "2025年营业收入是多少？"})
                self.assertEqual(r2.status_code, 429)
                self.assertIn("Retry-After", r2.headers)
                release.set()
                self.assertEqual(fut.result(timeout=5).status_code, 200)
        self.assertGreaterEqual(metrics.counter("query_rejected_total"), 1)

    def test_timeout_returns_504(self):
        settings.query_timeout_s = 0.15
        orig = self.engine.answer

        def slow(question, source=None):
            time.sleep(0.6)
            return orig(question, source=source)

        with mock.patch.object(self.engine, "answer", side_effect=slow):
            r = self.client.post("/query", json={"question": "2025年营业收入是多少？"})
        self.assertEqual(r.status_code, 504)
        self.assertIn("超时", r.json()["detail"])
        self.assertGreaterEqual(metrics.counter("query_timeouts_total"), 1)
        time.sleep(0.7)  # 等后台线程自然结束，避免影响后续用例

    def test_unhandled_exception_hides_internal_detail(self):
        before = metrics.counter("unhandled_exceptions_total")
        with mock.patch.object(self.engine, "answer", side_effect=RuntimeError("secret-token-xyz")):
            r = self.client.post("/query", json={"question": "2025年营业收入是多少？"})
        self.assertEqual(r.status_code, 500)
        self.assertNotIn("secret-token-xyz", r.text)
        body = r.json()
        self.assertEqual(body["error"], "internal_error")
        self.assertTrue(body.get("request_id"))
        self.assertGreaterEqual(metrics.counter("unhandled_exceptions_total"), before + 1)

    def test_slow_query_and_llm_metrics(self):
        settings.slow_query_ms = 0.0001
        self.client.post("/query", json={"question": "2025年营业收入是多少？"})
        self.assertGreaterEqual(metrics.counter("slow_queries_total"), 1)
        self.engine.llm = types.SimpleNamespace(enabled=True, usage={"calls": 3, "failures": 1, "retries": 2})
        try:
            body = self.client.get("/metrics").json()
        finally:
            self.engine.llm = None
        self.assertEqual(body["llm"]["calls"], 3)
        self.assertEqual(body["llm"]["retries"], 2)


# ---------- SSE 心跳 / 错误 / 断开 ----------

class TestSseResilience(_ApiBase):
    def test_sse_headers_and_heartbeat(self):
        settings.sse_heartbeat_s = 0.05

        def slow_stream(question, source=None):
            time.sleep(0.25)
            yield {"type": "token", "text": "hello"}
            yield {"type": "citations", "citations": [], "calculations": []}
            yield {"type": "done", "text": "hello", "mode": "extractive", "answer_value": None,
                   "answer_unit": "", "citations": [], "calculations": []}

        with mock.patch.object(self.engine, "answer_stream", side_effect=slow_stream):
            r = self.client.post("/query", json={"question": "2025年营业收入是多少？", "stream": True})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers.get("cache-control"), "no-cache")
        self.assertEqual(r.headers.get("x-accel-buffering"), "no")
        self.assertIn(": ping", r.text)
        self.assertIn("data: [DONE]", r.text)
        self.assertIn('"type": "done"', r.text)

    def test_sse_error_event_is_generic_and_counted(self):
        before_err = metrics.counter("sse_errors_total")
        before_inc = metrics.counter("sse_incomplete_total")

        def boom(question, source=None):
            raise RuntimeError("secret-boom")
            yield  # pragma: no cover

        with mock.patch.object(self.engine, "answer_stream", side_effect=boom):
            r = self.client.post("/query", json={"question": "2025年营业收入是多少？", "stream": True})
        self.assertEqual(r.status_code, 200)
        self.assertIn('"type": "error"', r.text)
        self.assertNotIn("secret-boom", r.text)
        self.assertIn("data: [DONE]", r.text)
        self.assertGreaterEqual(metrics.counter("sse_errors_total"), before_err + 1)
        self.assertGreaterEqual(metrics.counter("sse_incomplete_total"), before_inc + 1)

    def test_sse_client_disconnect_counted(self):
        before = metrics.counter("sse_disconnects_total")

        def gen():
            yield "data: a\n\n"
            time.sleep(0.15)
            yield "data: b\n\n"

        async def run():
            it = self.api._sse_with_heartbeat(gen(), 0.05)
            first = await it.__anext__()
            await it.aclose()
            return first

        self.assertEqual(asyncio.run(run()), "data: a\n\n")
        self.assertGreaterEqual(metrics.counter("sse_disconnects_total"), before + 1)


# ---------- LLM 重试 / 熔断 / 流式中断 ----------

class _Msg:
    def __init__(self, content):
        self.content = content


class _Resp:
    def __init__(self, content):
        self.choices = [types.SimpleNamespace(message=_Msg(content))]
        self.usage = None


class _FakeOpenAI:
    """按 create(**kwargs) 调用的假客户端；fn 可抛异常、返回响应或流式迭代器。"""

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create),
        )

    def _create(self, **kwargs):
        self.calls += 1
        return self.fn(kwargs)


class _RateLimit(Exception):
    status_code = 429


class _AuthError(Exception):
    status_code = 401


def _chunk(text):
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content=text))], usage=None,
    )


class TestLLMResilience(unittest.TestCase):
    def setUp(self):
        settings.llm_max_retries = 2
        settings.llm_retry_backoff = 0.0
        settings.llm_circuit_threshold = 5
        settings.llm_circuit_cooldown = 0.2
        settings.llm_stream_first_token_timeout = 30.0
        settings.llm_stream_total_timeout = 120.0

    def tearDown(self):
        settings.llm_max_retries = 2
        settings.llm_retry_backoff = 0.5
        settings.llm_circuit_threshold = 5
        settings.llm_circuit_cooldown = 30.0
        settings.llm_stream_first_token_timeout = 30.0
        settings.llm_stream_total_timeout = 120.0

    def _client(self, fn) -> tuple[LLMClient, _FakeOpenAI]:
        fake = _FakeOpenAI(fn)
        client = LLMClient(LLMConfig(api_key="k", base_url="http://127.0.0.1:1/v1", model="m"))
        client._client = fake
        return client, fake

    def test_retryable_error_retries_then_succeeds(self):
        state = {"n": 0}

        def fn(kwargs):
            state["n"] += 1
            if state["n"] <= 2:
                raise _RateLimit("429")
            return _Resp("ok")

        client, fake = self._client(fn)
        msg = client.chat_message([{"role": "user", "content": "q"}])
        self.assertEqual(msg["content"], "ok")
        self.assertEqual(fake.calls, 3)
        self.assertEqual(client.usage["retries"], 2)
        self.assertEqual(client.usage["failures"], 0)
        self.assertEqual(client.usage["calls"], 1)

    def test_non_retryable_error_no_retry(self):
        client, fake = self._client(lambda kwargs: (_ for _ in ()).throw(_AuthError("401")))
        self.assertIsNone(client.chat_message([{"role": "user", "content": "q"}]))
        self.assertEqual(fake.calls, 1)
        self.assertEqual(client.usage["failures"], 1)
        self.assertEqual(client.usage["retries"], 0)

    def test_circuit_breaker_opens_and_half_opens(self):
        settings.llm_max_retries = 0
        settings.llm_circuit_threshold = 2
        settings.llm_circuit_cooldown = 0.15
        client, fake = self._client(lambda kwargs: (_ for _ in ()).throw(_RateLimit("429")))
        q = [{"role": "user", "content": "q"}]
        self.assertIsNone(client.chat_message(q))
        self.assertIsNone(client.chat_message(q))
        self.assertEqual(fake.calls, 2)
        self.assertIsNone(client.chat_message(q))  # 熔断短路：不再打上游
        self.assertEqual(fake.calls, 2)
        self.assertEqual(client.usage["circuit_short_circuits"], 1)
        time.sleep(0.2)  # 冷却结束：放行一次探活
        self.assertIsNone(client.chat_message(q))
        self.assertEqual(fake.calls, 3)

    def test_success_resets_failure_streak(self):
        settings.llm_max_retries = 0
        state = {"fail": True}

        def fn(kwargs):
            if state["fail"]:
                raise _RateLimit("429")
            return _Resp("ok")

        client, _fake = self._client(fn)
        q = [{"role": "user", "content": "q"}]
        self.assertIsNone(client.chat_message(q))
        self.assertEqual(client._consecutive_failures, 1)
        state["fail"] = False
        self.assertEqual(client.chat_message(q)["content"], "ok")
        self.assertEqual(client._consecutive_failures, 0)

    def test_stream_interrupted_raises(self):
        def fn(kwargs):
            def stream():
                yield _chunk("半截")
                raise ConnectionError("drop")
            return stream()

        client, _fake = self._client(fn)
        with self.assertRaises(LLMStreamInterrupted):
            list(client.chat_stream([{"role": "user", "content": "q"}]))
        self.assertEqual(client.usage["stream_interruptions"], 1)
        self.assertEqual(client.usage["failures"], 1)

    def test_stream_retries_before_first_token(self):
        state = {"n": 0}

        def fn(kwargs):
            state["n"] += 1
            if state["n"] == 1:
                raise _RateLimit("429")

            def stream():
                yield _chunk("hello")
            return stream()

        client, fake = self._client(fn)
        out = "".join(client.chat_stream([{"role": "user", "content": "q"}]))
        self.assertEqual(out, "hello")
        self.assertEqual(fake.calls, 2)
        self.assertEqual(client.usage["retries"], 1)

    def test_engine_discards_partial_stream_and_replaces_with_extractive(self):
        class _StubLLM:
            enabled = True
            usage = {"calls": 1, "failures": 1}

            def ask_stream(self, question, context, calc_text=""):
                yield "半截答案"
                raise LLMStreamInterrupted("drop")

        engine = FinSageEngine(use_llm=False)
        engine.ingest_file(DEMO)
        engine.llm = _StubLLM()
        events = list(engine.answer_stream("2025年营业收入是多少？"))
        replace = [e for e in events if e["type"] == "replace"]
        self.assertEqual(len(replace), 1)
        self.assertEqual(replace[0]["mode"], "extractive")
        done = events[-1]
        self.assertEqual(done["type"], "done")
        self.assertEqual(done["mode"], "extractive")
        self.assertIn("1,250,000,000", done["text"])
        self.assertNotIn("半截答案", done["text"])
        last_token = max(i for i, e in enumerate(events) if e["type"] == "token")
        self.assertLess(last_token, events.index(replace[0]))


# ---------- 会话并发 / SQLite 参数 ----------

class TestSessionResilience(_ApiBase):
    def test_sqlite_wal_busy_timeout_and_purge(self):
        db = self.dir / "resilience.db"
        store = SqliteSessionStore(db)
        try:
            mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
            self.assertEqual(str(mode).lower(), "wal")
            self.assertEqual(store._conn.execute("PRAGMA busy_timeout").fetchone()[0], 5000)
            conv = Conversation()
            conv.ask(self.engine, "2025年营业收入是多少？")
            store.save("old-1", conv)
            with store._lock:
                store._conn.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (time.time() - 86400 * 40, "old-1"))
                store._conn.commit()
            self.assertEqual(store.purge_older_than(86400 * 30), 1)
            self.assertEqual(store.count(), 0)
            self.assertEqual(store.purge_older_than(0), 0)
        finally:
            store.close()

    def test_concurrent_same_session_turns_not_lost(self):
        sid = "resilience-concurrent-session"

        def ask(i: int) -> int:
            c = _client(self.api, raise_server_exceptions=False)
            return c.post("/query", json={"question": "2025年营业收入是多少？", "session_id": sid}).status_code

        with ThreadPoolExecutor(max_workers=4) as ex:
            codes = list(ex.map(ask, range(4)))
        self.assertEqual(codes, [200, 200, 200, 200])
        hist = self.client.get(f"/sessions/{sid}").json()
        self.assertEqual(len(hist["turns"]), 4)

    def test_get_session_does_not_block_other_sessions_during_load(self):
        api = self.api
        started, release = threading.Event(), threading.Event()

        class _SlowStore:
            def load(self, sid):
                if sid == "slow-session":
                    started.set()
                    release.wait(2.0)
                return None

            def save(self, sid, conv):
                return None

            def delete(self, sid):
                return False

        with mock.patch.object(api, "_get_store", return_value=_SlowStore()):
            t = threading.Thread(target=lambda: api._get_session("slow-session"))
            t.start()
            self.assertTrue(started.wait(2.0))
            t0 = time.perf_counter()
            conv = api._get_session("fast-session")
            elapsed = time.perf_counter() - t0
            release.set()
            t.join(timeout=3.0)
        self.assertIsNotNone(conv)
        self.assertLess(elapsed, 0.5)

    def test_agent_thread_local_stats_and_cache_ttl(self):
        from finsage.agent import FinSageAgent

        class _StubLLM:
            enabled = True
            usage = {"calls": 0, "failures": 0}

            def chat_message(self, *args, **kwargs):
                return {"content": "ok", "tool_calls": []}

        engine = FinSageEngine(use_llm=False)
        engine.ingest_file(DEMO)
        agent = FinSageAgent(engine, llm=_StubLLM(), use_graph=False, max_rounds=1)
        main_stats = agent.last_run_stats
        self.assertEqual(main_stats["rounds"], 0)

        def worker():
            agent.last_run_stats["rounds"] = 99
            agent.last_run_stats["tools"]["lookup_table"] = 7

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=3.0)
        self.assertEqual(agent.last_run_stats["rounds"], 0)
        self.assertEqual(agent.last_run_stats["tools"], {})

        agent.cache_ttl = 0.05
        agent._cache_put("k1", {"kind": "value", "text": "v"})
        self.assertIsNotNone(agent._cache_get("k1"))
        time.sleep(0.1)
        self.assertIsNone(agent._cache_get("k1"))


# ---------- 日志堆栈 ----------

class TestLogExcInfo(unittest.TestCase):
    def test_log_event_exc_info_writes_traceback(self):
        logger = logging.getLogger("finsage.test.exc")
        logger.setLevel(logging.ERROR)
        logger.propagate = False
        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        handler.setFormatter(JsonFormatter())
        logger.handlers = [handler]
        try:
            try:
                raise ValueError("boom-trace")
            except ValueError:
                log_event(logger, logging.ERROR, "err", exc_info=True, path="/x")
        finally:
            logger.handlers = []
        payload = json.loads(buf.getvalue().strip().splitlines()[-1])
        self.assertEqual(payload["msg"], "err")
        self.assertEqual(payload["path"], "/x")
        self.assertIn("exc", payload)
        self.assertIn("boom-trace", payload["exc"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

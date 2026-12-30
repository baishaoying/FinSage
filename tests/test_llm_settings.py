"""网页端 LLM 设置：开关、API Key / Base URL / 模型更新、持久化、运行时生效与鉴权。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finsage.config import (  # noqa: E402
    DEFAULT_LLM_BASE_URL,
    mask_api_key,
    settings,
    update_llm_settings,
)


class TestLlmSettingsConfig(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._old_env = os.environ.get("FINSAGE_LLM_SETTINGS")
        os.environ["FINSAGE_LLM_SETTINGS"] = str(Path(self._tmp.name) / "llm_settings.json")
        self.addCleanup(self._restore_env)
        self._saved = (settings.llm_api_key, settings.llm_base_url, settings.llm_model, settings.llm_enabled_override)
        self.addCleanup(self._restore_settings)
        settings.llm_api_key = ""
        settings.llm_base_url = DEFAULT_LLM_BASE_URL
        settings.llm_model = "qwen-plus"
        settings.llm_enabled_override = None

    def _restore_env(self):
        if self._old_env is None:
            os.environ.pop("FINSAGE_LLM_SETTINGS", None)
        else:
            os.environ["FINSAGE_LLM_SETTINGS"] = self._old_env

    def _restore_settings(self):
        settings.llm_api_key, settings.llm_base_url, settings.llm_model, settings.llm_enabled_override = self._saved

    def test_mask_api_key(self):
        self.assertEqual(mask_api_key(""), "")
        self.assertEqual(mask_api_key("short"), "****")
        self.assertEqual(mask_api_key("sk-test-1234567890"), "sk-t****7890")

    def test_enable_requires_key(self):
        with self.assertRaises(ValueError):
            update_llm_settings(enabled=True)

    def test_invalid_base_url_rejected(self):
        with self.assertRaises(ValueError):
            update_llm_settings(enabled=True, api_key="sk-test-1234567890", base_url="ftp://example.com/v1")

    def test_update_persists_and_masks(self):
        view = update_llm_settings(
            enabled=True, api_key="sk-test-1234567890", base_url="https://api.deepseek.com/v1/", model="deepseek-chat",
        )
        self.assertTrue(view["enabled"])
        self.assertTrue(view["configured"])
        self.assertEqual(view["api_key_masked"], "sk-t****7890")
        self.assertNotIn("sk-test-1234567890", json.dumps(view))
        self.assertEqual(view["base_url"], "https://api.deepseek.com/v1")  # 去掉末尾斜杠
        self.assertEqual(settings.llm_model, "deepseek-chat")
        data = json.loads((Path(self._tmp.name) / "llm_settings.json").read_text(encoding="utf-8"))
        self.assertEqual(data["api_key"], "sk-test-1234567890")
        self.assertTrue(data["enabled"])
        self.assertEqual(data["model"], "deepseek-chat")

    def test_disable_keeps_key_and_reenable_without_key(self):
        update_llm_settings(enabled=True, api_key="sk-test-1234567890")
        view = update_llm_settings(enabled=False)
        self.assertFalse(view["enabled"])
        self.assertTrue(view["configured"])
        self.assertFalse(settings.llm_enabled)
        view = update_llm_settings(enabled=True)  # 不传 key → 沿用已保存的 Key
        self.assertTrue(view["enabled"])
        self.assertEqual(settings.llm_api_key, "sk-test-1234567890")

    def test_clear_api_key(self):
        update_llm_settings(enabled=True, api_key="sk-test-1234567890")
        view = update_llm_settings(enabled=False, clear_api_key=True)
        self.assertFalse(view["configured"])
        self.assertEqual(view["api_key_masked"], "")
        self.assertEqual(settings.llm_api_key, "")

    def test_blank_base_url_falls_back_to_default(self):
        view = update_llm_settings(enabled=True, api_key="sk-test-1234567890", base_url="  ")
        self.assertEqual(view["base_url"], DEFAULT_LLM_BASE_URL)


class TestLlmSettingsApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from fastapi.testclient import TestClient  # noqa: F401
        except Exception:  # pragma: no cover
            raise unittest.SkipTest("fastapi/httpx 未安装")
        cls._tmp = tempfile.TemporaryDirectory()
        cls._old_env = os.environ.get("FINSAGE_LLM_SETTINGS")
        os.environ["FINSAGE_LLM_SETTINGS"] = str(Path(cls._tmp.name) / "llm_settings.json")
        cls._saved = (
            settings.llm_api_key, settings.llm_base_url, settings.llm_model,
            settings.llm_enabled_override, settings.api_key,
        )
        settings.llm_api_key = ""
        settings.llm_base_url = DEFAULT_LLM_BASE_URL
        settings.llm_model = "qwen-plus"
        settings.llm_enabled_override = None
        settings.api_key = ""

        import finsage.api as api
        from finsage.graph import FinSageEngine

        cls.api = api
        cls.engine = FinSageEngine(use_llm=False)
        cls.engine.ingest_file("sample_data/demo_report.md")
        cls._old_engine = api._engine
        api._engine = cls.engine
        api._sessions.clear()
        with api._agent_lock:
            api._agent_cache.clear()
        cls.client = TestClient(api.create_app())

    @classmethod
    def tearDownClass(cls):
        api = cls.api
        api._engine = cls._old_engine
        api._sessions.clear()
        with api._agent_lock:
            api._agent_cache.clear()
        (settings.llm_api_key, settings.llm_base_url, settings.llm_model,
         settings.llm_enabled_override, settings.api_key) = cls._saved
        if cls._old_env is None:
            os.environ.pop("FINSAGE_LLM_SETTINGS", None)
        else:
            os.environ["FINSAGE_LLM_SETTINGS"] = cls._old_env
        cls._tmp.cleanup()

    def setUp(self):
        settings.api_key = ""
        settings.llm_api_key = ""
        settings.llm_base_url = DEFAULT_LLM_BASE_URL
        settings.llm_model = "qwen-plus"
        settings.llm_enabled_override = None
        self.engine.refresh_llm()
        with self.api._agent_lock:
            self.api._agent_cache.clear()

    def test_get_returns_masked_settings(self):
        r = self.client.get("/api/settings/llm")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertFalse(body["enabled"])
        self.assertFalse(body["configured"])
        self.assertFalse(body["active"])
        for k in ("api_key_masked", "base_url", "model", "defaults", "llm_package", "agent_package"):
            self.assertIn(k, body)

    def test_post_enable_without_key_rejected(self):
        r = self.client.post("/api/settings/llm", json={"enabled": True})
        self.assertEqual(r.status_code, 400)
        self.assertIsNone(self.engine.llm)

    def test_post_invalid_base_url_rejected(self):
        r = self.client.post(
            "/api/settings/llm",
            json={"enabled": True, "api_key": "sk-test-1234567890", "base_url": "not-a-url"},
        )
        self.assertEqual(r.status_code, 400)

    def test_enable_then_disable_takes_effect_without_restart(self):
        r = self.client.post("/api/settings/llm", json={
            "enabled": True, "api_key": "sk-test-1234567890",
            "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat",
        })
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["enabled"])
        self.assertTrue(body["active"])
        self.assertEqual(body["api_key_masked"], "sk-t****7890")
        self.assertNotIn("sk-test-1234567890", r.text)
        self.assertIsNotNone(self.engine.llm)
        self.assertEqual(self.engine.llm.config.model, "deepseek-chat")
        self.assertEqual(self.engine.llm.config.base_url, "https://api.deepseek.com/v1")
        self.assertTrue(self.client.get("/health").json()["llm_enabled"])

        # 关闭：不重启，engine.llm 立即置空，Key 仍保留
        r2 = self.client.post("/api/settings/llm", json={"enabled": False})
        self.assertEqual(r2.status_code, 200)
        self.assertFalse(r2.json()["enabled"])
        self.assertTrue(r2.json()["configured"])
        self.assertIsNone(self.engine.llm)
        self.assertFalse(self.client.get("/health").json()["llm_enabled"])

        # 再次启用：不重填 Key 也能用已保存的 Key
        r3 = self.client.post("/api/settings/llm", json={"enabled": True})
        self.assertEqual(r3.status_code, 200)
        self.assertTrue(r3.json()["active"])
        self.assertIsNotNone(self.engine.llm)
        self.assertEqual(self.engine.llm.config.api_key, "sk-test-1234567890")

    def test_clear_key(self):
        self.client.post("/api/settings/llm", json={"enabled": True, "api_key": "sk-test-1234567890"})
        r = self.client.post("/api/settings/llm", json={"enabled": False, "clear_api_key": True})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertFalse(body["configured"])
        self.assertEqual(body["api_key_masked"], "")
        self.assertIsNone(self.engine.llm)

    def test_requires_api_key_when_auth_enabled(self):
        settings.api_key = "secret-key"
        try:
            self.assertEqual(self.client.get("/api/settings/llm").status_code, 401)
            self.assertEqual(self.client.post("/api/settings/llm", json={"enabled": False}).status_code, 401)
            r = self.client.get("/api/settings/llm", headers={"X-API-Key": "secret-key"})
            self.assertEqual(r.status_code, 200)
        finally:
            settings.api_key = ""


if __name__ == "__main__":
    unittest.main()

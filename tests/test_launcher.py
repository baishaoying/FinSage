"""一键启动器（start.py）的离线单元测试：不启动真实服务，只测配置生成/修复、索引回退与端口选择。"""
from __future__ import annotations

import socket
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import start  # noqa: E402


class TestLauncherEnv(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        (self.root / "index").mkdir()

    def test_creates_env_from_example(self) -> None:
        (self.root / ".env.example").write_text(
            "LLM_API_KEY=\nINDEX_PATH=./index/store.json\nEMBEDDING_BACKEND=auto\n", encoding="utf-8"
        )
        (self.root / "index" / "store_5y.json").write_text("{}", encoding="utf-8")
        messages = start.ensure_env(self.root)
        self.assertEqual(len(messages), 1)
        env = start._read_env(self.root / ".env")
        self.assertEqual(env["INDEX_PATH"], "./index/store_5y.json")
        self.assertEqual(env["EMBEDDING_BACKEND"], "hash")
        self.assertEqual(env["LLM_API_KEY"], "")

    def test_auto_embedding_switched_to_hash_when_key_present(self) -> None:
        (self.root / ".env").write_text(
            "LLM_API_KEY=sk-test\nEMBEDDING_BACKEND=auto\nINDEX_PATH=./index/store_5y.json\n", encoding="utf-8"
        )
        messages = start.ensure_env(self.root)
        self.assertTrue(any("EMBEDDING_BACKEND" in m for m in messages))
        env = start._read_env(self.root / ".env")
        self.assertEqual(env["EMBEDDING_BACKEND"], "hash")
        self.assertTrue((self.root / ".env.bak").exists())
        # 再跑一次不应重复改动
        self.assertEqual(start.ensure_env(self.root), [])

    def test_env_untouched_when_already_usable(self) -> None:
        (self.root / ".env").write_text(
            "LLM_API_KEY=\nEMBEDDING_BACKEND=hash\nINDEX_PATH=./index/store_5y.json\n", encoding="utf-8"
        )
        self.assertEqual(start.ensure_env(self.root), [])
        self.assertFalse((self.root / ".env.bak").exists())

    def test_set_env_key_appends_and_backs_up(self) -> None:
        (self.root / ".env").write_text("LLM_API_KEY=\n", encoding="utf-8")
        self.assertTrue(start.set_env_key(self.root, "INDEX_PATH", "./index/store_5y.json"))
        env = start._read_env(self.root / ".env")
        self.assertEqual(env["INDEX_PATH"], "./index/store_5y.json")
        self.assertTrue((self.root / ".env.bak").exists())
        self.assertFalse(start.set_env_key(self.root, "INDEX_PATH", "./index/store_5y.json"))

    def test_set_env_key_creates_missing_env(self) -> None:
        self.assertTrue(start.set_env_key(self.root, "INDEX_PATH", "./index/store_5y.json"))
        self.assertEqual(start._read_env(self.root / ".env")["INDEX_PATH"], "./index/store_5y.json")


class TestLauncherIndex(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        (self.root / "index").mkdir()

    def test_falls_back_when_configured_index_missing(self) -> None:
        (self.root / ".env").write_text("INDEX_PATH=./index/store.json\n", encoding="utf-8")
        (self.root / "index" / "store_5y.json").write_text("{}", encoding="utf-8")
        path, rel = start.resolve_index(self.root)
        self.assertEqual(rel, "./index/store_5y.json")
        self.assertIsNotNone(path)
        self.assertTrue(path.is_file())

    def test_keeps_configured_index_when_it_exists(self) -> None:
        (self.root / ".env").write_text("INDEX_PATH=./index/custom.json\n", encoding="utf-8")
        (self.root / "index" / "custom.json").write_text("{}", encoding="utf-8")
        (self.root / "index" / "store_5y.json").write_text("{}", encoding="utf-8")
        path, rel = start.resolve_index(self.root)
        self.assertEqual(rel, "./index/custom.json")
        self.assertIsNotNone(path)

    def test_returns_none_when_no_index(self) -> None:
        path, rel = start.resolve_index(self.root)
        self.assertIsNone(path)
        self.assertEqual(rel, "./index/store.json")


class TestLauncherPortAndArgs(unittest.TestCase):
    def test_find_free_port_skips_busy_port(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy = sock.getsockname()[1]
        try:
            got = start.find_free_port("127.0.0.1", busy, tries=10)
        finally:
            sock.close()
        self.assertNotEqual(got, busy)
        self.assertGreater(got, busy)

    def test_parse_args_defaults(self) -> None:
        args = start.parse_args([])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 8000)
        self.assertFalse(args.no_browser)
        self.assertFalse(args.reindex)
        self.assertFalse(args.check)
        self.assertFalse(args.no_install)

    def test_parse_args_flags(self) -> None:
        args = start.parse_args(["--port", "9000", "--host", "0.0.0.0", "--no-browser", "--check", "--reindex"])
        self.assertEqual(args.port, 9000)
        self.assertEqual(args.host, "0.0.0.0")
        self.assertTrue(args.no_browser)
        self.assertTrue(args.check)
        self.assertTrue(args.reindex)


if __name__ == "__main__":
    unittest.main()

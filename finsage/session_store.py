"""可选的 SQLite 会话持久化：服务重启后仍可继续多轮对话（默认关闭，纯内存 LRU）。

启用方式：设置环境变量 FINSAGE_SESSION_DB=./data/sessions.db（或传给 SqliteSessionStore）。
表结构：sessions(session_id TEXT PRIMARY KEY, data TEXT, updated_at REAL)。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .session import Conversation


class SqliteSessionStore:
    """线程安全的会话存储（sqlite3 连接加锁复用）。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS sessions ("
                "session_id TEXT PRIMARY KEY, data TEXT NOT NULL, updated_at REAL NOT NULL)"
            )
            self._conn.commit()

    def load(self, session_id: str) -> Conversation | None:
        with self._lock:
            row = self._conn.execute("SELECT data FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if not row:
            return None
        try:
            return Conversation.from_dict(json.loads(row[0]))
        except Exception:
            return None

    def save(self, session_id: str, conv: Conversation) -> None:
        payload = json.dumps(conv.to_dict(), ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions (session_id, data, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at",
                (session_id, payload, time.time()),
            )
            self._conn.commit()

    def delete(self, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM sessions").fetchone()
        return int(row[0]) if row else 0

    def list_ids(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{"session_id": sid, "updated_at": ts} for sid, ts in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

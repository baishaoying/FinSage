"""可观测性：结构化 JSON 日志、请求 ID 上下文与进程内指标（/metrics）。

设计目标：
- 零外部依赖：只用标准库，未安装 fastapi/uvicorn 也能导入；
- 日志可机读：每条日志一行 JSON（ts / level / logger / msg / request_id + 自定义字段），
  通过环境变量 FINSAGE_LOG_JSON=0 可切回纯文本；
- 指标轻量：计数器 + 延迟/召回分数直方图（保留最近 2000 个样本），进程重启即重置。

环境变量：
- FINSAGE_LOG_LEVEL   日志级别（默认 INFO）
- FINSAGE_LOG_JSON    1/0，是否输出 JSON 行日志（默认 1）
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import uuid
from collections import defaultdict
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

# 当前请求的追踪上下文：request_id 用于日志串联；trace 字典由引擎写入阶段耗时与召回分数
request_id_var: ContextVar[str] = ContextVar("finsage_request_id", default="-")
trace_var: ContextVar[dict[str, Any] | None] = ContextVar("finsage_trace", default=None)


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def start_trace() -> dict[str, Any]:
    """开始一次请求级追踪，返回可变字典（引擎/接口把阶段耗时、召回分数写进去）。"""
    tr: dict[str, Any] = {}
    trace_var.set(tr)
    return tr


class JsonFormatter(logging.Formatter):
    """一行一条 JSON 的结构化日志格式。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": getattr(record, "request_id", None) or request_id_var.get(),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            for k, v in extra.items():
                payload.setdefault(k, v)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


_TEXT_FORMAT = "%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s"


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = request_id_var.get()
        return True


_configured = False


def setup_logging(level: str | None = None, json_logs: bool | None = None) -> None:
    """配置 finsage 包日志：JSON 行输出（默认）或纯文本；重复调用安全。"""
    global _configured
    level_name = (level or os.getenv("FINSAGE_LOG_LEVEL", "INFO")).upper()
    if json_logs is None:
        json_logs = os.getenv("FINSAGE_LOG_JSON", "1").strip().lower() not in ("0", "false", "no", "off")
    pkg = logging.getLogger("finsage")
    pkg.setLevel(getattr(logging, level_name, logging.INFO))
    pkg.propagate = False
    if _configured and pkg.handlers:
        # 仅更新级别/格式，避免重复添加 handler
        for h in pkg.handlers:
            h.setFormatter(JsonFormatter() if json_logs else logging.Formatter(_TEXT_FORMAT))
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(_RequestIdFilter())
    handler.setFormatter(JsonFormatter() if json_logs else logging.Formatter(_TEXT_FORMAT))
    pkg.handlers = [handler]
    _configured = True


def log_event(logger: logging.Logger, level: int, msg: str, exc_info: Any = False, **fields: Any) -> None:
    """输出带结构化字段的日志（字段进入 JSON 顶层，便于检索/聚合）；exc_info=True/异常对象 时附带堆栈。"""
    logger.log(level, msg, extra={"fields": fields}, exc_info=exc_info)


def _percentile(ordered: list[float], q: float) -> float:
    if not ordered:
        return 0.0
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


class Metrics:
    """进程内指标：计数器 + 直方图（保留最近 N 个样本，够本地/演示观测用）。"""

    def __init__(self, max_samples: int = 2000):
        self._lock = threading.Lock()
        self._counters: dict[str, float] = defaultdict(float)
        self._samples: dict[str, list[float]] = defaultdict(list)
        self._max_samples = max_samples
        self.started_at = time.time()

    def inc(self, name: str, n: float = 1.0) -> None:
        with self._lock:
            self._counters[name] += n

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            lst = self._samples[name]
            lst.append(float(value))
            if len(lst) > self._max_samples:
                del lst[: len(lst) - self._max_samples]

    def counter(self, name: str) -> float:
        with self._lock:
            return self._counters.get(name, 0.0)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counters = {k: (int(v) if float(v).is_integer() else round(v, 4)) for k, v in sorted(self._counters.items())}
            hists: dict[str, dict[str, float]] = {}
            for name, lst in sorted(self._samples.items()):
                if not lst:
                    continue
                ordered = sorted(lst)
                hists[name] = {
                    "count": len(ordered),
                    "mean": round(sum(ordered) / len(ordered), 3),
                    "p50": round(_percentile(ordered, 0.5), 3),
                    "p95": round(_percentile(ordered, 0.95), 3),
                    "p99": round(_percentile(ordered, 0.99), 3),
                    "max": round(ordered[-1], 3),
                }
        return {
            "uptime_s": round(time.time() - self.started_at, 1),
            "counters": counters,
            "histograms": hists,
        }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._samples.clear()
            self.started_at = time.time()


metrics = Metrics()

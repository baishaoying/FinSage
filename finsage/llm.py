"""LLM 客户端（OpenAI 兼容端点）：LLM_API_KEY / LLM_BASE_URL / LLM_MODEL 可配。

- 未配置 Key 或调用失败时返回 None，由引擎自动降级为抽取式问答，保证无 Key 也能跑通；
- 支持 Chat Completions 的 tools（function calling）与 token 用量统计（usage）。
"""
from __future__ import annotations

import json
import logging
import random
import threading
import time
from typing import Any, Iterator

from .config import LLMConfig, settings
from .observability import metrics

logger = logging.getLogger(__name__)


class LLMStreamInterrupted(RuntimeError):
    """流式输出已经开始（已产出部分 token）后中断：上层必须丢弃半截文本并降级为抽取式。"""


def _is_retryable(exc: Exception) -> bool:
    """判断 LLM 调用异常是否值得重试：限流 / 5xx / 超时 / 连接类可重试，鉴权 / 参数错误不重试。"""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status == 429 or 500 <= status < 600
    name = type(exc).__name__
    return name in {
        "RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError",
        "Timeout", "ConnectError", "ReadTimeout", "ConnectTimeout", "PoolTimeout",
    }

ABSTAIN_PHRASE = "资料中未找到相关信息"

SYSTEM_PROMPT = f"""你是中文财报问答助手。严格依据提供的【资料】回答问题，禁止编造任何数字或事实。
规则：
1. 所有数值必须来自【资料】，或由【资料】中的数值经明确算式计算得出，并在答案中列出算式。
2. 若提供了【确定性计算结果】，必须直接采用该结果与算式，不要自行重算或改写数字。
3. 若资料不足以回答，只回答"{ABSTAIN_PHRASE}"，不要猜测或补充。
4. 回答简洁，中文作答，结尾用 [来源N] 标注引用的资料编号。"""


def build_user_prompt(question: str, context: str, calc_text: str = "") -> str:
    """拼接用户消息：【资料】+【确定性计算结果】(可选) +【问题】。"""
    parts = [f"【资料】\n{context}"]
    if calc_text:
        parts.append(f"【确定性计算结果】\n{calc_text}")
    parts.append(f"【问题】\n{question}")
    return "\n\n".join(parts)


class LLMClient:
    """OpenAI 兼容 Chat Completions 客户端（懒加载 openai 包）。"""

    def __init__(self, config: LLMConfig | None = None):
        self.config = (config or LLMConfig()).resolved()
        self._client: Any = None
        self._client_error: str | None = None
        self.usage: dict[str, int] = {
            "calls": 0,
            "failures": 0,
            "retries": 0,
            "circuit_short_circuits": 0,
            "stream_interruptions": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        # 熔断状态：连续失败达到阈值后冷却一段时间，期间直接降级不再打上游
        self._cb_lock = threading.Lock()
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    @property
    def enabled(self) -> bool:
        return bool(self.config.api_key)

    @property
    def model(self) -> str:
        return self.config.model or ""

    def reset_usage(self) -> None:
        for k in self.usage:
            self.usage[k] = 0

    def _circuit_allows(self) -> bool:
        """熔断器是否放行：连续失败达到阈值后冷却期内直接短路；冷却结束放行一次探活。"""
        threshold = settings.llm_circuit_threshold
        if threshold <= 0:
            return True
        with self._cb_lock:
            if self._circuit_open_until <= 0:
                return True
            if time.monotonic() >= self._circuit_open_until:
                self._circuit_open_until = 0.0  # 半开：放行探活请求
                return True
            return False

    def _record_success(self) -> None:
        with self._cb_lock:
            self._consecutive_failures = 0
            self._circuit_open_until = 0.0

    def _record_failure(self) -> None:
        threshold = settings.llm_circuit_threshold
        with self._cb_lock:
            self._consecutive_failures += 1
            if threshold > 0 and self._consecutive_failures >= threshold:
                self._circuit_open_until = time.monotonic() + max(0.0, settings.llm_circuit_cooldown)
                logger.warning(
                    "LLM 连续失败 %d 次，熔断 %.0fs", self._consecutive_failures, settings.llm_circuit_cooldown,
                )
                metrics.inc("llm_circuit_open_total")

    def _sleep_before_retry(self, attempt: int) -> None:
        """指数退避 + 抖动（attempt 从 1 开始）。"""
        base = max(0.0, settings.llm_retry_backoff)
        if base <= 0:
            return
        time.sleep(base * (2 ** (attempt - 1)) + random.uniform(0, base * 0.2))

    def _get_client(self):
        if self._client is not None:
            return self._client
        if self._client_error:
            raise RuntimeError(self._client_error)
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - 取决于本地依赖
            self._client_error = "未安装 openai 包：pip install -e '.[llm]'"
            raise RuntimeError(self._client_error) from exc
        self._client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=self.config.timeout,
            max_retries=0,
        )
        return self._client

    def chat_message(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> dict[str, Any] | None:
        """调用 Chat Completions。

        返回 {"content": str, "tool_calls": [{"id", "name", "arguments": dict}]}；
        未配置 Key 或调用失败返回 None（由上层降级）。
        """
        if not self.enabled:
            return None
        if not self._circuit_allows():
            self.usage["circuit_short_circuits"] += 1
            metrics.inc("llm_short_circuit_total")
            logger.warning("LLM 熔断中，直接降级为抽取式")
            return None
        max_retries = max(0, settings.llm_max_retries)
        attempt = 0
        while True:
            try:
                out = self._chat_once(messages, temperature=temperature, tools=tools, tool_choice=tool_choice)
                self._record_success()
                return out
            except Exception as exc:  # 网络 / 鉴权 / 超时 / 限流：可重试的先退避重试，否则降级
                if _is_retryable(exc) and attempt < max_retries:
                    attempt += 1
                    self.usage["retries"] += 1
                    metrics.inc("llm_retries_total")
                    logger.warning("LLM 调用失败（第 %d 次重试）：%s", attempt, exc)
                    self._sleep_before_retry(attempt)
                    continue
                self.usage["failures"] += 1
                self._record_failure()
                metrics.inc("llm_failures_total")
                logger.warning("LLM 调用失败，降级为抽取式：%s", exc)
                return None

    def _chat_once(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> dict[str, Any] | None:
        """单次 Chat Completions 调用（不含重试/熔断），异常向上抛给调用方处理。"""
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature if temperature is None else temperature,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        resp = client.chat.completions.create(**kwargs)
        self.usage["calls"] += 1
        metrics.inc("llm_calls_total")
        usage = getattr(resp, "usage", None)
        if usage is not None:
            self.usage["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
            self.usage["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
            self.usage["total_tokens"] += int(getattr(usage, "total_tokens", 0) or 0)

        msg = resp.choices[0].message
        content = (getattr(msg, "content", None) or "").strip()
        tool_calls: list[dict[str, Any]] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            fn = tc.function
            try:
                args = json.loads(fn.arguments or "{}")
            except (TypeError, ValueError):
                args = {}
            if not isinstance(args, dict):
                args = {}
            tool_calls.append({"id": getattr(tc, "id", ""), "name": fn.name, "arguments": args})
        if not content and not tool_calls:
            return None
        return {"content": content, "tool_calls": tool_calls}

    def chat(self, messages: list[dict[str, Any]], temperature: float | None = None) -> str | None:
        """只取文本回复；未配置 Key 或调用失败返回 None。"""
        msg = self.chat_message(messages, temperature=temperature)
        return (msg or {}).get("content") or None

    def ask(self, question: str, context: str, calc_text: str = "") -> str | None:
        """带财报问答系统提示词的单轮问答。"""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, context, calc_text)},
        ]
        return self.chat(messages)

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
    ) -> Iterator[str]:
        """流式调用 Chat Completions，逐段产出文本增量。

        未配置 Key 时直接结束；首个 token 之前失败（可重试错误）按退避重试，仍失败则记一次失败并结束
        （上层降级为抽取式）；已经开始输出后中断会抛 LLMStreamInterrupted，上层丢弃半截文本。
        若服务端在最后一个 chunk 里带 usage（如 stream_options.include_usage），一并累计。
        """
        if not self.enabled:
            return
        max_retries = max(0, settings.llm_max_retries)
        first_timeout = max(0.0, settings.llm_stream_first_token_timeout)
        total_timeout = max(0.0, settings.llm_stream_total_timeout)
        attempt = 0
        while True:
            if not self._circuit_allows():
                self.usage["circuit_short_circuits"] += 1
                metrics.inc("llm_short_circuit_total")
                logger.warning("LLM 熔断中，流式请求直接降级为抽取式")
                return
            stream = None
            yielded = False
            try:
                client = self._get_client()
                kwargs: dict[str, Any] = {
                    "model": self.config.model,
                    "temperature": self.config.temperature if temperature is None else temperature,
                    "messages": messages,
                    "stream": True,
                }
                stream = client.chat.completions.create(**kwargs)
                self.usage["calls"] += 1
                metrics.inc("llm_calls_total")
                start = time.monotonic()
                first = True
                for chunk in stream:
                    now = time.monotonic()
                    if first and first_timeout > 0 and now - start > first_timeout:
                        raise TimeoutError(f"LLM 流式首 token 超过 {first_timeout:.0f}s")
                    if total_timeout > 0 and now - start > total_timeout:
                        raise TimeoutError(f"LLM 流式输出超过 {total_timeout:.0f}s")
                    first = False
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        self.usage["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
                        self.usage["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
                        self.usage["total_tokens"] += int(getattr(usage, "total_tokens", 0) or 0)
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    text = getattr(delta, "content", None) if delta is not None else None
                    if text:
                        yielded = True
                        yield text
                self._record_success()
                return
            except GeneratorExit:
                raise
            except Exception as exc:  # 网络 / 鉴权 / 超时 / 限流
                if yielded:
                    # 已输出部分内容：不重试，标记中断让上层丢弃半截答案并降级为抽取式
                    self.usage["failures"] += 1
                    self.usage["stream_interruptions"] += 1
                    self._record_failure()
                    metrics.inc("llm_failures_total")
                    metrics.inc("llm_stream_interruptions_total")
                    logger.warning("LLM 流式输出中断（已输出部分内容，将丢弃）：%s", exc)
                    raise LLMStreamInterrupted(str(exc)) from exc
                if _is_retryable(exc) and attempt < max_retries:
                    attempt += 1
                    self.usage["retries"] += 1
                    metrics.inc("llm_retries_total")
                    logger.warning("LLM 流式调用失败（第 %d 次重试）：%s", attempt, exc)
                    self._sleep_before_retry(attempt)
                    continue
                self.usage["failures"] += 1
                self._record_failure()
                metrics.inc("llm_failures_total")
                logger.warning("LLM 流式调用失败，降级为抽取式：%s", exc)
                return
            finally:
                if stream is not None:
                    close = getattr(stream, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:
                            pass

    def ask_stream(self, question: str, context: str, calc_text: str = "") -> Iterator[str]:
        """带财报问答系统提示词的单轮流式问答。"""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, context, calc_text)},
        ]
        yield from self.chat_stream(messages)


def ask_llm(question: str, context: str, calc_text: str = "") -> str | None:
    """兼容旧接口：使用环境变量配置的默认 LLM。"""
    return LLMClient().ask(question, context, calc_text)

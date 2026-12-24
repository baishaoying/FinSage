"""LLM 客户端（OpenAI 兼容端点）：LLM_API_KEY / LLM_BASE_URL / LLM_MODEL 可配。

- 未配置 Key 或调用失败时返回 None，由引擎自动降级为抽取式问答，保证无 Key 也能跑通；
- 支持 Chat Completions 的 tools（function calling）与 token 用量统计（usage）。
"""
from __future__ import annotations

import json
import logging
from typing import Any, Iterator

from .config import LLMConfig

logger = logging.getLogger(__name__)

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
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    @property
    def enabled(self) -> bool:
        return bool(self.config.api_key)

    @property
    def model(self) -> str:
        return self.config.model or ""

    def reset_usage(self) -> None:
        for k in self.usage:
            self.usage[k] = 0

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
        try:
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
        except Exception as exc:  # 网络 / 鉴权 / 超时 / 限流统一降级
            self.usage["failures"] += 1
            logger.warning("LLM 调用失败，降级为抽取式：%s", exc)
            return None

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

        未配置 Key 时直接结束；网络 / 鉴权 / 超时等异常记一次失败并结束（上层降级为抽取式）。
        若服务端在最后一个 chunk 里带 usage（如 stream_options.include_usage），一并累计。
        """
        if not self.enabled:
            return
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
            for chunk in stream:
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
                    yield text
        except Exception as exc:  # 网络 / 鉴权 / 超时 / 限流统一降级
            self.usage["failures"] += 1
            logger.warning("LLM 流式调用失败，降级为抽取式：%s", exc)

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

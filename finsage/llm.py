"""LLM 客户端（可选增强）：OpenAI 兼容端点；无 Key 时返回 None 走抽取式问答。"""
from __future__ import annotations

from .config import settings

SYSTEM_PROMPT = """你是中文财报问答助手。严格依据提供的【资料】回答问题，禁止编造任何数字或事实。
规则：
1. 所有数值必须来自资料或由资料中的数值经明确算式计算得出，并在答案中列出算式。
2. 若资料不足以回答，直接回答"资料中未找到相关信息"，不要猜测。
3. 回答简洁，中文作答，末尾用 [来源N] 标注引用的资料编号。"""


def ask_llm(question: str, context: str) -> str | None:
    """调用 LLM；未配置 Key 或调用失败时返回 None，由上层降级为抽取式。"""
    if not settings.llm_enabled:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_api_base)
        resp = client.chat.completions.create(
            model=settings.llm_model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"【资料】\n{context}\n\n【问题】\n{question}"},
            ],
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return None

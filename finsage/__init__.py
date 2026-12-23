"""FinSage - 中文财报/公告智能问答系统。

核心能力：
- 表格数值精准：结构化抽取 + 中文数值解析 + 查表/同比/占比/差额精确计算
- 引用溯源：每个答案数字可回溯到「文件 / 页码 / 表名 / 行列」
- 真实年报评测：45 + 24 题真实年报评测集（含留出集）+ 严格判定 + 检索消融
- Agentic RAG：LLM function calling 多轮规划 + 并行工具（lookup_table / compute_metric / search_documents / abstain）+ LangGraph 状态机 + grounding 校验
- 轻量自包含：核心模块仅依赖标准库 + pdfplumber，LLM 为可选增强
"""

__version__ = "0.5.0"

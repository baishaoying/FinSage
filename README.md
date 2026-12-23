# FinSage · 中文财报智能问答

面向中文上市公司年报/公告的 RAG 问答系统，聚焦四个工程亮点：**表格数值精准、单元格级引用溯源、真实年报可复现评测、轻量自包含**。

> 一句话：普通 RAG 会"算错数、编出处"，FinSage 把财报里的数字交给确定性计算而非 LLM 心算，并把答案里每个数字回溯到「文件 / 页码 / 表名 / 行列」。

## 亮点

| 能力 | 做法 |
| --- | --- |
| **表格数值精准** | 表格结构化抽取 → 中文数值解析（万/亿/千分位/括号负数/千元等）→ 查表、同比、占比、差额由确定性代码计算，杜绝 LLM 心算错误 |
| **引用溯源** | 每个答案数字可回溯到具体表格单元格（页 / 表 / 行 / 列），计算题直接引用参与计算的原始单元格 |
| **双路召回 + 精排（可插拔）** | BM25（字符 bigram）+ 向量检索 → RRF 融合 → 精排；向量后端可切 `hash / bge / api`，精排可切 `rule / bge / none`，方便做消融 |
| **拒答** | 问题内容词（IDF 加权）在召回切片中的覆盖率低于阈值时拒答，不硬编数字；无答案题单独评测 |
| **Agentic RAG** | LLM Function Calling 规划 → 调用确定性工具（查表 / 计算 / 全文检索 / 拒答）→ 结果回填再规划（多轮）→ 生成与校验；同一轮可并行多个工具调用；用 LangGraph `StateGraph` 编排，未装 langgraph 自动退化为顺序执行 |
| **真实年报评测** | 贵州茅台 2025 年报摘要 45 题（查表 / 计算 / 事实 / 拒答四类）+ 美的集团 2025 年报摘要 24 题留出集；引用标注精确到行列，判定口径严格；支持延迟 / token 统计与重复评测 |
| **轻量自包含** | 核心仅依赖标准库 + pdfplumber，**不填任何 API Key 就能跑通全流程**；配置 `LLM_API_KEY / LLM_BASE_URL` 后自动启用 LLM 生成（拒答识别 + 数字 grounding 校验 + 失败降级） |

## 架构

```
PDF / Markdown 公告
   │
   ├── 导入流程 ──► 解析(页码/表格) ──► 表格结构化(单位识别) ──► 切片(带引用) ──► BM25 + 向量索引
   │
   └── 查询流程 ──► 双路召回 ──► RRF 融合 ──► 精排 ──► 查表 / 数值计算(确定性)
                                                        │
                                    ┌───────────────────┼───────────────────┐
                                    ▼                   ▼                   ▼
                             LLM 生成(可选)      抽取式答案(默认)      拒答(覆盖率不足)
                                    └───────────────────┬───────────────────┘
                                                        ▼
                                              引用溯源 → 带出处答案
```

安装 `langgraph` 后，`FinSageEngine.build_graphs()` 可导出可视化两张 `StateGraph`；核心引擎本身独立可运行。

Agent 模式（`FinSageAgent`，需 LLM）在此之上多一条规划链路（多轮 + 并行工具调用）：

```
问题 ─► plan(LLM Function Calling，可一次返回多个 tool_calls)
          │  ▲
          │  │ 工具结果作为 role=tool 消息回填，模型决定继续调用或总结
          ▼  │
        act(并行执行 lookup_table / compute_metric / search_documents / abstain)
          │
          ├─(模型给出结论 / 达到 AGENT_MAX_ROUNDS)─► respond(生成 + grounding 校验) ─► 答案
          └─(工具未命中 / 失败)─► 回退 FinSageEngine.answer（确定性计算 + 覆盖率拒答 + 抽取式）
```

## 快速开始

```bash
# 1. 安装核心依赖（可选 dev / local / api / llm 增强）
pip install -e .
# 或全量：pip install -e ".[all]"
# 需要 LLM 生成（openai 包）：pip install -e ".[llm]"
# 需要本地 BGE 向量 / BGE 精排：pip install -e ".[local]"（transformers + torch）

# 2. （可选）配置 LLM，不配置也能跑
cp .env.example .env
# 编辑 .env 填入 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL（OpenAI 兼容端点，兼容 DashScope / DeepSeek / OpenAI）

# 3. 用示例财报跑评测（虚构数据，零依赖）
python eval/evaluate.py --doc sample_data/demo_report.md --dataset eval/dataset.json
# 配置了 LLM_API_KEY 后会自动走 LLM 生成；也可显式开关 / 临时传参：
python eval/evaluate.py --doc sample_data/demo_report.md --dataset eval/dataset.json \
  --api-key sk-xxx --base-url https://api.deepseek.com/v1 --model deepseek-chat
python eval/evaluate.py --doc sample_data/demo_report.md --dataset eval/dataset.json --no-llm

# Agent 模式（LLM 规划 + 多轮工具调用，需要配置 LLM_API_KEY）
python eval/evaluate.py --doc sample_data/demo_report.md --dataset eval/dataset.json --agent
# 单轮对照（AGENT_MAX_ROUNDS=1）/ 重复评测看方差（输出「准确率 mean ± std」、平均耗时、累计 tokens）
python eval/evaluate.py --doc sample_data/demo_report.md --dataset eval/dataset.json --agent --max-rounds 1
python eval/evaluate.py --doc sample_data/demo_report.md --dataset eval/dataset.json --agent --repeat 2

# 4. 跑单元测试
python -m pytest -q
```

### 启用 LLM（可选，OpenAI 兼容端点）

在 `.env` 或环境变量里配置三个变量即可，不配置时自动降级为抽取式问答：

| 变量 | 示例 | 说明 |
| --- | --- | --- |
| `LLM_API_KEY` | `sk-xxx` | API Key；兼容旧变量 `OPENAI_API_KEY` |
| `LLM_BASE_URL` | `https://dashscope.aliyuncs.com/compatible-mode/v1` / `https://api.deepseek.com/v1` / `https://api.openai.com/v1` | 端点地址；兼容旧变量 `OPENAI_API_BASE` |
| `LLM_MODEL` | `qwen-plus` / `deepseek-chat` / `gpt-4o-mini` | 模型名 |
| `LLM_TEMPERATURE` / `LLM_TIMEOUT` | `0.0` / `60` | 温度与超时（秒） |

也可在代码里显式传参：`FinSageEngine(llm=LLMConfig(api_key="sk-xxx", base_url="...", model="..."))`；评测脚本对应 `--api-key / --base-url / --model`。

启用 LLM 后 `answer()` 的链路：确定性查表/计算 → 把召回切片（`[来源N]`）+ `【确定性计算结果】` 一起交给 LLM 生成 → **拒答识别**（LLM 回复"资料中未找到相关信息"→ `mode=abstain`）→ **数字 grounding 校验**（答案里每个数字必须能在资料/计算结果中找到出处，否则降级为抽取式）→ 调用失败/超时自动降级。计算题无论是否走 LLM，`answer_value` 与单元格引用都来自确定性计算。

### Agentic RAG（可选，LLM 规划 + 多轮/并行工具调用 + LangGraph 状态机）

`FinSageAgent(engine)` 把"关键词路由"升级为"LLM 规划"：模型用 Function Calling 选工具，Agent 执行确定性工具并把结果回填给模型，模型据此决定**继续调用工具**（多轮）或**给出结论**（生成 + 校验）。

| 工具 | 作用 | 返回 |
| --- | --- | --- |
| `lookup_table(metric, period)` | 查表：某指标某期间的精确单元格值 | 数值 + `answer_value` + 单元格级引用 |
| `compute_metric(op, metric, period, denominator)` | 确定性计算：`yoy` 同比 / `ratio` 占比 / `delta` 差额 | 精确值 + 算式 + 参与计算的原始单元格引用 |
| `search_documents(query)` | 全文检索，供事实类问题生成 | 召回切片 → LLM 生成 + grounding 校验 |
| `abstain(reason)` | 资料中未披露时拒答 | `mode=abstain` |

**多轮 + 并行**（`finsage/agent.py`）：

- 一轮里模型可以一次返回多个 `tool_calls`（如同时查营业收入与归母净利润），Agent 用线程池并行执行（`AGENT_PARALLEL_TOOLS=0` 关闭），按调用顺序回填为 `assistant(tool_calls)` + 多条 `role=tool` 消息。
- 工具结果回填后再次进入 `plan`，模型可以继续调用工具（如先查表、再算同比），最多 `AGENT_MAX_ROUNDS` 轮（默认 3）；轮次用尽后再问一次模型（**不传 tools**）做总结，模型不总结则用确定性结果汇总。
- 实测（茅台 45 题）：37 题单轮、5 题两轮、3 题三轮；6 题出现同轮 2 个并行工具调用；工具调用分布 lookup 21 / compute 10 / search 34。
- 多结果汇总时按问题意图挑主答案（如问题含「增长率」→ 优先取 `yoy` 结果作为 `answer_value`），其余结果保留在答案正文与引用里。

工程细节（都是为了"少编、可查、可退化"）：

- **状态机**：`START → plan →(有工具调用)→ act → plan ⇄ act（多轮）→(无工具调用)→ respond → END`，用 LangGraph `StateGraph` 编译；未安装 langgraph 时自动走等价的顺序执行路径（测试断言两条路径结果一致）。
- **工具结果仍走校验**：模型总结里的数字必须能在「检索片段 + 工具结果（含引用定位）」中找到出处，否则丢弃总结、改用确定性汇总；`search_documents` 的覆盖率取「原问题」与「规划器改写后的检索词」的较高值，避免措辞不同被误拒答。
- **模型说拒答就拒答**：模型看到工具结果后仍回复"资料中未找到相关信息"时，即使工具查到了别的指标（如用营业收入顶替"海外收入"），也按 `abstain` 处理，不强行套用工具值。
- **防规划器幻觉**：`ratio` 的分子分母归一到同一行（如把「海外营业收入占比」退化成 营业收入/营业收入）时直接判未命中，回退引擎拒答，不输出无意义的 100%。
- **行匹配两段式**：先在所有表格里找「行标签完整包含」的匹配，全部落空才启用最长公共子串模糊匹配，避免「归属于上市公司股东的净利润」被同前缀的「…净资产」抢走。
- **算式可读 + 科学计数法可解析**：计算过程输出千分位数字（`(1,250,000,000 - 1,000,000,000) / |1,000,000,000| = 25.00%`），同时数值解析支持 `4.56452e+08`，保证 grounding 能正确比对上模型复述的数字。
- **兜底**：任何工具未命中、LLM 返回非法参数或调用失败，都回退到 `FinSageEngine.answer()`（确定性计算 + 覆盖率拒答 + 抽取式），保证 Agent 模式下不会比基线更差。
- **统计**：`LLMClient.usage` 记录调用次数、失败次数与 prompt/completion/total tokens，评测脚本输出每题耗时、p50/p95、总 tokens。

代码入口：`finsage/agent.py`；测试：`tests/test_agent.py`（mock OpenAI 兼容服务端模拟单轮/多轮/并行工具调用、拒答覆盖、回退、图/顺序一致性、工具 schema）。

### 用真实财报（复现论文级评测）

```bash
# 从巨潮资讯网下载公开年报摘要 PDF 到 corpus/（只存脚本，数据不进仓库）
# 注意 --year 是「公告披露年份」：2025 年年报在 2026 年披露
python scripts/fetch_cninfo.py --keyword "贵州茅台 2025年年度报告摘要" --year 2026 --out corpus
python scripts/fetch_cninfo.py --keyword "美的集团 2025年年度报告摘要" --year 2026 --out corpus

# 真实年报评测（45 题）
python eval/evaluate.py --doc "corpus/贵州茅台2025年年度报告摘要.pdf" --dataset eval/dataset_maotai2025.json

# 留出集评测（24 题，另一家公司、另一份文档）
python eval/evaluate.py --doc "corpus/美的集团2025年年度报告摘要.pdf" --dataset eval/dataset_midea2025.json

# 检索链路消融实验（输出 markdown 表）
python eval/ablation.py --doc "corpus/贵州茅台2025年年度报告摘要.pdf" --dataset eval/dataset_maotai2025.json
```

国内下载 BGE 模型时可设置 `HF_ENDPOINT=https://hf-mirror.com`。

### 用真实财报 / 启动 API

```bash
# 建索引
python scripts/build_index.py --dir corpus --out index/store.json

# 启动 API（需 pip install -e ".[api]"）
uvicorn finsage.api:app --host 127.0.0.1 --port 8000
```

API 接口：

- `POST /ingest`：上传 PDF/Markdown 并建索引
- `POST /query`：`{"question": "...", "stream": false}`，支持 SSE 流式
- `GET /health`：健康检查与切片数

## 评测结果

### 评测集

| 数据集 | 语料 | 题数 | 构成（numeric 查表 / calc 计算 / factual 事实 / unanswerable 拒答） | 用途 |
| --- | --- | ---: | --- | --- |
| `eval/dataset.json` | `sample_data/demo_report.md`（虚构教学数据） | 13 | 2 / 6 / 3 / 2 | 零依赖快速自检 |
| `eval/dataset_maotai2025.json` | 贵州茅台 2025 年年度报告摘要（2026-04-17 披露，7 页） | 45 | 14 / 10 / 13 / 8 | 真实年报主评测集（拒答阈值在此集校准） |
| `eval/dataset_midea2025.json` | 美的集团 2025 年年度报告摘要（2026-03-31 披露，7 页） | 24 | 7 / 5 / 7 / 5 | **留出集**：未参与任何阈值/规则调整，检验泛化 |

### 判定口径（严格版，见 `eval/evaluate.py`）

- **数值 / 计算题**：只比对引擎输出的结构化 `answer_value`（LLM/抽取式答案退化为只看首行主数值），容差为相对误差；不再"全文任意一个数字命中即算对"。
- **事实题**：归一化后包含标准答案（或 aliases），否则按字符 bigram F1 ≥ 0.7 判定。
- **拒答题**：必须 `mode == abstain` 才算对，答了数字即算错。
- **引用溯源**：gold 的每一条引用坐标都要被预测引用覆盖；「页/表级」忽略行列，「单元格级」要求 row/col 完全一致。

### 结果（无 LLM，抽取式 + 确定性计算）

| 数据集 | 总题数 | 数值类 | 事实 | 拒答 | 引用(页/表) | 引用(单元格) | 总准确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 示例集（虚构） | 13 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 真实年报集 · 贵州茅台 | 45 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 留出集 · 美的集团 | 24 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

### 结果（LLM 模式：DeepSeek `deepseek-chat`，2026-12-23 实测）

| 数据集 | 总题数 | 数值类 | 事实 | 拒答 | 引用(页/表) | 引用(单元格) | 总准确率 | 回答模式 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 示例集（虚构） | 13 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | llm 11 / abstain 2 |
| 真实年报集 · 贵州茅台 | 45 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | llm 37 / abstain 8 |
| 留出集 · 美的集团 | 24 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | llm 19 / abstain 5 |

LLM 模式下所有可回答题都成功走了 LLM 生成（无 grounding 降级、无调用失败），计算题的 `answer_value` 与单元格引用仍来自确定性计算；拒答题由 LLM 回复固定话术被识别为 `abstain`。

### 结果（Agent 模式：DeepSeek `deepseek-chat`，多轮 + 并行工具调用，2026-12-23 实测）

`--agent`：LLM 规划 → 并行执行工具 → 结果回填再规划（最多 `AGENT_MAX_ROUNDS=3` 轮）→ 生成校验；`--repeat 2` 用于看方差。

| 数据集 | 总题数 | 数值类 | 事实 | 拒答 | 引用(页/表) | 引用(单元格) | 总准确率 | 回答模式 | 平均耗时 | LLM 调用 / tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 示例集（虚构） | 13 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | agent 11 / abstain 2 | 1.03s/题（p95 1.45s） | 27 次 / 32,295 |
| 真实年报集 · 贵州茅台 | 45 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | agent 37 / abstain 8 | 1.19s/题（p95 2.36s） | 103 次 / 161,517 |
| 留出集 · 美的集团 | 24 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | agent 19 / abstain 5 | 1.25s/题（p95 2.29s） | 57 次 / 87,050 |

茅台 45 题的规划行为（实测）：37 题单轮、5 题两轮、3 题三轮；6 题在同一轮并行发起 2 个工具调用；工具调用次数 lookup_table 21 / compute_metric 10 / search_documents 34。

示例集 `--agent --repeat 2` 重复评测：总准确率 **100.0% ± 0.0%**，平均耗时 1.14s/题，累计 LLM 调用 53 次 / tokens 62,851（temperature=0）。

Agent 模式相比 LLM 模式的取舍：

- 多轮把「工具调用」和「自然语言收尾」拆成两次 LLM 往返，调用次数约为单轮的 1.8~2 倍（茅台 58 → 103 次、tokens 75k → 162k），平均耗时 +0.1~0.3s/题；换来的是模型可以先查表再计算、可以一轮并行查多个指标、且工具参数与结果都可校验。
- 代价是规划器偶尔路由错（如把「海外营业收入占比」退化成 营业收入/营业收入）或模型总结里出现无法溯源的数字，因此保留了同义行/限定词守卫、grounding 校验与引擎兜底，最终结果与基线持平（三个数据集均 100%）。
- `AGENT_MAX_ROUNDS=1`（或 `--max-rounds 1`）可退回单轮对照：模型只看一次工具结果就必须收尾，无法「先查表再计算 / 再检索」；本轮实测中茅台 8/45 题用到多轮（其中 3 题三轮），单轮无法覆盖这类需要多步取证的问题。

说明与局限（请和数字一起读）：

- 这是**单文档摘要级**评测（7 页、20~25 个切片），检索难度不高；100% 说明的是"数值查表/计算 → 单元格引用 → 拒答"这条确定性链路在真实年报上可用，不代表开放域多文档场景。
- 拒答阈值（0.35 / 0.55）是在茅台 45 题上校准的启发式；美的 24 题留出集未参与校准，结果同样 100%，但样本仍小，阈值可通过环境变量调整。
- 评测集由项目作者基于公开年报手工构造并标注，规模有限；LLM / Agent 模式结果来自单次运行（`temperature=0`，DeepSeek `deepseek-chat`），示例集做过 `--repeat 2` 方差检查（100.0% ± 0.0%），更大规模方差统计未做。
- 事实题判定是「归一化包含 gold 或 aliases，或 bigram F1 ≥ 0.7」；LLM 改写措辞（如「直销和批发代理**两类**渠道」）会绕开字面包含，因此 F03 补充了等价写法的 aliases（`直销和批发代理` 等），判定前也会去掉 Markdown 强调符号。这是评测口径的已知边界，不是模型答错。

### 消融实验

`python eval/ablation.py` 在同一份语料、同一套评测集上切换检索配置（结果如下）。

**贵州茅台 45 题**（20 个切片）：

| 配置 | 数值类 | 事实 | 拒答 | 引用(页/表) | 引用(单元格) | 总准确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 单路 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 哈希向量单路 | 100.0% | 69.2% | 100.0% | 94.6% | 100.0% | 91.1% |
| BM25 + 哈希向量 + RRF | 100.0% | 76.9% | 100.0% | 97.3% | 100.0% | 93.3% |
| BM25 + 哈希向量 + RRF + 规则精排 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| BM25 + BGE 向量 + RRF | 100.0% | 92.3% | 100.0% | 100.0% | 100.0% | 97.8% |
| BM25 + BGE 向量 + RRF + 规则精排 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| BM25 + BGE 向量 + RRF + BGE 精排 | 100.0% | 92.3% | 100.0% | 97.3% | 100.0% | 97.8% |

**美的集团 24 题（留出集）**（25 个切片）：

| 配置 | 数值类 | 事实 | 拒答 | 引用(页/表) | 引用(单元格) | 总准确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 单路 | 100.0% | 85.7% | 100.0% | 100.0% | 100.0% | 95.8% |
| 哈希向量单路 | 100.0% | 28.6% | 100.0% | 84.2% | 100.0% | 79.2% |
| BM25 + 哈希向量 + RRF | 100.0% | 42.9% | 100.0% | 100.0% | 100.0% | 83.3% |
| BM25 + 哈希向量 + RRF + 规则精排 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| BM25 + BGE 向量 + RRF | 91.7% | 85.7% | 100.0% | 94.7% | 91.7% | 91.7% |
| BM25 + BGE 向量 + RRF + 规则精排 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| BM25 + BGE 向量 + RRF + BGE 精排 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

观察：

- 小语料单文档场景下，数值 / 引用类题目的差距不大（确定性计算与引用模块兜底），配置差异主要体现在**事实题**（依赖 top-1 切片）。
- 哈希向量是零依赖兜底，单路明显弱于 BM25（事实题 69.2% / 28.6%）；换成本地 BGE 向量后单路事实题升到 92.3% / 85.7%。
- **规则精排**在两个数据集上都能把混合召回拉回 100%（美的：BM25 单路 95.8% → 混合召回 83.3% → 精排后 100%），是最稳的默认配置；BGE 精排在茅台集上略降（事实 92.3%），在美的集上与规则精排持平，作为可选项保留。
- 结论：这个规模下，"把数值计算、引用、拒答做对"比"换更强模型"更重要；混合召回 + 语义精排的价值需要更大规模多文档评测集验证（见 Roadmap）。

## 配置项（`.env` 或环境变量）

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LLM_API_KEY` | 空 | 配置后启用 LLM 生成（未配置则走抽取式）；兼容旧变量 `OPENAI_API_KEY` |
| `LLM_BASE_URL` | DashScope 兼容端点 | OpenAI 兼容端点地址（DashScope / DeepSeek / OpenAI 等）；兼容旧变量 `OPENAI_API_BASE` |
| `LLM_MODEL` | `qwen-plus` | 对话模型名 |
| `LLM_TEMPERATURE` / `LLM_TIMEOUT` | `0.0` / `60` | 采样温度与请求超时（秒） |
| `EMBEDDING_MODEL` | `text-embedding-v3` | api 向量后端使用的 embedding 模型 |
| `EMBEDDING_BACKEND` | `auto` | `auto`（有 Key 走 api，否则 hash）/ `hash` / `bge` / `api` |
| `BGE_EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | 本地语义向量模型（需 `[local]`） |
| `RERANKER` | `rule` | `rule` / `bge` / `none` |
| `BGE_RERANKER_MODEL` | `BAAI/bge-reranker-base` | 本地精排模型（需 `[local]`） |
| `ABSTAIN_MIN_COVERAGE` | `0.35` | 事实类问题的拒答覆盖率阈值 |
| `ABSTAIN_MIN_COVERAGE_NUMERIC` | `0.55` | 数值类问题查表/计算失败后的拒答阈值 |
| `AGENT_MAX_ROUNDS` | `3` | Agent 最多执行几轮工具调用（之后让模型做一次无工具总结；`1` = 单轮） |
| `AGENT_PARALLEL_TOOLS` | `1` | 同轮多个工具调用是否并行执行（`0` 关闭） |
| `TOP_K` / `RRF_K` | `8` / `60` | 召回条数与 RRF 常数 |

## 目录结构

```
FinSage/
├── finsage/
│   ├── config.py / models.py / llm.py      配置（LLMConfig / RetrievalConfig）、数据结构、LLM 客户端（含 usage 统计与 function calling）
│   ├── agent.py        Agentic RAG：LLM 规划 + 多轮/并行工具调用 + LangGraph 状态机（plan ⇄ act → respond）
│   ├── ingestion/      PDF/Markdown 解析、表格结构化（单位识别）、切片
│   ├── numeric/        中文数值解析、同比/占比/差额精确计算
│   ├── retrieval/      BM25、可插拔向量（hash/bge/api）、RRF、可插拔精排（rule/bge/none）
│   ├── citation/       答案数字的单元格级引用溯源
│   ├── graph/          FinSageEngine（查表/计算/拒答/抽取式/LLM 生成 + grounding 校验）与可选 LangGraph 双图
│   └── api.py          FastAPI + SSE
├── scripts/            巨潮语料获取、建索引
├── eval/               示例集 / 真实年报集 / 留出集 + 严格评测脚本 + 消融脚本
├── sample_data/        虚构示例财报
├── tests/              单元测试（核心 + 评测判定/检索配置 + LLM mock 服务端）
└── .env.example / .gitignore / LICENSE
```

## Roadmap / 已知局限

- 多文档、多公司语料下的来源过滤与跨表比较（当前按 chunk 检索，无 metadata filter）。
- 表格按行组切分、文本按标题层级切分（当前整表一个切片，超大表会被稀释）。
- ~~LLM 工具调用（Function Calling）与 LangGraph 状态机编排~~（已实现：`finsage/agent.py`，plan ⇄ act → respond）。
- ~~多轮 Agent 与并行工具调用~~（已实现：工具结果回填再规划，最多 `AGENT_MAX_ROUNDS` 轮；同轮多个 `tool_calls` 线程池并行）。
- 多轮 Agent 的上下文压缩与工具结果缓存（当前每轮把历史 tool 消息原样带上，长对话 token 会线性增长）。
- 真实年报评测扩展到多公司、多年度、多文档场景；表格 bbox 与"单位："就近匹配（当前按整页首个"单位："识别）。
- 可观测性：记录每路召回分数与耗时；API 真 token 级流式输出。

## 免责声明

本项目仅用于技术学习与研究。财报数据请以官方公告为准，问答结果不构成任何投资建议。公开公告版权归各上市公司及披露平台所有，请遵守其使用条款。

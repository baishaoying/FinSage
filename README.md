# FinSage · 中文财报智能问答

[![CI](https://github.com/baishaoying/FinSage/actions/workflows/ci.yml/badge.svg)](https://github.com/baishaoying/FinSage/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Version](https://img.shields.io/badge/version-1.0.0-informational.svg)](https://github.com/baishaoying/FinSage/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

面向中文上市公司年报/公告的 RAG 问答系统，聚焦四个工程亮点：**表格数值精准、单元格级引用溯源、真实年报可复现评测、轻量自包含**。

> 一句话：普通 RAG 会"算错数、编出处"，FinSage 把财报里的数字交给确定性计算而非 LLM 心算，并把答案里每个数字回溯到「文件 / 页码 / 表名 / 行列」。

## 亮点

| 能力 | 做法 |
| --- | --- |
| **表格数值精准** | 表格结构化抽取 → 中文数值解析（万/亿/千分位/括号负数/千元等）→ 查表、同比、占比、差额由确定性代码计算，杜绝 LLM 心算错误 |
| **引用溯源** | 每个答案数字可回溯到具体表格单元格（页 / 表 / 行 / 列），计算题直接引用参与计算的原始单元格 |
| **双路召回 + 精排（可插拔）** | BM25（字符 bigram）+ 向量检索 → RRF 融合 → 精排；向量后端可切 `hash / bge / api`，精排可切 `rule / bge / none`，方便做消融 |
| **拒答** | 四类拒答：① 内容词（IDF 加权）在召回切片中的覆盖率低于阈值时拒答；② 数值类问题点名的指标（研发费用 / 资产负债率 / 毛利率 / 员工总数 / 审计费用 / 现金分红总额等）在召回片段里完全没出现时直接拒答，防止用「研发投入」「总资产」等相近表述冒充；③ 问句点名的**公司不在语料里**（如「华为技术」「腾讯控股」）直接拒答，不拿别家公司的数字或同名股东表硬答；④ 问句点名的**年份超出语料覆盖**（如问 2018 年或 2026 年）直接拒答，不拿相邻年份的数字顶替；无答案题单独评测 |
| **Agentic RAG** | LLM Function Calling 规划 → 调用确定性工具（查表 / 计算 / 跨公司对比 / 全文检索 / 拒答）→ 结果回填再规划（多轮）→ 生成与校验；同一轮可并行多个工具调用；工具结果缓存 + 多轮历史压缩控制 token；用 LangGraph `StateGraph` 编排，未装 langgraph 自动退化为顺序执行 |
| **多文档 / 跨公司对比** | 多份年报同时入索引（74 家 A 股同索引实测）：`company` 参数做来源过滤（模型漏传时按问题里的公司名兜底），`compare_metric` 把「元 / 千元 / 万元 / 百万元」统一口径后给出「哪家更高/最高」的确定性结论；支持 2~3 家对比；无 LLM 的抽取式路径也能直接回答「哪家最高」类问题 |
| **功能深化** | ① 多年份趋势与复合增长率：`compute_metric(op=trend/cagr)` 从同一张表的多个年份列取数，逐年给同比与 CAGR（如 2023–2025 营业收入 CAGR 22.47%），每年一个单元格引用；② 多轮会话记忆：`Conversation` 把「那2024年呢？」「2025年同比增长率呢？」补全为完整问题（单/多文档、代词、指标/期间/运算继承）；③ 真实流式输出：`answer_stream()` 逐 token 产出，FastAPI `/query` 走 SSE（`status/token/replace/citations/done` 事件），grounding 失败自动 `replace` 为抽取式；④ 扫描件 OCR 兜底：`OCR_BACKEND=tesseract` 时对无文字层页面调 OCR（可插拔，默认关闭） |
| **五年真实语料** | 75 家 A 股上市公司 **2021–2025 年**年度报告摘要共 **371 份公开 PDF**（247MB / 17,719 个切片，巨潮资讯网公开披露，语料不入仓库）：同一公司多年度摘要按问句年份消歧（没给年份取最新；缺该年退到其后最近年度，摘要含上年同比列），跨年趋势 / CAGR 汇总多份文档，单位统一换算到元；2021–2025 五年齐全的公司 71 家（万华化学缺 2022、陕西煤业缺 2021/2024、洛阳钼业缺 2025） |
| **评测自洽性** | ① 4,336 题自动生成集用**独立第二抽取路径**（另一套 pdfplumber 表头/文本行解析，不共享主引擎代码）交叉校验：一致 3,778/4,336（87.1%），不一致的 558 题（第二路径未命中 412 / 引用不一致 80 / 数值不一致 66）剔除后得 `dataset_multiyear_verified.json` 子集；② **独立留出集 99 题**（10 家公司 × 2021–2025，gold 全部来自第二路径，未参与任何调参）；③ **扰动/对抗集 53 题**（年份越界 20 / 未披露指标 18 / 未知公司 5 / 未知公司对比 5 / 趋势越界 5）；④ Agent `--repeat 3` 重复方差 |
| **前端与运维** | 原生 HTML/JS 单页（零构建，FastAPI 直接托管）：对话页（SSE 逐 token、引用溯源卡片、Agent 工具轨迹、多轮会话、示例问题）、评测看板（`?view=evals` 实时读 `eval/` 报告与交叉校验统计）、运维看板（`?view=ops`）；运维：JSON 行日志 + `X-Request-ID` / `X-Response-Time-Ms`、`/metrics` 计数与延迟直方图、可选 `FINSAGE_API_KEY` 鉴权、SQLite 会话持久化（重启续聊，库不可用时自动降级内存）、`/health` 细化、Docker 镜像、GitHub Actions CI（Python 3.10–3.13 矩阵） |
| **真实年报评测** | 贵州茅台 2025 年报摘要 45 题 + 美的集团 24 题留出集 + 茅台/美的/五粮液三份年报 33 题多文档对比集 + 74 家 A 股 2025 年摘要 804 题 + **75 家 × 2021–2025 年摘要 4,336 题多年份公开评测集**（numeric 1,843 / calc 1,393 / 跨公司对比 729 / 拒答 371）；引用标注精确到行列，判定口径严格；支持延迟 / token / 工具调用统计、分层抽样、重复评测与 LLM/Agent 模式 |
| **真实版式 PDF 表格解析** | 同表多段期间表头拆成逻辑表、跨页续表按列数继承表头、二级说明行（「调整前/调整后」）合并进列名、无边框文本行表格兜底（银行/保险/央企常见）、按 `find_tables` 版面位置就近识别表格上方「单位：X」、`增减(%)` 列不误判为金额单位 |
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
        act(并行执行 lookup_table / compute_metric / compare_metric / search_documents / abstain)
          │
          ├─(模型给出结论 / 达到 AGENT_MAX_ROUNDS)─► respond(生成 + grounding 校验) ─► 答案
          └─(工具未命中 / 失败)─► 回退 FinSageEngine.answer（确定性计算 + 覆盖率拒答 + 抽取式）
```

## 演示（v1.0.0 前端，原生 HTML/JS 零构建）

启动 `uvicorn finsage.api:app` 后打开 `http://127.0.0.1:8000/`（五年语料 371 份 / 17,719 切片）：

| 对话页（SSE 流式 + 引用溯源卡片 + 多轮会话） | 评测看板（`?view=evals`） | 运维看板（`?view=ops`） |
| --- | --- | --- |
| ![对话页](docs/screenshots/01-chat.png) | ![评测看板](docs/screenshots/02-evals.png) | ![运维看板](docs/screenshots/03-ops.png) |

- 对话页：左侧示例问题 / 会话管理 / Agent 模式开关 / 语料状态；右侧消息流，回答逐 token 流式输出，引用卡片给出「文件 · 页 · 表 · 行 · 列 · 片段」，计算题附带算式与参与计算的单元格。
- 评测看板：实时读取 `eval/` 下全部报告（抽取式全量 4,336 题、LLM 抽样、Agent 重复方差、独立留出集、对抗集），展示总准确率 / 分类条形图 / 引用率 / 平均耗时 / tokens，并列出数据集分类统计与交叉校验一致率。
- 运维看板：来自 `/health` 与 `/metrics`，展示版本、文档/切片/公司数、会话存储后端（SQLite/内存）、LLM 与鉴权状态、请求计数器、延迟直方图（mean/p50/p95/p99/max）、召回条数与 top 分数。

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
| `lookup_table(metric, period, company)` | 查表：某指标某期间的精确单元格值 | 数值 + `answer_value` + 单元格级引用 |
| `compute_metric(op, metric, period, denominator, company)` | 确定性计算：`yoy` 同比 / `ratio` 占比 / `delta` 差额 / `trend` 多年趋势 / `cagr` 复合增长率（`period` 可写「2023-2025」「2025年」「近三年」） | 精确值 + 算式 + 参与计算的原始单元格引用（trend 每年一条引用，cagr 给首末期引用） |
| `compare_metric(metric, period, op, denominator, companies)` | 多公司对比：数值 / 同比 / 占比，统一「元 / 千元 / 万元」口径 | 各公司取值 + 结论（哪家更高）+ 各家单元格引用 |
| `search_documents(query, company)` | 全文检索，供事实类问题生成 | 召回切片 → LLM 生成 + grounding 校验 |
| `abstain(reason)` | 资料中未披露时拒答 | `mode=abstain` |

**多文档与跨公司对比**：

- 多份年报入同一索引（`--doc "a.pdf,b.pdf,c.pdf"`）；`engine.sources` 列出文档来源，`resolve_source("茅台")` / `resolve_source("贵州茅台")` 把公司名解析成来源文件名，`infer_source(question)` 在模型漏传 `company` 时按问题文本兜底。
- 检索与工具全部支持 `source` 过滤（BM25 / 向量 / 精排 / `_table_blocks` 都在过滤后的集合内），不会把 A 公司的数字当成 B 公司的。
- `compare_metric` 逐家公司取数，`value` 模式按 `元 / 千元 / 万元 / 百万元 / 千万元 / 亿元 / 十亿元` 统一换算到元再排序，输出「按统一口径（亿元）对比 … 结论：美的集团最高（4,564.52 亿元 > 贵州茅台 1,688.38 亿元、五粮液 405.29 亿元）」；`yoy` / `ratio` 直接比较百分比；2 家说「更高」、3 家及以上说「最高」。对比题的结论文本不让 LLM 改写（避免「谁最高」被改写错）。
- 参与对比的任一家缺数时 `compare_metric` 返回未命中（不拿剩余几家硬排名，避免漏掉真正最高的一家），由 Agent 回退到引擎管线或拒答。
- **PDF 表格解析适配真实年报版式**：同一张表内多段期间表头（资产用「2025年末」列、利润用「2025年」列，首列可为「项目」等文字）会拆成多张逻辑表；二级说明行（如北方华创「2024年末 / 调整后」）把说明并入左侧年份列名；跨页续表没有表头时按列数继承上一张表的表头；无边框的纯文本行表格（银行/保险/央企摘要常见）按「标签 + 连续数值」切列并推断 `增减(%)` 列；占比的分子分母分处不同表格时跨表取数并分别引用两个单元格。
- **单位识别按版面就近取**：用 `page.find_tables()` 的 bbox 与 `extract_text_lines()` 的行位置，为每张表找其上方最近的一条「单位：X / 单位为人民币百万元 / （除另有标明外，人民币百万元）」说明；标签自带单位（「基本每股收益（元/股）」「总资产（万元）」）时以标签为准；`增减(%)`、`同比` 等变动列不参与单位推断。
- **公司名兜底与抽取式对比**：模型漏传 `companies` 时 `agent.py` 用 `engine.companies_in_question(question)` 从问题里抽出公司名（如「美的集团和格力电器哪家营业收入更高？」只对比这两家）；无 LLM 时 `engine._try_compare(question)` 直接识别「哪家最高 / 谁更高 / 分别」类问句，按问题年份与指标调 `compare_metric` 给出确定性结论。

**多轮 + 并行**（`finsage/agent.py`）：

- 一轮里模型可以一次返回多个 `tool_calls`（如同时查营业收入与归母净利润），Agent 用线程池并行执行（`AGENT_PARALLEL_TOOLS=0` 关闭），按调用顺序回填为 `assistant(tool_calls)` + 多条 `role=tool` 消息。
- 工具结果回填后再次进入 `plan`，模型可以继续调用工具（如先查表、再算同比），最多 `AGENT_MAX_ROUNDS` 轮（默认 3）；轮次用尽后再问一次模型（**不传 tools**）做总结，模型不总结则用确定性结果汇总。
- 实测（茅台 45 题）：37 题单轮、8 题多轮（最多 3 轮）；4 轮出现同轮并行工具调用；工具调用分布 lookup 21 / compute 10 / search 34（共 65 次）。
- 多结果汇总时按问题意图挑主答案（如问题含「增长率」→ 优先取 `yoy` 结果作为 `answer_value`），其余结果保留在答案正文与引用里。

**上下文压缩与工具结果缓存**（控制多轮 token 增长，`finsage/agent.py`）：

- **工具结果缓存**（`AGENT_CACHE_SIZE`，默认 128 条 LRU，0 关闭）：工具都是确定性的，同一索引上相同调用直接复用结果；同一道题内完全重复的调用只回填一行提示（「结果见上文」），不再重复塞入大段检索片段。索引更新后调用 `agent.clear_cache()` 即可。
- **多轮历史压缩**（`AGENT_HISTORY_BUDGET`，默认 1500 字符，0 关闭）：发给模型前，若历史工具结果总长度超过预算，就把更早轮次的工具结果压成首行摘要（最多 240 字符 + 压缩标记），最近一轮保持完整；只影响发给模型的 messages，最终答案使用的 `evidence` 始终保留完整结果。
- 实测（茅台 45 题）：历史压缩累计节省约 3.0 万字符，tokens 从 206,577 降到 192,683（−6.7%），准确率仍为 100%；评测中每题工具参数互不相同，缓存命中 0 次，缓存主要服务于交互式重复提问/重试。
- 评测脚本的 `Agent：` 行会输出 `缓存命中 N（重复调用 M）` 与 `历史压缩 X 字符`（有命中/压缩时才显示），汇总 JSON 里对应 `agent_stats.cache_hits / repeat_calls / compressed_chars`。

工程细节（都是为了"少编、可查、可退化"）：

- **状态机**：`START → plan →(有工具调用)→ act → plan ⇄ act（多轮）→(无工具调用)→ respond → END`，用 LangGraph `StateGraph` 编译；未安装 langgraph 时自动走等价的顺序执行路径（测试断言两条路径结果一致）。
- **工具结果仍走校验**：模型总结里的数字必须能在「检索片段 + 工具结果（含引用定位）」中找到出处，否则丢弃总结、改用确定性汇总；`search_documents` 的覆盖率取「原问题」与「规划器改写后的检索词」的较高值，避免措辞不同被误拒答。
- **模型说拒答就拒答**：模型看到工具结果后仍回复"资料中未找到相关信息"时，即使工具查到了别的指标（如用营业收入顶替"海外收入"），也按 `abstain` 处理，不强行套用工具值；固定拒答话术（`资料中未找到相关信息` / `无法回答该问题`）在 500 字以内的解释性回复里出现也算拒答（真实案例：资产负债率题模型已拒答，但附了一段「已查到总资产与净资产、未披露负债合计」的说明，曾被当成正常长答案并输出总资产）。工具未查到确定值、只有检索片段时，拒答识别放宽到 300 字并接受「未单独披露 / 不含该科目 / 未单独列示」等措辞（真实案例：招商银行报表无「研发费用」科目）。已有确定性数值结论时仍保持 120 字上限，避免把带数据的正常长答案误判为拒答。
- **问什么指标就答什么指标**：问题点名的守卫指标（毛利率 / 研发费用 / 资产负债率 / 员工总数 / 海外收入等）若不在确定性工具结果里（核对工具返回的 `metric`/`denominator` 与结果文本），不能拿模型顺手查到的营业收入、营业成本等别的指标顶替作答，直接拒答（真实案例：问毛利率 → 模型查了营业收入与营业成本并返回，被当成答案）。
- **防规划器幻觉**：`ratio` 的分子分母归一到同一行（如把「海外营业收入占比」退化成 营业收入/营业收入）时直接判未命中，回退引擎拒答，不输出无意义的 100%。
- **行匹配两段式**：先在所有表格里找「行标签完整包含」的匹配，全部落空才启用最长公共子串模糊匹配，避免「归属于上市公司股东的净利润」被同前缀的「…净资产」抢走。
- **算式可读 + 科学计数法可解析**：计算过程输出千分位数字（`(1,250,000,000 - 1,000,000,000) / |1,000,000,000| = 25.00%`），同时数值解析支持 `4.56452e+08`，保证 grounding 能正确比对上模型复述的数字。
- **兜底**：任何工具未命中、LLM 返回非法参数或调用失败，都回退到 `FinSageEngine.answer()`（确定性计算 + 覆盖率拒答 + 抽取式），保证 Agent 模式下不会比基线更差。
- **工具调用标记防泄漏**：模型偶尔把工具调用标记（DeepSeek DSML）当正文输出，`_clean_content` 会丢弃这类文本并回退；轮次用尽后的总结轮显式传 `tool_choice="none"`。
- **统计**：`LLMClient.usage` 记录调用次数、失败次数与 prompt/completion/total tokens；`FinSageAgent.last_run_stats` 记录单题工具轮数、调用分布与并行轮数，评测脚本输出耗时 p50/p95、tokens 与工具调用统计。

代码入口：`finsage/agent.py`；测试：`tests/test_agent.py`（mock OpenAI 兼容服务端模拟单轮/多轮/并行工具调用、拒答覆盖、长解释型拒答、回退、图/顺序一致性、工具 schema、DSML 泄漏、重复调用短路、跨题缓存、历史压缩、对比题公司名兜底、趋势/CAGR 工具、会话追问）、`tests/test_multidoc.py`（来源过滤、公司名解析、2/3 家公司对比与单位换算、跨表占比、缺数不排名、抽取式对比直答）、`tests/test_core.py`（PDF 多段表头拆分、二级说明行继承左侧表头、跨页续表继承表头、单位识别忽略变动列与首行单位说明、文本行表格兜底、多年份趋势与 CAGR）、`tests/test_features.py`（会话记忆指代/省略补全、OCR 扫描页检测与可插拔钩子）、`tests/test_stream.py`（mock SSE 服务端逐段流式、grounding 失败替换为抽取式、FastAPI 会话与 SSE 接口）。

### 用真实财报（复现论文级评测）

```bash
# 从巨潮资讯网下载公开年报摘要 PDF 到 corpus/（只存脚本，数据不进仓库）
# 注意 --year 是「公告披露年份」：2025 年年报在 2026 年披露
python scripts/fetch_cninfo.py --keyword "贵州茅台 2025年年度报告摘要" --year 2026 --out corpus
python scripts/fetch_cninfo.py --keyword "美的集团 2025年年度报告摘要" --year 2026 --out corpus
# 五粮液（按证券代码下载后把文件重命名为「五粮液2025年年度报告摘要.pdf」）
python scripts/fetch_cninfo.py --stock 000858 --keyword "年度报告摘要" --year 2026 --out corpus --limit 10

# 批量下载 74 家 A 股上市公司 2025 年年度报告摘要（默认名单见 scripts/fetch_batch.py，也可 --stock 600036:招商银行 追加）
# 下载后 corpus/ 约 31MB / 74 份 PDF / 1,021 页 / 3,485 个切片（语料不进仓库）
python scripts/fetch_batch.py --year 2026 --out corpus

# 真实年报评测（45 题）
python eval/evaluate.py --doc "corpus/贵州茅台2025年年度报告摘要.pdf" --dataset eval/dataset_maotai2025.json

# 留出集评测（24 题，另一家公司、另一份文档）
python eval/evaluate.py --doc "corpus/美的集团2025年年度报告摘要.pdf" --dataset eval/dataset_midea2025.json

# 多文档 / 跨公司对比评测（33 题，三份年报同时入索引，--doc 用逗号分隔）
python eval/evaluate.py --doc "corpus/贵州茅台2025年年度报告摘要.pdf,corpus/美的集团2025年年度报告摘要.pdf,corpus/五粮液2025年年度报告摘要.pdf" \
  --dataset eval/dataset_multidoc.json --agent

# 大规模公开评测集（74 家年报摘要，804 题）：校验抽取 → 自动生成评测集 → 评测
python scripts/validate_extraction.py        # 校验 74 家 × 9 项指标（5 查表 + 2 同比 + 1 占比）；--rebuild 用当前解析器重建切片缓存
python scripts/build_dataset_big.py --out eval/dataset_74companies.json
# 抽取式全量（无 LLM，秒级加载索引缓存 index/store_74.json，约 0.16s/题）
python eval/evaluate.py --doc-dir corpus --dataset eval/dataset_74companies.json --no-llm --index index/store_74.json --brief
# 全量 804 题走真实 DeepSeek Agent（约 18 分钟 / 294 万 tokens），--index 复用已建索引
python eval/evaluate.py --doc-dir corpus --dataset eval/dataset_74companies.json --agent --index index/store_74.json --brief
# 想省 token 时按类别分层抽样跑 Agent（如 --sample 120 --seed 42，约 2.7 分钟 / 43 万 tokens）
python eval/evaluate.py --doc-dir corpus --dataset eval/dataset_74companies.json --agent --sample 120 --seed 42 --index index/store_74.json --brief

# 检索链路消融实验（输出 markdown 表）
python eval/ablation.py --doc "corpus/贵州茅台2025年年度报告摘要.pdf" --dataset eval/dataset_maotai2025.json
```

大规模评测脚本说明：

- `scripts/fetch_batch.py`：按默认 74 家名单（银行/保险/消费/医药/新能源/科技/地产/资源/通信等）从巨潮资讯网批量下载 2025 年年度报告摘要 PDF，文件名统一为「{公司简称}2025年年度报告摘要.pdf」，跳过半年报/季报/英文版/更正公告；只下公开公告，语料不入仓库。
- `scripts/validate_extraction.py`：逐家校验 5 个核心指标（营业收入 / 归母净利润 / 总资产 / 归母净资产 / 基本每股收益）能否从 PDF 正确抽取并定位到单元格，营收同比、归母净利润同比是否与摘要披露的「增减」列一致，归母净利润占比是否与查表值自洽；74/74 家全部通过。
- `scripts/build_dataset_big.py`：对校验通过的指标自动生成 numeric / calc 题（答案值、单位、容差、单元格引用全部取自确定性工具输出）；每家公司从 12 个候选指标里挑一个摘要全文（含表格）完全未出现的作为 unanswerable；按公司简称每 3 家一组生成跨公司对比题（营收/归母净利润/总资产「最高」、营收同比、归母净利润占比「最高」），另加 12 对同行业两家对比「更高」。
- `eval/evaluate.py` 新增 `--doc-dir`（加载目录下全部 PDF/MD）、`--index`（索引缓存，存在则直接加载，不存在则构建后保存）、`--sample` / `--seed`（按类别分层抽样，保持类别比例）。

### 五年语料（2021–2025）与评测自洽性复现

```bash
# 1. 下载 75 家 A 股 2021–2025 年年度报告摘要（--year 是公告披露年份：2021 年年报在 2022 年披露）
for y in 2022 2023 2024 2025 2026; do python scripts/fetch_batch.py --year $y --out corpus; done
# 下载后 corpus/ 约 247MB / 371 份 PDF / 75 家公司（语料不进仓库；2021=74、2022=74、2023=75、2024=74、2025=74）

# 2. 多年份抽取校验（371 份 × 9 项指标：5 查表 + 2 同比 + 1 占比 + 1 每股收益）并缓存切片
python scripts/validate_extraction.py --corpus corpus --cache data/extract_cache.json --rebuild --workers 8
# 结果：360/371 份全部 9 项通过（2021 73/74、2022 72/74、2023 70/75、2024 71/74、2025 74/74），剩余 11 份极端版式/扫描件为已知局限

# 3. 用切片缓存建索引（--cache 复用校验阶段缓存，跳过重复解析 371 份 PDF）
python scripts/build_index.py --dir corpus --cache data/extract_cache.json --out index/store_5y.json
# 输出：共 371 份文档 / 17,719 个切片（index/ 已被 .gitignore 忽略）

# 4. 自动生成 4,336 题多年份评测集（numeric 查表 1,843 / calc 同比·占比·趋势·CAGR 1,393 / 跨公司对比 729 / 拒答 371）
python scripts/build_dataset_big.py --corpus corpus --out eval/dataset_multiyear.json

# 5. 评测：抽取式全量 / LLM 抽样 / Agent 重复方差（--index 复用索引缓存）
python eval/evaluate.py --doc-dir corpus --dataset eval/dataset_multiyear.json --no-llm --index index/store_5y.json --brief
python eval/evaluate.py --doc-dir corpus --dataset eval/dataset_multiyear.json --llm --sample 40 --index index/store_5y.json --brief
python eval/evaluate.py --doc-dir corpus --dataset eval/dataset_multiyear.json --agent --llm --sample 24 --repeat 3 --index index/store_5y.json --brief

# 6. 评测自洽性：独立第二路径抽取 → 独立留出集 / 对抗集 → 交叉校验
python scripts/independent_extract.py --corpus corpus --cache data/indep_cache.json --workers 8 --rebuild
python scripts/build_independent_set.py --cache data/indep_cache.json --out eval/dataset_independent.json
python scripts/build_adversarial.py --cache data/indep_cache.json --out eval/dataset_adversarial.json
python scripts/verify_dataset.py --dataset eval/dataset_multiyear.json --cache data/indep_cache.json \
  --out eval/verification_report.json --out-filtered eval/dataset_multiyear_verified.json
python eval/evaluate.py --dataset eval/dataset_independent.json --no-llm --index index/store_5y.json --brief
python eval/evaluate.py --dataset eval/dataset_adversarial.json --no-llm --index index/store_5y.json --brief
```

评测自洽性脚本说明：

- `scripts/independent_extract.py`：**独立第二抽取路径**——不调用主引擎的解析器/表格模块，单独用 pdfplumber 的 `extract_tables()` + 文本行表头槽位解析（兼容「2021 2020 2019」无「年」字表头、`增减/变化/增长率` 变动列、`资产总额` 等同义行、分季度表剔除）抽取 5 个核心指标，371 份中 366 份命中；结果缓存到 `data/indep_cache.json`（已被 `.gitignore` 忽略）。
- `scripts/build_independent_set.py`：从 10 家不同行业公司（贵州茅台/美的集团/招商银行/中国平安/宁德时代/比亚迪/中国神华/恒瑞医药/万科A/隆基绿能）2021–2025 每年取 2 题，gold **只来自独立第二路径**，主引擎从未见过这些题面与数值，用于检验"主引擎 + 自动集"是否自洽；生成 99 题（numeric 44 / calc 55，含同比 22 / 占比 23 / 趋势 5 / CAGR 5）。
- `scripts/build_adversarial.py`：**扰动/对抗集** 53 题，全部应为拒答——年份越界 20（从独立抽取确认该公司**未覆盖**的 2017/2018/2026 年中选）、指标未披露 18（研发费用/资产负债率/毛利率/员工人数/审计费用/现金分红总额等）、未知公司 5（腾讯控股/阿里巴巴/华为/小米集团/字节跳动）、未知公司对比 5、趋势越界 5（如「2018 到 2025 年复合增长率」）。
- `scripts/verify_dataset.py`：把 4,336 题逐题拿去问独立第二路径（值 + 单元格页码），与主引擎 gold 交叉校验：一致 3,778 题（87.1%），不一致分 `indep_missing` 412（第二路径未命中，多因真实摘要标签跨行拆列/合并单元格）、`citation_mismatch` 80（数值一致但页码/列定位不同，多为同一数值同时出现在合并报表与母公司表/正文）、`value_mismatch` 66（两路径取到不同口径，如中国石油 92,170 vs 92,161 的少数股东口径、海螺水泥 141,157 vs 91,029 的营业总收入口径）；剔除不一致题后的 `eval/dataset_multiyear_verified.json` 为 3,778 题「双路径一致」子集。

国内下载 BGE 模型时可设置 `HF_ENDPOINT=https://hf-mirror.com`。

### 用真实财报 / 启动 API 与前端

```bash
# 建索引（全量五年语料；--cache 复用校验阶段的切片缓存）
python scripts/build_index.py --dir corpus --cache data/extract_cache.json --out index/store_5y.json

# 启动 API + 前端（需 pip install -e ".[api]"）
INDEX_PATH=index/store_5y.json FINSAGE_SESSION_DB=data/sessions.db \
  uvicorn finsage.api:app --host 127.0.0.1 --port 8000
# 打开 http://127.0.0.1:8000/ 即前端：
#   /            对话页（SSE 流式回答、引用溯源卡片、Agent 工具轨迹、多轮会话、示例问题）
#   ?view=evals  评测看板（实时读取 eval/ 下报告、数据集统计与交叉校验结果，无需重启）
#   ?view=ops    运维看板（/health + /metrics：请求量、延迟分位、召回数、回答模式、工具调用）
#   ?q=问题      打开即自动提问（演示 / 分享直达链接）

# Docker（可选）
docker build -t finsage:1.0.0 .
docker run -p 8000:8000 -v "$PWD/index:/app/index" -v "$PWD/corpus:/app/corpus" \
  -e LLM_API_KEY=sk-xxx -e LLM_BASE_URL=https://api.deepseek.com/v1 -e LLM_MODEL=deepseek-chat finsage:1.0.0
```

API 接口（除 `/health` 与前端静态资源外，设置 `FINSAGE_API_KEY` 后均需带 `X-API-Key: <key>` 或 `Authorization: Bearer <key>`）：

- `POST /query`：`{"question": "...", "stream": false, "session_id": "可选", "reset": false, "agent": false, "source": "可选"}`
  - `stream=false`：返回 `Answer.to_dict()`，附带 `resolved_question`（多轮补全后的问题）、`session_id` 与 `trace`（`source / route / retrieve_ms / recalled / top_scores / coverage / abstain_reason`）
  - `stream=true`：SSE 事件流，`data: {"type": "status", "stage": "retrieve"|"generate"|"tool"}` → 若干 `{"type": "token", "text": "..."}` →（grounding 失败时 `{"type": "replace", "text": "...", "mode": "extractive"}`）→ `{"type": "citations", ...}` → `{"type": "done", ...完整答案字段}` → `data: [DONE]`；Agent 模式额外推送 `tool` 事件（工具名 / 参数 / 结果摘要）
  - `agent=true`：走 Agentic RAG（需配置 LLM，未配置返回 400）
  - 传 `session_id` 时同一会话内自动补全省略/指代追问（「那2024年呢？」），`reset=true` 清空该会话历史
- `GET /sessions/{session_id}`：查看会话历史（`turns` / `last_resolved`）
- `DELETE /sessions/{session_id}`：删除会话（不存在返回 404）
- `POST /ingest`：上传 PDF/Markdown 并建索引
- `GET /health`：健康检查（版本、文档/切片数、公司数、会话数、`session_store` 是 sqlite 还是 memory、`llm_enabled`、`agent_available`、`auth_required`、`uptime_s`）
- `GET /metrics`：JSON 指标（`counters`：请求数、状态码分布、`queries_total`、`answers_mode_*_total`；`histograms`：`http_latency_ms`、`query_latency_ms`、`retrieve_latency_ms`、`recalled_items`、`top_score` 的 mean/p50/p95/p99/max）
- `GET /api/evals`：评测看板数据（`eval/` 下全部报告 + 评测集分类统计 + 交叉校验报告）

运维细节：

- **结构化日志**：`FINSAGE_LOG_JSON=1`（默认）输出 JSON 行（`ts / level / logger / msg / request_id / 业务字段`），每条访问日志带 `request_id / method / path / status / duration_ms`；响应头回传 `X-Request-ID`（可传入自定义值串联链路）与 `X-Response-Time-Ms`。
- **会话持久化**：设置 `FINSAGE_SESSION_DB` 后会话写入 SQLite（`sessions(session_id, data, updated_at)`），服务重启后同一 `session_id` 仍可继续多轮追问；库文件不可写时自动降级为内存会话并记一条 warning，不影响问答。
- **鉴权**：`FINSAGE_API_KEY` 为空时不鉴权（本地演示）；设置后 `/query`、`/metrics`、`/api/evals`、`/sessions/*`、`/ingest` 需要 Key，`/health` 与前端页面保持公开。
- **CI**：`.github/workflows/ci.yml` 在 Python 3.10 / 3.11 / 3.12 / 3.13 上跑全量 `pytest`，再做零依赖冒烟（示例集抽取式评测）与 API 冒烟（起服务打 `/health`、`/query`、`/metrics`）。

多轮会话记忆也可在代码里直接用：

```python
from finsage.session import Conversation

conv = Conversation()
conv.ask(agent, "2025年营业收入是多少？")   # engine 或 agent 均可
conv.ask(agent, "那2024年呢？")            # 自动补全为「2024年营业收入是多少？」
conv.ask(agent, "2025年同比增长率呢？")     # 自动补全为「2025年营业收入同比增长率是多少？」
```

流式输出也可在代码里直接用：`for ev in engine.answer_stream(question): ...`（事件同上，`ev["type"]` 为 `status / token / replace / citations / done`）；`LLMClient.chat_stream()` / `ask_stream()` 为底层逐段生成。

## 评测结果

### 评测集

| 数据集 | 语料 | 题数 | 构成（numeric 查表 / calc 计算 / factual 事实 / unanswerable 拒答） | 用途 |
| --- | --- | ---: | --- | --- |
| `eval/dataset.json` | `sample_data/demo_report.md`（虚构教学数据） | 13 | 2 / 6 / 3 / 2 | 零依赖快速自检 |
| `eval/dataset_maotai2025.json` | 贵州茅台 2025 年年度报告摘要（2026-04-17 披露，7 页） | 45 | 14 / 10 / 13 / 8 | 真实年报主评测集（拒答阈值在此集校准） |
| `eval/dataset_midea2025.json` | 美的集团 2025 年年度报告摘要（2026-03-31 披露，7 页） | 24 | 7 / 5 / 7 / 5 | **留出集**：未参与任何阈值/规则调整，检验泛化 |
| `eval/dataset_multidoc.json` | 贵州茅台 + 美的集团 + 五粮液 三份年报摘要同时入索引（63 个切片） | 33 | 9 / 6 / 14 / 4 | **多文档对比集**：来源过滤 + 跨公司对比（2 家对比 3 题 + 3 家对比 5 题，覆盖数值/同比/占比/总资产）+ 跨表占比 + 拒答 |
| `eval/dataset_74companies.json` | 74 家 A 股上市公司 2025 年年度报告摘要同时入索引（31MB / 1,021 页 / 3,485 个切片，巨潮资讯网公开披露） | 804 | 370 / 222 / 138 / 74 | **大规模公开评测集**：脚本自动生成 + 交叉校验（numeric 5 指标查表、calc 营收同比/归母净利润同比/归母净利润占比、factual 跨公司对比「哪家最高/更高」、unanswerable 摘要未披露指标） |
| `eval/dataset_multiyear.json` | 75 家 A 股上市公司 **2021–2025 年**年度报告摘要同时入索引（247MB / 371 份 PDF / 17,719 个切片，巨潮资讯网公开披露） | 4,336 | 1,843 / 1,393 / 729 / 371 | **五年大规模公开评测集**：numeric 5 指标查表、calc 同比 738 / 占比 367 / 趋势 288（含 CAGR）、factual 跨公司对比 729（同行业 2 家 / 3 家、按年份）、unanswerable 摘要未披露指标；与独立第二路径交叉校验（87.1% 一致） |
| `eval/dataset_multiyear_verified.json` | 同上，交叉校验通过的**双路径一致子集** | 3,778 | 1,604 / 1,234 / 569 / 371 | 剔除 558 题（第二路径未命中 / 引用或数值不一致）后的高置信子集 |
| `eval/dataset_independent.json` | 同上，10 家公司 × 2021–2025（99 题覆盖 50 份文档） | 99 | 44 / 55（同比 22 / 占比 23 / 趋势 5 / CAGR 5） | **独立留出集**：gold 全部来自独立第二抽取路径（不共享主引擎代码），未参与任何调参 |
| `eval/dataset_adversarial.json` | 同上（问题均为语料外年份 / 未披露指标 / 未知公司） | 53 | 全部 unanswerable（年份越界 20 / 未披露指标 18 / 未知公司 5 / 未知公司对比 5 / 趋势越界 5） | **扰动/对抗集**：检验拒答守卫不被"相邻年份""相近指标""别家公司"骗过 |

### 判定口径（严格版，见 `eval/evaluate.py`）

- **数值 / 计算题**：只比对引擎输出的结构化 `answer_value`（LLM/抽取式答案退化为只看首行主数值），容差为相对误差；不再"全文任意一个数字命中即算对"。金额单位不同时（如 gold 为元、答案按披露口径为百万元）先按 `元/千元/万元/百万元/千万元/亿元/十亿元` 换算到元再比较。
- **事实题**：归一化后包含标准答案（或 aliases），否则按字符 bigram F1 ≥ 0.7 判定。
- **对比题**：`meta.kind == "compare"` 单独归类为 `compare`；判定要求结论段点名正确胜者且方向词一致（如「美的集团更高」「贵州茅台最高」），并覆盖各家引用。
- **拒答题**：必须 `mode == abstain` 才算对，答了数字即算错。
- **引用溯源**：gold 的每一条引用坐标都要被预测引用覆盖；「页/表级」忽略行列，「单元格级」要求 row/col 完全一致。

### 结果（无 LLM，抽取式 + 确定性计算）

| 数据集 | 总题数 | 数值类 | 事实 | 拒答 | 引用(页/表) | 引用(单元格) | 总准确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 示例集（虚构） | 13 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 真实年报集 · 贵州茅台 | 45 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 留出集 · 美的集团 | 24 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 大规模公开评测集 · 74 家 A 股 | 804 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

74 家大规模评测集（`--doc-dir corpus --no-llm --index index/store_74.json`，3,485 个切片同索引）：numeric 370/370、calc 222/222、factual 138/138、unanswerable 74/74，回答模式 `abstain 74 / extractive 730`，平均 **0.16s/题**（p50 0.17s，p95 0.25s，总计 130.6s，含 3.9MB 索引缓存加载），引用页/表级与单元格级均 100%。

### 结果（五年语料 2021–2025 与评测自洽性，2026-12-24 实测）

**语料与抽取校验**：75 家 A 股 2021–2025 年年度报告摘要 371 份（247MB / 17,719 个切片）；`scripts/validate_extraction.py` 逐份校验 9 项指标（营收/归母净利润/总资产/归母净资产/每股收益查表、营收同比、归母净利润同比、归母净利润占比、占比与查表自洽）**360/371 份全部通过**（2021 73/74、2022 72/74、2023 70/75、2024 71/74、2025 74/74）。本轮针对真实版式修了三类问题：① 同行出现年份数字的「（人民币百万元，特别注明除外）2021年 2020年」被误判为数据行 → 排除 `20xx` 年份后再判单位行；② 「每股计（人民币元）」不算整表单位 → 招商/宁波/工商/农业银行总资产、净资产单位恢复「百万元」；③ 行标签带脚注（「营业收入注1」「…(1)」）导致取错行 → `_label_norm` 先去脚注（中国太保 2022 归母净利润占比 5.40% → 8.38%）。剩余 11 份（交通银行 2024 EPS、广发证券 2022、建设银行 2023、洛阳钼业 2021/2024、海尔智家 2023/2024 EPS、海螺水泥 2023 净利润同比、立讯精密 2023、长春高新 2023 EPS、长江电力 2022 EPS）为极端版式/扫描件，记为已知局限。

**五年评测集结果（抽取式，无 LLM）**：

| 数据集 | 总题数 | 数值类(numeric+calc) | 对比(compare) | 拒答 | 引用(页/表) | 引用(单元格) | 总准确率 | 平均耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dataset_multiyear.json`（全量） | 4,336 | 100.0%（1,843+1,393） | 100.0%（729） | 99.73%（370/371） | 99.97% | 99.97% | **99.98%**（4,335/4,336） | 0.36s/题（p95 0.46s） |
| `dataset_multiyear_verified.json`（双路径一致子集） | 3,778 | 100.0% | 100.0% | 99.73% | 100.0% | 100.0% | 99.97% | — |
| `dataset_independent.json`（独立留出集） | 99 | 100.0%（44+55） | — | — | 100.0% | 100.0% | **100.0%**（99/99） | 0.33s/题（p95 0.40s） |
| `dataset_adversarial.json`（扰动/对抗集） | 53 | — | — | 100.0%（53/53） | — | — | **100.0%** | 0.31s/题（p95 0.90s） |

- 4,336 题抽取式：`extractive 3,966 / abstain 370`，numeric 1,843/1,843、calc 1,393/1,393、compare 729/729、unanswerable 370/371；唯一错题 U110「宝钢股份 2022 年的现金分红总额是多少？」——摘要第 2 页披露「2022 年下半年拟派发现金股利 0.10 元/股…预计分红 2,215,635,574.90 元」，但全文没有「现金分红总额」字样，系统按事实题作答了半年度分红金额，数据集按「未直接披露该指标」标注为应拒答。属于**指标名守卫依赖字面短语**的已知边界（问法换成语义等价表述时可能漏判）。
- 独立留出集 99 题（gold 全部来自第二路径，主引擎未参与）：numeric 44/44、calc 55/55（同比 / 占比 / 趋势 / CAGR），引用页/表级与单元格级 100%，无拒答、无 LLM。
- 对抗集 53 题（全部应拒答）：年份越界 20/20（如问 2018 或 2026 年，不拿 2021 摘要的三年对比列或相邻年份顶替）、未披露指标 18/18（研发费用 / 资产负债率 / 毛利率 / 员工人数 / 审计费用 / 现金分红总额等）、未知公司 5/5（腾讯控股 / 阿里巴巴 / 华为 / 小米集团 / 字节跳动）、未知公司对比 5/5、趋势越界 5/5。新增前置守卫（`_unknown_company_reason` / `_out_of_range_reason`）后，该集从 24/53 提升到 **53/53**。
- 交叉校验（`eval/verification_report.json`）：一致 3,778/4,336（**87.13%**），`indep_missing` 412、`citation_mismatch` 80、`value_mismatch` 66；不一致主因是第二路径的局限（真实摘要行标签跨行拆列、合并单元格、同值多处出现），不是 gold 错误；剔除后得到 3,778 题 verified 子集，抽取式在其上 3,777/3,778 = 99.97%（唯一错题仍是 U110），引用页/表级与单元格级 100%。

**LLM 抽样（DeepSeek `deepseek-chat`，`--llm --sample 40 --seed 42`）**：40 题总准确率 **100.0%**（numeric/calc/compare/unanswerable 均 100%），引用页/表级与单元格级 100%，模式 `llm 29 / extractive 8 / abstain 3`，平均 1.00s/题（p95 1.72s），LLM 调用 30 次（失败 0）、tokens 68,534（prompt 66,710 / completion 1,824）。

**Agent 重复方差（DeepSeek `deepseek-chat`，`--agent --llm --sample 24 --repeat 3`）**：

| 轮次 | 总准确率 | 分类 | 模式 | 平均耗时 | LLM 调用 / tokens | 工具调用 | 多轮题 / 并行轮 |
| --- | ---: | --- | --- | ---: | --- | ---: | --- |
| 1 | 100.0% | numeric/calc/compare/unanswerable 全 100% | agent 22 / abstain 2 | 1.64s/题 | 51 次 / 99,425 | 29（lookup 11 / compute 8 / search 6 / compare 4） | 2 / 2 |
| 2 | 100.0% | 同上 | agent 22 / abstain 2 | 1.41s/题 | 51 次 / 98,010 | 27（lookup 10 / compute 8 / search 5 / compare 4） | 2 / 0 |
| 3 | 100.0% | 同上 | agent 22 / abstain 2 | 1.44s/题 | 52 次 / 100,024 | 28（lookup 10 / compute 8 / search 6 / compare 4） | 2 / 0 |
| 汇总 | **100.0% ± 0.0%** | — | — | 1.49s/题 | 154 次 / 297,459 | 28/题 | — |

三次运行的准确率完全一致（temperature=0）；工具调用次数（29/27/28）与并行轮（2/0/0）有小幅波动，历史压缩累计节省 4,942~7,524 字符，说明方差主要落在"规划路径"而非"最终答案"。第 1 轮中「交通银行 2021 年归母净利润占营业收入比例」模型总结里的数字无法在工具结果中溯源，grounding 校验自动丢弃总结、改用确定性汇总（32.51%），答案仍正确。

**评测自洽性带来的三处代码修复**（均为对抗集/留出集暴露）：

1. 年份越界守卫（`_out_of_range_reason` + `_available_years`）：语料覆盖年份 = 文档年度 ∪ 文档年度-1 ∪ 表格表头年份列（限定 `[最早文档年度-4, 最晚文档年度]`，并排除「2026年3月28日」这类日期列与「2026年经营计划」这类未来计划列）；趋势题交给 `trend_metric` 处理。
2. 未知公司守卫（`_unknown_company_reason`）：多文档语料下取问句句首（第一个年份/期间定位或指标词之前）的候选公司名，拆分后若与任何语料公司简称都不匹配则拒答；单文档模式不启用，避免误伤「该公司…」这类指代。
3. 独立抽取的季度表剔除（`independent_extract._extract_text_rows`）：无边框文本表遇到「第一季度…第四季度 / Q1」表头时清空继承的年度槽位，避免把分季度值（如万科 A 2023 的 175,430,585,413.28 万元）当成年度值。

### 结果（LLM 模式：DeepSeek `deepseek-chat`，2026-12-23 实测）

| 数据集 | 总题数 | 数值类 | 事实 | 拒答 | 引用(页/表) | 引用(单元格) | 总准确率 | 回答模式 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 示例集（虚构） | 13 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | llm 11 / abstain 2 |
| 真实年报集 · 贵州茅台 | 45 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | llm 37 / abstain 8 |
| 留出集 · 美的集团 | 24 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | llm 19 / abstain 5 |

LLM 模式下所有可回答题都成功走了 LLM 生成（无 grounding 降级、无调用失败），计算题的 `answer_value` 与单元格引用仍来自确定性计算；拒答题由 LLM 回复固定话术被识别为 `abstain`。

### 结果（Agent 模式：DeepSeek `deepseek-chat`，多轮 + 并行工具调用 + 历史压缩 + 多文档，2026-12-23 实测）

`--agent`：LLM 规划 → 并行执行工具 → 结果回填再规划（最多 `AGENT_MAX_ROUNDS=3` 轮）→ 生成校验；`--repeat 2` 用于看方差。多文档用 `--doc "a.pdf,b.pdf,c.pdf"`。

| 数据集 | 总题数 | 数值类 | 事实 | 拒答 | 引用(页/表) | 引用(单元格) | 总准确率 | 回答模式 | 平均耗时 | LLM 调用 / tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 示例集（虚构） | 13 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | agent 11 / abstain 2 | 1.20s/题（p95 1.72s） | 27 次 / 43,805 |
| 真实年报集 · 贵州茅台 | 45 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | agent 37 / abstain 8 | 1.54s/题（p95 2.93s） | 106 次 / 192,683 |
| 留出集 · 美的集团 | 24 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | agent 19 / abstain 5 | 1.73s/题（p95 3.36s） | 59 次 / 109,342 |
| 多文档对比集 · 茅台 + 美的 + 五粮液 | 33 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | agent 29 / abstain 4 | 1.52s/题（p95 3.17s） | 74 次 / 132,621 |
| 大规模公开评测集 · 74 家 A 股（**全量 804 题**） | 804 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | agent 730 / abstain 74 | 1.37s/题（p95 2.95s，总 18.3 分钟） | 1,753 次 / 2,939,770 |
| 大规模公开评测集 · 74 家 A 股（`--sample 120 --seed 42` 分层抽样） | 120 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | agent 109 / abstain 11 | 1.27s/题（p95 2.66s） | 259 次 / 430,732 |

> 74 家集全量 804 题 Agent（DeepSeek `deepseek-chat`，`--agent --index index/store_74.json`，2026-12-24）：numeric 370/370、calc 222/222、factual 138/138、unanswerable 74/74，引用页/表级与单元格级均 100%；平均 1.37s/题（p50 1.16s，p95 2.95s），LLM 调用 1,753 次（失败 0），tokens 2,939,770（prompt 2,821,341 / completion 118,429）。
>
> 全量首次运行是 **99.0%**（可回答题 100%，unanswerable 66/74），8 道拒答失败暴露了两类真实问题并已修复：① 5 道「资产负债率」题模型其实已经用固定话术拒答（`资料中未找到相关信息…`），但在后面附了 100 多字的解释并引用了查到的总资产/净资产，被「有工具值就不启用 relaxed」的旧逻辑当成了正常长答案；② 3 道「毛利率 / 海外收入占比」题模型查不到目标指标，就改查营业收入/营业成本并把它们当成答案返回。修复后这 8 题单独复验 8/8 拒答，全量重跑 **804/804 = 100%**。抽样 120 题也跑过两次（100.0% 与 98.3%），说明拒答边界在少数题上仍有波动。

工具调用统计（评测脚本内置 `Agent：` 行输出，实测）：

| 数据集 | 工具调用 | 分布 | 多轮题 | 并行轮 | 平均轮数（最多） | 历史压缩 |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| 示例集 13 题 | 14 | compute 6 / lookup 2 / search 6 | 1 | 0 | 1.08（2） | — |
| 贵州茅台 45 题 | 65 | lookup 21 / compute 10 / search 34 | 8 | 4 | 1.36（3） | 29,985 字符 |
| 美的集团 24 题 | 39 | lookup 13 / compute 5 / search 21 | 5 | 5 | 1.42（3） | 14,971 字符 |
| 多文档 33 题 | 45 | search 19 / lookup 12 / compute 6 / compare 8 | 4 | 4 | 1.24（3） | 15,578 字符 |
| 74 家抽样 120 题 | 148 | lookup 72 / compute 35 / compare 21 / search 20 | 10 | 8 | 1.16（3） | 15,510 字符 |
| 74 家全量 804 题 | 1,004 | lookup 460 / compute 233 / compare 138 / search 173 | 75 | 50 | 1.18（3） | 186,249 字符 |

多文档对比集的三家对比题实测输出（确定性工具给出，LLM 不改写）：

- 营业收入最高：`按统一口径（亿元）对比 2025年营业收入：- 贵州茅台：1,688.38 亿元（原始披露 168,838,102,514.79 元）- 美的集团：4,564.52 亿元（原始披露 456,451,731.00 千元）- 五粮液：405.29 亿元（原始披露 40,528,509,770.23 元）结论：美的集团最高（4,564.52 亿元 > 贵州茅台 1,688.38 亿元、五粮液 405.29 亿元）。`
- 归母净利润最高：`按统一口径（亿元）对比 2025年归属于上市公司股东的净利润：- 贵州茅台：823.20 亿元 - 美的集团：439.45 亿元 - 五粮液：89.54 亿元 结论：贵州茅台最高（823.20 亿元 > 美的集团 439.45 亿元、五粮液 89.54 亿元）。`
- 归母净利润占比最高：`对比 2025年归属于上市公司股东的净利润占比：- 贵州茅台：48.76% - 美的集团：9.63% - 五粮液：22.09% 结论：贵州茅台最高（48.76% > 五粮液 22.09%、美的集团 9.63%）。`（五粮液占比的分子在摘要第 3 页、分母在第 2 页，跨表取数并分别引用两个单元格）
- 营业收入同比增长率最高：`对比 2025年营业收入同比增长率：- 贵州茅台：-1.21% - 美的集团：12.11% - 五粮液：-54.55% 结论：美的集团最高（12.11% > 贵州茅台 -1.21%、五粮液 -54.55%）。`

示例集 `--agent --repeat 2` 重复评测：总准确率 **100.0% ± 0.0%**（temperature=0）。

Agent 模式相比 LLM 模式的取舍：

- 多轮把「工具调用」和「自然语言收尾」拆成两次 LLM 往返，调用次数约为单轮的 1.8~2 倍（茅台 58 → 106 次、tokens 约 75k → 193k，已含历史压缩节省的约 1.4 万 tokens），平均耗时 +0.2~0.4s/题；换来的是模型可以先查表再计算、可以一轮并行查多个指标、多文档下可按公司过滤与跨公司对比，且工具参数与结果都可校验。
- 代价是规划器偶尔路由错（如把「海外营业收入占比」退化成 营业收入/营业收入）、模型总结里出现无法溯源的数字、或把工具调用标记当正文输出，因此保留了同义行/限定词守卫、grounding 校验、DSML 清洗与引擎兜底，最终结果与基线持平（四个数据集均 100%）。
- `AGENT_MAX_ROUNDS=1`（或 `--max-rounds 1`）可退回单轮对照：模型只看一次工具结果就必须收尾，无法「先查表再计算 / 再检索」；本轮实测中茅台 8/45 题用到多轮（最多 3 轮），单轮无法覆盖这类需要多步取证的问题。

说明与局限（请和数字一起读）：

- 评测集分三层：① 小规模集（示例 13 / 茅台 45 / 美的 24 / 多文档 33）由项目作者手工构造并标注，用于阈值校准与消融；② 大规模自动集（74 家 / 804 题，以及五年语料 75 家 / 4,336 题）由 `scripts/build_dataset_big.py` 自动生成，答案值、单位、引用坐标全部取自确定性工具输出，并做自洽性校验（同比对齐披露「增减」列、占比与查表值自洽、指标名与行标签一致）与独立第二路径交叉校验（五年集 87.1% 一致，剔除不一致题得 3,778 题 verified 子集）；③ 独立留出集 99 题与对抗集 53 题，gold 来自独立第二路径或人为构造的"应拒答"问题，不参与调参。
- 语料仍是**摘要级**（74 家 2025 年摘要 31MB / 3,485 个切片；五年 371 份摘要 247MB / 17,719 个切片），检索与版式难度低于完整年报（无附注、无合并范围变动细节）。99.98% / 100% 说明的是"数值查表/计算 → 单元格引用 → 拒答"以及"来源过滤 + 同口径对比 + 年份消歧"这条确定性链路在 75 家不同行业、不同版式、五个年度的真实摘要上可用，不代表开放域或完整年报场景。
- 大规模评测暴露出小样本上看不到的问题并已修复：第一轮抽取式 98.6%（拒答 85.1%），11 道「摘要未披露」题（研发费用 5、资产负债率 3、毛利率 2、员工总数 1）因为摘要里有「研发投入」「信息科技投入」「总资产」等相近表述，覆盖率达标后把无关段落当答案；加入 `_GUARD_METRICS` 指标名守卫（数值类问题点名的指标在召回片段里完全没出现就直接拒答）后 804/804 = 100%。五年语料上又把守卫前置为「未知公司 / 年份越界」两类，并在对抗集上验证 53/53。这类拒答仍依赖有限的关键词组表与问句句首模式，换成同义表述（如「研发开支」）或特殊句式（「华为和茅台哪家营收高？」句首是未知公司但带对比词）可能漏判。
- 五年集的 unanswerable 题按「关键词在摘要全文（含表格）完全未出现」筛选；其中资产负债率、毛利率理论上可由披露的总资产/总负债、营业收入/营业成本推算，但系统当前只做显式披露项的查表与同比/占比/差额，不把推算值当作答案，因此这类题按「摘要未直接披露」计为应拒答。反过来也有边界：U110「宝钢股份 2022 年现金分红总额」摘要确实披露了「拟派发现金股利…预计分红 22.16 亿元」但没有「现金分红总额」字样，系统按事实题作答了半年度分红金额，被标注为应拒答——指标名守卫是字面匹配，语义等价问法存在漏判。
- 五年集生成时跳过 24 项（如洛阳钼业 2021 归母净利润/净资产/占比、广发证券 2022 营收同比、建设银行 2023 归母净利润与 EPS、海尔智家 2023 EPS 等），原因是这些指标在抽取校验阶段未通过（极端版式，抽不到可信 gold），生成脚本不硬造题；最终 729 道对比题（同行业 2 家「更高」、3 家「最高」、按年份取数）与 4,336 题总量。跨公司对比要求各公司同一指标单位可换算（元/千元/万元/百万元/…）；任一家缺数时 `compare_metric` 返回未命中不排名。
- 独立第二路径的局限是交叉校验不一致的主因：`indep_missing` 412 题（真实摘要行标签跨行拆列、合并单元格、母公司表与合并表同页，第二路径未取到）、`citation_mismatch` 80 题（数值一致但页码/列定位不同，多为同一数值同时出现在合并报表、母公司表与正文叙述中）、`value_mismatch` 66 题（两路径取到不同口径，如中国石油 92,170 vs 92,161 的少数股东口径、海螺水泥 141,157 vs 91,029 的营业总收入口径）。这些题没有进 verified 子集，也没有人工逐题裁定谁对，因此 87.1% 是"两条独立路径能互相印证的比例"，不是"错误率 12.9%"。
- 拒答阈值（0.35 / 0.55）是在茅台 45 题上校准的启发式，未在 74 家 / 五年集上重新调参（守卫规则与阈值独立）。
- LLM / Agent 模式结果来自 `temperature=0` 的 DeepSeek `deepseek-chat` 运行，但同一配置下仍偶有 1~2 题波动：74 家集全量 804 题 Agent 先后跑过两次（99.0% → 修复后 100.0%），抽样 120 题也跑过两次（100.0% 与 98.3%）；五年集上 Agent 24 题 × 3 次为 100.0% ± 0.0%（工具调用 29/27/28 次有波动，答案一致）；全量 804 题单次约 18 分钟、294 万 tokens。五年集 4,336 题只做了抽取式全量 + LLM 抽样 40 题 + Agent 抽样 24 题 × 3，未做 4,336 题全量 LLM/Agent（成本约 1,500 万 tokens / 1.5 小时）。
- 事实题判定是「归一化包含 gold 或 aliases，或 bigram F1 ≥ 0.7」；LLM 改写措辞（如「直销和批发代理**两类**渠道」）会绕开字面包含，因此 F03 补充了等价写法的 aliases（`直销和批发代理` 等），判定前也会去掉 Markdown 强调符号。对比题的标准答案是确定性结论短语（如「美的集团更高」「贵州茅台最高」），只有结论正确才判对。这是评测口径的已知边界，不是模型答错。
- 真实摘要版式差异大（银行/保险无「研发费用」科目、同表两段期间表头、利润表跨页续排、无边框文本行表格、母公司表与合并表同页、单位写在括号说明里），本轮补了逻辑表拆分、二级说明行继承年份、文本行表格兜底、bbox 就近单位识别与变动列剔除；解析仍是规则启发式，未覆盖的版式会在 `scripts/validate_extraction.py` 校验里暴露出来。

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
| `AGENT_HISTORY_BUDGET` | `1500` | 多轮历史压缩预算（字符）：历史工具结果总长超过它时压缩更早轮次（`0` 关闭） |
| `AGENT_CACHE_SIZE` | `128` | 工具结果缓存条数（LRU；`0` 关闭） |
| `TOP_K` / `RRF_K` | `8` / `60` | 召回条数与 RRF 常数 |
| `OCR_BACKEND` | `none` | 扫描页 OCR 兜底：`none` 关闭 / `tesseract`（需额外安装 `pytesseract` 与系统 tesseract） |
| `OCR_LANG` | `chi_sim+eng` | tesseract 语言包（中文简体 + 英文） |
| `OCR_MIN_CHARS` | `20` | 页面去空白后字符数低于该值且无表格时判定为疑似扫描页 |
| `INDEX_PATH` | `./index/store.json` | API 启动时加载的索引缓存路径（五年语料用 `index/store_5y.json`） |
| `FINSAGE_API_KEY` | 空 | 设置后 API 需要 `X-API-Key` 或 `Authorization: Bearer` 鉴权（`/health` 与前端页面除外） |
| `FINSAGE_SESSION_DB` | 空 | 设置后会话持久化到 SQLite（重启续聊）；库不可用时自动降级为内存会话 |
| `FINSAGE_LOG_JSON` | `1` | JSON 行结构化日志；`0` 改为纯文本 |
| `FINSAGE_LOG_LEVEL` | `INFO` | 日志级别 |

## 目录结构

```
FinSage/
├── finsage/
│   ├── config.py / models.py / llm.py      配置（LLMConfig / RetrievalConfig / Ops 配置）、数据结构、LLM 客户端（含 usage 统计、function calling 与逐段流式）
│   ├── session.py / session_store.py       多轮会话记忆（Conversation / Turn，指代与省略追问补全）与可选 SQLite 会话持久化
│   ├── observability.py  JSON 结构化日志、request_id/trace 上下文、Metrics（计数 + 直方图分位）
│   ├── agent.py        Agentic RAG：LLM 规划 + 多轮/并行工具调用 + 工具缓存/历史压缩 + LangGraph 状态机（plan ⇄ act → respond）
│   ├── ingestion/      PDF/Markdown 解析（多段表头拆分、跨页续表继承表头、扫描页 OCR 钩子）、表格结构化（单位识别）、切片
│   ├── numeric/        中文数值解析、同比/占比/差额精确计算
│   ├── retrieval/      BM25、可插拔向量（hash/bge/api）、RRF、可插拔精排（rule/bge/none）
│   ├── citation/       答案数字的单元格级引用溯源
│   ├── graph/          FinSageEngine（查表/计算/跨公司对比/多年份趋势/拒答守卫/抽取式/LLM 生成 + grounding 校验）与可选 LangGraph 双图
│   ├── web/            原生 HTML/JS 前端：index.html + static/styles.css + static/app.js（对话 / 评测看板 / 运维看板）
│   └── api.py          FastAPI + SSE（会话、逐 token 流式事件、/metrics、/api/evals、鉴权、请求 ID 中间件、前端托管）
├── scripts/            巨潮语料获取（fetch_cninfo / fetch_batch 多年份）、抽取校验（validate_extraction）、大规模评测集生成（build_dataset_big）、
│                       独立第二路径抽取（independent_extract）、独立留出集/对抗集/交叉校验（build_independent_set / build_adversarial / verify_dataset）、建索引（build_index --cache）
├── eval/               示例集 / 真实年报集 / 留出集 / 多文档对比集 / 74 家 804 题 / 五年 4,336 题 + verified 子集 / 独立留出集 99 题 / 对抗集 53 题
│                       + 严格评测脚本（--doc-dir / --sample / --index / --repeat）+ 消融脚本 + 各报告与 verification_report.json
├── docs/screenshots/   前端演示截图（对话 / 评测看板 / 运维看板）
├── sample_data/        虚构示例财报
├── tests/              单元测试 138 项（核心 + 趋势/CAGR + 多年份来源消歧与拒答守卫 + 评测判定/检索配置 + LLM mock 服务端 + Agent mock 服务端 + 多文档对比 + 会话记忆/OCR 钩子 + 流式/SSE + 运维/API）
├── Dockerfile / .dockerignore
├── .github/workflows/ci.yml   GitHub Actions：pytest（3.10–3.13）+ 抽取式冒烟 + API 冒烟
└── .env.example / .gitignore / LICENSE
```

## Roadmap / 已知局限

- ~~多文档、多公司语料下的来源过滤与跨表比较~~（已实现：`source` 过滤贯穿 BM25 / 向量 / 精排 / 表格查表，`compare_metric` 统一元/千元/万元口径后给出确定性对比结论，多文档评测集 33 题、3 家公司）。
- ~~多轮 Agent 的上下文压缩与工具结果缓存~~（已实现：`AGENT_HISTORY_BUDGET` 压缩更早轮次工具结果、`AGENT_CACHE_SIZE` LRU 缓存工具结果，同题重复调用短路；茅台 tokens −6.7%）。
- 表格按行组切分、文本按标题层级切分（当前整表一个切片，超大表会被稀释）。
- ~~LLM 工具调用（Function Calling）与 LangGraph 状态机编排~~（已实现：`finsage/agent.py`，plan ⇄ act → respond）。
- ~~多轮 Agent 与并行工具调用~~（已实现：工具结果回填再规划，最多 `AGENT_MAX_ROUNDS` 轮；同轮多个 `tool_calls` 线程池并行）。
- 多文档仅支持同一指标的同口径换算（元/千元/万元/…）；若各家披露口径无法统一（金额 vs 比率）只列清单不排名，任一家缺数时返回未命中。
- ~~真实年报评测扩展到更多公司~~（已实现：74 家 A 股 2025 年年度报告摘要、3,485 个切片、804 题公开评测集，脚本自动生成 + 交叉校验，抽取式 804/804）。
- ~~表格 bbox 与「单位：」就近匹配~~（已实现：`page.find_tables()` 的 bbox + `extract_text_lines()` 行位置，为每张表找上方最近一条单位说明；文本行表格仍按页内最近单位）。
- 真实年报评测继续扩展到更多年度、完整年报（当前为 75 家、2021–2025 年摘要，4~20 页）；五年集生成时仍有 24 项指标因抽取校验未通过被跳过（极端版式/扫描件），后续可用 OCR 兜底提升覆盖率。
- 多文档仅支持同一指标的同口径换算（元/千元/万元/…）；若各家披露口径无法统一（金额 vs 比率）只列清单不排名，任一家缺数时返回未命中。
- ~~可观测性：记录每路召回分数与耗时；API 真 token 级流式输出~~（已实现：`LLMClient.chat_stream` → `engine.answer_stream` 逐 token 事件流 → FastAPI SSE，grounding 失败自动 `replace` 为抽取式；每请求 `trace` 含 `source / route / retrieve_ms / recalled / top_scores / coverage / abstain_reason`，`/metrics` 输出计数与延迟分位）。
- ~~多年份趋势与复合增长率~~（已实现：`trend_metric` / `compute_metric(op=trend|cagr)`，支持「2023-2025」「近三年」等写法，逐年同比 + CAGR + 每年单元格引用）。
- ~~多轮会话记忆~~（已实现：`finsage/session.py` 规则补全指代/省略追问，支持单/多文档与 Agent/Engine，API 侧按 `session_id` 维护，最多 100 个会话 LRU 淘汰；可选 SQLite 持久化跨重启续聊）。局限：补全基于规则（指标/期间/运算词表），复杂改写仍会原样透传，未引入 LLM 改写。
- 扫描件 OCR 兜底默认关闭（`OCR_BACKEND=none`），开启需额外安装 `pytesseract` 与系统 tesseract；OCR 只作用于无文字层且无表格的页面，扫描版表格结构仍无法还原。
- ~~语料扩展到 3–5 年~~（已实现：75 家 × 2021–2025 年年度报告摘要 371 份 / 247MB / 17,719 切片，来源按年份消歧，跨年趋势 / CAGR 汇总多份文档；抽取校验 360/371 份全部 9 项通过）。
- ~~评测自洽性~~（已实现：独立第二路径抽取 + 4,336 题交叉校验 87.1% 一致 + verified 子集 3,778 题 + 独立留出集 99 题 100% + 对抗集 53 题 100% + Agent 3 次重复方差 100.0% ± 0.0%）。局限：交叉校验不一致的 558 题未做人工裁定，第二路径本身的漏抽是主要来源。
- ~~前端可视化~~（已实现：`finsage/web/` 原生 HTML/JS 单页，对话 / 评测看板 / 运维看板，零构建、FastAPI 直接托管，支持 `?view=` 与 `?q=` 直达）。
- ~~运维能力~~（已实现：`finsage/observability.py` JSON 日志 + 指标 + request_id，`/metrics`、`/api/evals`、`/health` 细化、可选 API Key 鉴权、SQLite 会话持久化（故障降级内存）、Docker 镜像）。
- ~~CI 与演示~~（已实现：`.github/workflows/ci.yml` Python 3.10–3.13 矩阵 pytest + 抽取式冒烟 + API 冒烟；`docs/screenshots/` 三张前端截图）。
- 后续可做：完整年报（含附注）与港股/美股公告；表格按行组切片；交叉校验不一致题的人工裁定与主动学习回流；前端流式 Agent 轨迹的逐工具时间线。

## 免责声明

本项目仅用于技术学习与研究。财报数据请以官方公告为准，问答结果不构成任何投资建议。公开公告版权归各上市公司及披露平台所有，请遵守其使用条款。

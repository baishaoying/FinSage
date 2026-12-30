# FinSage · 中文财报智能问答

[![CI](https://github.com/baishaoying/FinSage/actions/workflows/ci.yml/badge.svg)](https://github.com/baishaoying/FinSage/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Version](https://img.shields.io/badge/version-1.0.0-informational.svg)](https://github.com/baishaoying/FinSage/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

面向中文上市公司年报/公告的 RAG 问答系统：**表格数值由确定性代码查表/计算，而不是 LLM 心算**；答案里的每个数字都能回溯到「文件 / 页码 / 表名 / 行 / 列」。

## 目录

- [为什么是 FinSage](#为什么是-finsage)
- [核心特性](#核心特性)
- [评测结果](#评测结果)
- [演示](#演示)
- [快速开始](#快速开始)
- [使用方式](#使用方式)
- [语料与评测复现](#语料与评测复现)
- [配置项](#配置项)
- [项目结构](#项目结构)
- [已知局限与后续](#已知局限与后续)
- [免责声明](#免责声明)

## 为什么是 FinSage

财报问答的难点不在「找到相关段落」，而在**数字要准、口径要对、查不到要拒答**。FinSage 把可计算的部分全部交给确定性代码，LLM 只负责在必要时把已核验的数字组织成自然语言：

| 常见问题 | FinSage 的做法 |
| --- | --- |
| LLM 心算同比 / 占比容易出错 | 表格结构化 → 中文数值解析 → 确定性查表 / 计算，答案附带算式 |
| 数字无法核对 | 每个数字定位到单元格（source / page / table / row / col），计算题引用参与运算的原始单元格 |
| 问未披露指标被硬答 | 四层拒答：覆盖率阈值、指标名守卫、未知公司守卫、年份越界守卫 |
| 跨年 / 跨公司口径混乱 | 同公司按问句年份消歧（缺年退到其后最近年度），对比题要求同口径同列 |

## 核心特性

- **表格数值精准**：PDF 表格结构化（多段表头拆分、跨页续表继承、无边框文本表兜底、增减列自动识别、调整前/调整后口径列序判定、标签跨行拼接、就近单位识别、国际/中国准则小节消歧）→ 中文数值解析 → 查表、同比、占比、差额、多年趋势、CAGR、跨公司对比全部由确定性代码完成；指标同义词归一（ROE / ROA / EPS / 毛利率 / 研发开支 → 标准行标签），跨公司「占…比重」「是多少倍」走确定性占比 / 倍数计算。
- **引用溯源**：答案数字定位到单元格，评测分「页/表级」与「单元格级」两档统计引用准确率。
- **五年公开语料**：75 家 A 股上市公司 2021–2025 年年度报告摘要 **371 份公开 PDF**（247MB / 17,471 切片，语料不入仓库）；跨年趋势 / CAGR 汇总多份文档。
- **四层拒答**：覆盖率阈值 + 指标名守卫（未披露指标不用相近词冒充）+ 未知公司守卫 + 年份越界守卫（不拿相邻年份或未来计划列顶替）。
- **口语化问法**：公司俗称（茅台 / 招行 / 宁德…）与 6 位股票代码（600519）、英文指标缩写（ROE / EPS / 毛利率）、营收增速、只问「净利润」或「赚了多少钱」（默认归母口径并注明）、「谁高 / 相差多少 / 占…比重 / 是多少倍」、「是多少亿元」、「去年 / 前年」等常见说法都走确定性路径；「上半年 / 前三季度」无累计口径时拒答，净利润率等比率问法不会落到净利润金额行。
- **Agentic RAG**：5 个确定性工具（lookup / compute / compare / search / abstain）+ Function Calling 多轮规划 + 同轮并行 + 工具结果缓存 + 历史压缩 + LangGraph 状态机 + 数字 grounding 校验。
- **稳定性与故障降级**：LLM 对 429/5xx/超时退避重试 + 连续失败熔断，流式中断丢弃半截答案并用 `replace` 降级为抽取式；SSE 带 `: ping` 心跳与断开统计；`/query` 限制问题长度、并发上限（429）与超时（504）；`/ingest` 流式落盘 + 大小/后缀白名单 + 原子替换索引（失败恢复旧文件）；索引损坏缓存错误并返回 503，`/health` / `/health/live` / `/health/ready` 分离探针；SQLite 会话 WAL + busy_timeout + TTL 清理；500 不回显异常细节；故障注入测试 32 项。
- **评测自洽**：4,349 题自动集 + 独立第二抽取路径交叉校验（87.03% 一致）+ 独立留出集 99 题 + 扰动对抗集 53 题 + Agent 重复方差；564 题不一致逐条用 LLM（`qwen3.8-flash`）对照原文裁定（462 题 gold 正确 / 102 题证据不足 / 0 题 gold 错误），裁定暴露的跨页增减列、调整前/调整后列序、普通股股东权益口径三类错题均已修复（平安银行 5 道「归母净资产」因摘要只披露普通股股东权益而不再出题，避免口径顶替）。
- **前端与运维**：原生 HTML/JS 三视图（对话 / 评测 / 运维，零构建）；网页端「LLM 设置」弹窗（开关 LLM、填写 API Key / Base URL / 模型，保存即生效并持久化 `data/llm_settings.json`，Key 只回显掩码）；一键启动器 `start.py`（Windows 双击 `start.bat`，自动建环境 / 修复 `.env` / 检查索引 / 顺延端口 / 打开浏览器）；JSON 日志、`/metrics`、可选 API Key 鉴权、SQLite 会话持久化、Docker、GitHub Actions CI（Python 3.10–3.13 矩阵，235 项测试，覆盖率门禁 70%，ruff 硬错误检查 + 24 并发冒烟）。
- **轻量自包含**：核心仅依赖 pdfplumber，不填任何 API Key 也能跑通抽取式全流程；LLM 为可选增强；hash 向量加词项投影缓存，五年索引冷启动 16.5s → 5.6s。

## 评测结果

| 数据集 | 题数 | 说明 |
| --- | ---: | --- |
| `dataset.json` / `dataset_maotai2025.json` / `dataset_midea2025.json` / `dataset_multidoc.json` | 13 / 45 / 24 / 33 | 虚构示例 / 茅台 2025 / 美的 2025（留出）/ 三公司多文档 |
| `dataset_74companies.json` | 811 | 74 家 A 股 2025 摘要：numeric 369 / calc 222 / compare 146 / unanswerable 74 |
| `dataset_multiyear.json` | 4,349 | 75 家 × 2021–2025：numeric 1,845 / calc 1,400（同比 741、占比 371、趋势 288）/ compare 733 / unanswerable 371 |
| `dataset_multiyear_verified.json` | 3,785 | 双路径交叉校验一致子集（剔除 564 题） |
| `dataset_independent.json` | 99 | 独立留出集（10 家 × 5 年，gold 仅来自第二抽取路径） |
| `dataset_adversarial.json` | 53 | 扰动/对抗集（全部应拒答） |

**主结果（抽取式，无 LLM；小集 13/45/24/33/811 均 100%）**

| 评测 | 总题数 | 准确率 | 其他 |
| --- | ---: | ---: | --- |
| 五年自动集 | 4,349 | **100.0%**（4,349/4,349） | 可回答题 100%、拒答 371/371、引用 99.97%、0.32s/题（p95 0.50s） |
| 双路径一致子集 | 3,785 | **100.0%** | 引用页/表级与单元格级 100% |
| 独立留出集 | 99 | **100%** | 引用 100%、0.33s/题 |
| 扰动/对抗集 | 53 | **100%**（关掉未知公司 / 年份越界两个守卫重跑为 27/53） | 全部正确拒答、0.38s/题 |
| LLM 抽样（`qwen3.8-flash`） | 120 | **100%** | 3.65s/题（p95 12.2s），90 次调用 / 294,918 tokens（numeric / calc / compare / unanswerable 均 100%） |
| Agent 重复方差（24 题 × 3） | 72 次运行 | **100.0% ± 0.0%** | 1.49s/题，154 次调用 / 297,459 tokens，工具调用 29/27/28 |
| Agent 全量（2025 单年，早期 804 题版本） | 804 | **100%** | 1.37s/题，1,753 次调用 / 2,939,770 tokens，1,004 次工具调用 |

**口径与局限（请和数字一起读）**

- 语料为**摘要级**（4–20 页），非完整年报；以上说明的是「查表/计算 → 单元格引用 → 拒答」及「来源过滤 + 同口径对比 + 年份消歧」这条确定性链路在 75 家 × 5 年真实摘要上可用，不代表开放域。
- 数据集全部 gold 由同一套确定性引擎生成，4,349 题抽取式 100% 说明的是「引擎在自洽评测集上稳定」，不是「开放域准确率 100%」；独立第二路径留出集 99 题 100% 才是对 gold 的独立检验。
- 原唯一错题（宝钢股份 2022 现金分红总额被硬答）已从标注侧修正：摘要第 2 页确实披露「2022 年度预计分红总额 6,203,819,491.60 元」，原拒答候选关键词只列了「现金分红总额」导致误判为未披露；现把「分红总额 / 分红总金额 / 预计分红总额」纳入已披露判定，该题不再作为拒答题。
- 交叉校验 87.03% 是「两条独立路径能互相印证的比例」，不是错误率：不一致 564 题中 `indep_missing` 415（第二路径漏抽）、`citation_mismatch` 78（同值多处定位不同）、`value_mismatch` 71（口径不同）。用 `qwen3.8-flash` 对照原文逐条裁定：**462 题 gold 正确 / 102 题证据不足（多为趋势题引用跨 5 份摘要、单次片段看不全）/ 0 题 gold 错误**（564 次调用 / 2,300,667 tokens）。裁定过程中暴露的错题已修：跨页续表沿用增减列（长江电力 2022 EPS）、调整前/调整后列序按披露增减列判定（海尔智家 2022 营收/净利润同比、三一重工 2021 净利润同比）、普通股股东权益不顶替归母净资产（平安银行 5 题不再出题）。
- 抽取校验 360/371 份 9 项全过：11 份中 5 份为平安银行（摘要只披露「股东权益」与「归属于本行普通股股东的股东权益」，未按标准口径披露归母净资产，按口径守卫拒答），6 份为极端版式（交通银行 2024、建设银行 2023、新华保险 2022、海尔智家 2023/2024 的每股收益、海螺水泥 2023 净利润同比），OCR 默认关闭。
- LLM / Agent 为 `temperature=0` 抽样结果（120 题 / 24×3 / 早期 804 题全量），4,349 题未跑全量 LLM/Agent。

## 演示

| 对话页（SSE 流式 + 引用卡片 + 多轮会话） | 评测看板（`?view=evals`） | 运维看板（`?view=ops`） |
| --- | --- | --- |
| ![对话页](docs/screenshots/01-chat.png) | ![评测看板](docs/screenshots/02-evals.png) | ![运维看板](docs/screenshots/03-ops.png) |

## 快速开始

### 一键启动（推荐）

解压后双击 `start.bat`（Windows），或运行 `./start.sh`（macOS / Linux），也可以命令行执行：

```bash
python start.py
```

启动器会依次自动完成：缺少依赖时创建 `.venv` 并安装 → 生成 / 修复 `.env`（`INDEX_PATH`、`EMBEDDING_BACKEND=hash`）→ 检查索引（缺失且有 `corpus/` 时自动重建）→ 启动服务（端口被占用自动顺延）→ 打开浏览器。首次运行需联网安装依赖，之后约 10 秒即可就绪。

| 参数 | 说明 |
| --- | --- |
| `--port 9000` | 指定端口（默认 8000，被占用自动顺延） |
| `--host 0.0.0.0` | 监听地址（默认 127.0.0.1） |
| `--no-browser` | 不自动打开浏览器 |
| `--reindex` | 启动前重建索引 |
| `--check` | 只做环境自检，不启动服务 |
| `--no-install` | 缺依赖时不自动安装，直接报错 |

### 手动安装与启动

```bash
pip install -e ".[api,llm,eval,dev]"    # 本地 BGE 向量/精排另装 .[local]；全量 .[all]
cp .env.example .env                    # 可选：填 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL（OpenAI 兼容）
pytest -q                               # 235 passed
python scripts/smoke_concurrency.py     # 24 并发（普通 / 流式 / 会话）冒烟
python eval/evaluate.py --brief         # 示例集自检（虚构数据，零依赖）
```

启动 API + 前端（需先有索引，见[语料与评测复现](#语料与评测复现)）：

```bash
INDEX_PATH=index/store_5y.json FINSAGE_SESSION_DB=data/sessions.db \
  uvicorn finsage.api:app --host 127.0.0.1 --port 8000
# http://127.0.0.1:8000/        对话页（SSE、引用卡片、Agent 轨迹、多轮会话）
# ?view=evals                   评测看板（实时读取 eval/ 下报告与交叉校验）
# ?view=ops                     运维看板（/health + /metrics）
# ?q=问题                       打开即自动提问
```

Docker（语料/索引通过卷挂载，不打进镜像）：

```bash
docker build -t finsage:1.0.0 .
docker run -p 8000:8000 -v "$PWD/index:/app/index" -v "$PWD/corpus:/app/corpus" \
  -e INDEX_PATH=/app/index/store_5y.json -e LLM_API_KEY=sk-xxx finsage:1.0.0
```

打包发布（排除 `.env` / `.venv` / `.git` / 缓存，输出到上级目录）：

```bash
python scripts/package_release.py                 # 完整包（含 corpus / index / eval 报告）
python scripts/package_release.py --exclude-data  # 仅源码与文档（体积小，便于邮件发送）
```

## 使用方式

### LLM 与 Agent（可选）

- **网页端设置（推荐）**：对话页右上角「LLM 设置」可勾选是否启用 LLM，填写 API Key、Base URL（OpenAI 兼容端点）与模型名，点「保存并应用」立即生效（无需重启）：关闭时只走确定性抽取式问答，开启后由 LLM 组织语言并经过 grounding 校验；设置持久化到 `data/llm_settings.json`（已 gitignore），重启后保留。接口 `GET/POST /api/settings/llm` 不回传明文 Key（只显示 `sk-w****I5Nj` 形式掩码）；启用 `FINSAGE_API_KEY` 时该接口同样需要鉴权；未安装 `openai` / `langgraph`（`.[llm]`）时弹窗会提示缺少依赖。
- 配置 `LLM_API_KEY / LLM_BASE_URL / LLM_MODEL` 后自动启用 LLM 生成（DeepSeek / DashScope / OpenAI 等兼容端点）；未配置自动降级为抽取式。
- LLM 答案必须通过 **grounding 校验**（每个数字都要能在资料/计算结果/问题中找到），不通过自动替换为确定性答案；流式场景推送 `replace` 事件。
- Agent 模式：`python eval/evaluate.py --agent --llm --sample 24 --repeat 3 --index index/store_5y.json --brief`（`--repeat` 输出准确率 mean ± std、耗时与 tokens）。

### API 与运维

- `POST /query`：`{"question": "...", "stream": false, "session_id": "可选", "reset": false, "agent": false, "source": "可选"}`；返回 `Answer` + `resolved_question` + `session_id` + `trace`（source / route / retrieve_ms / recalled / top_scores / coverage / abstain_reason）。`stream=true` 走 SSE：`status → token* → (replace) → citations → done → [DONE]`，Agent 模式额外推 `tool` 事件。
- `GET /sessions/{id}`、`DELETE /sessions/{id}`、`POST /ingest`（默认上限 50MB、仅 `.pdf/.md/.markdown/.txt`，超限 413、类型不符 400、解析失败 400 且保留旧语料与旧索引）、`GET /health`（`ok` 反映真实可用性：索引损坏为 `index_load_failed`、空索引为 `empty_index`）、`GET /health/live`（存活探针）、`GET /health/ready`（就绪探针，未就绪 503）、`GET /metrics`（计数 + 延迟直方图 p50/p95/p99 + LLM 调用/重试/失败/熔断计数）、`GET /api/evals`（评测看板数据）。
- 运维：`FINSAGE_LOG_JSON=1` 输出 JSON 行日志，响应头带 `X-Request-ID` / `X-Response-Time-Ms`；`FINSAGE_API_KEY` 开启鉴权（`/health` 与前端页面除外）；`FINSAGE_SESSION_DB` 开启 SQLite 会话持久化（WAL + busy_timeout + 过期清理，库不可用时降级内存）；`INDEX_PATH` 指定索引；500 只返回 `request_id`，堆栈进日志；SSE 响应带 `Cache-Control: no-cache` / `X-Accel-Buffering: no` 与 `: ping` 心跳（`SSE_HEARTBEAT_S`）。

## 语料与评测复现

```bash
# 1. 下载公开年报摘要（巨潮资讯网；--year 是公告披露年份，--years 是报告年度）
python scripts/fetch_batch.py --years 2021,2022,2023,2024 --out corpus
python scripts/fetch_batch.py --year 2026 --out corpus
#    371 份 / 75 家 / 247MB：2021=74、2022=74、2023=75、2024=74、2025=74

# 2. 抽取校验（9 项指标）+ 切片缓存；3. 建索引
python scripts/validate_extraction.py --corpus corpus --cache data/extract_cache.json --rebuild --workers 8
python scripts/build_index.py --dir corpus --cache data/extract_cache.json --out index/store_5y.json

# 4. 生成 4,349 题评测集；5. 评测（抽取式全量 / LLM 抽样 / Agent 重复方差）
python scripts/build_dataset_big.py --corpus corpus --out eval/dataset_multiyear.json
python eval/evaluate.py --dataset eval/dataset_multiyear.json --no-llm --index index/store_5y.json --brief
python eval/evaluate.py --dataset eval/dataset_multiyear.json --llm --sample 120 --seed 42 --index index/store_5y.json --brief
python eval/evaluate.py --dataset eval/dataset_multiyear.json --agent --llm --sample 24 --repeat 3 --index index/store_5y.json --brief

# 6. 评测自洽性：独立第二路径抽取 → 留出集/对抗集 → 交叉校验
python scripts/independent_extract.py --corpus corpus --cache data/indep_cache.json --workers 8 --rebuild
python scripts/build_independent_set.py --cache data/indep_cache.json --out eval/dataset_independent.json
python scripts/build_adversarial.py --cache data/indep_cache.json --out eval/dataset_adversarial.json
python scripts/verify_dataset.py --dataset eval/dataset_multiyear.json --cache data/indep_cache.json \
  --out eval/verification_report.json --out-filtered eval/dataset_multiyear_verified.json
python eval/evaluate.py --dataset eval/dataset_independent.json --no-llm --index index/store_5y.json --brief
python eval/evaluate.py --dataset eval/dataset_adversarial.json --no-llm --index index/store_5y.json --brief

# 7. 不一致题 LLM 逐条裁定（需 LLM_API_KEY；输出 eval/adjudication_report.json）
python scripts/adjudicate_disagreements.py --dataset eval/dataset_multiyear.json \
  --report eval/verification_report.json --index index/store_5y.json --out eval/adjudication_report.json
```

- 独立第二路径 `scripts/independent_extract.py` 不共享主引擎代码（另一套 pdfplumber 表头/文本行解析），用于生成留出集 gold 与交叉校验；结果缓存到 `data/`（已忽略）。
- 对抗集 53 题全为应拒答：年份越界 20 / 未披露指标 18 / 未知公司 5 / 未知公司对比 5 / 趋势越界 5。
- 复现守卫前后差异：`python scripts/repro_guard_ablation.py`（只在内存里临时关掉守卫重跑，不改数据与 gold）：74 家集 74 道拒答题关守卫 63/74（硬答 11）→ 开守卫 74/74，可答题 730/730 不变；对抗集关守卫 27/53 → 开守卫 53/53。

## 配置项

`.env` 或环境变量：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` | 空 | OpenAI 兼容端点；留空走抽取式 |
| `LLM_TEMPERATURE` / `LLM_TIMEOUT` | `0.0` / `60` | 生成参数 |
| `LLM_MAX_RETRIES` / `LLM_RETRY_BACKOFF` | `2` / `0.5` | 可重试错误（429/5xx/超时/连接）退避重试次数与退避基数（秒） |
| `LLM_CIRCUIT_THRESHOLD` / `LLM_CIRCUIT_COOLDOWN` | `5` / `30` | 连续失败熔断阈值与冷却秒数（0 阈值 = 关闭熔断） |
| `LLM_STREAM_FIRST_TOKEN_TIMEOUT` / `LLM_STREAM_TOTAL_TIMEOUT` | `30` / `120` | 流式首 token / 总时长上限（秒，0 = 不限制） |
| `QUERY_MAX_CHARS` / `QUERY_MAX_CONCURRENCY` / `QUERY_TIMEOUT_S` | `2000` / `8` / `30` | 问题最大字数 / 并发查询上限（超出 429）/ 单次查询超时（0 = 不限制，超时 504） |
| `SLOW_QUERY_MS` | `2000` | 慢查询日志与计数阈值（毫秒） |
| `SSE_HEARTBEAT_S` | `15` | SSE 心跳间隔（秒，0 = 关闭） |
| `INGEST_MAX_BYTES` / `INGEST_ALLOWED_EXT` | `52428800` / `.pdf,.md,.markdown,.txt` | 上传大小上限 / 允许的后缀 |
| `FINSAGE_SESSION_TTL_DAYS` | `30` | SQLite 会话保留天数（0 = 不清理） |
| `AGENT_CACHE_TTL` | `300` | Agent 工具缓存 TTL 秒数（0 = 永不过期） |
| `EMBEDDING_BACKEND` | `auto` | `hash` / `bge`（需 `[local]`）/ `api` |
| `RERANKER` | `rule` | `rule` / `bge` / `none` |
| `ABSTAIN_MIN_COVERAGE` / `_NUMERIC` | `0.35` / `0.55` | 覆盖率拒答阈值 |
| `AGENT_MAX_ROUNDS` / `AGENT_PARALLEL_TOOLS` | `3` / `1` | Agent 轮数上限 / 同轮并行 |
| `AGENT_HISTORY_BUDGET` / `AGENT_CACHE_SIZE` | `1500` / `128` | 历史压缩预算（字符）/ 工具缓存条数 |
| `OCR_BACKEND` / `OCR_LANG` / `OCR_MIN_CHARS` | `none` / `chi_sim+eng` / `20` | 扫描页 OCR 兜底（需 `pytesseract`） |
| `INDEX_PATH` | `./index/store.json` | API 加载的索引缓存 |
| `FINSAGE_API_KEY` | 空 | 开启 `X-API-Key` / `Bearer` 鉴权 |
| `FINSAGE_LLM_SETTINGS` | `./data/llm_settings.json` | 网页端保存的 LLM 设置（开关 / Key / Base URL / 模型），启动时覆盖环境变量 |
| `FINSAGE_SESSION_DB` | 空 | SQLite 会话持久化路径 |
| `FINSAGE_LOG_JSON` / `FINSAGE_LOG_LEVEL` | `1` / `INFO` | JSON 行日志开关与级别 |

## 项目结构

```
start.py  start.bat  start.sh                一键启动器（准备环境 / 修复 .env / 检查索引 / 启动并打开浏览器）
finsage/
  graph/engine.py（查表/计算/对比/拒答/生成）  agent.py（LangGraph Agent）  state.py
  config.py models.py llm.py session.py session_store.py observability.py api.py
  ingestion/（PDF 解析、表格结构化、切片）  numeric/（数值解析、计算）
  retrieval/（BM25、向量、RRF、精排）        citation/（单元格级定位）
  web/（index.html + static/app.js + styles.css，原生前端）
scripts/   fetch_batch.py fetch_cninfo.py validate_extraction.py build_dataset_big.py build_index.py
           independent_extract.py build_independent_set.py build_adversarial.py verify_dataset.py
           adjudicate_disagreements.py repro_guard_ablation.py smoke_concurrency.py package_release.py
eval/      evaluate.py ablation.py dataset_*.json report_*.json verification_report.json adjudication_report.json
tests/     14 个测试文件 235 项
docs/screenshots/  Dockerfile  .github/workflows/ci.yml  .env.example  README.md  LICENSE
```

## 已知局限与后续

- 语料仅摘要级；完整年报（含附注）、港股/美股公告未覆盖；11 份摘要未全过 9 项抽取校验（5 份平安银行未披露归母净资产、6 份极端版式），OCR 默认关闭。
- 交叉校验不一致的 564 题已用 `qwen3.8-flash` 逐条裁定（462 gold 正确 / 102 证据不足 / 0 gold 错误），但裁定本身是 LLM 判定而非人工双标；4,349 题未跑全量 LLM/Agent，可加人工标注回流与成本-准确率曲线。
- 检索为 BM25 + 轻量向量（`EMBEDDING_BACKEND=hash` 时无外部 embedding 依赖）；可接入更强中文 embedding / reranker 并做端到端消融；前端可加 Agent 工具时间线。
- 拒答守卫依赖关键词表与句首模式，语义等价问法已补 ROE / EPS / 毛利率 / 研发开支 / 负债率 等常见同义词，但仍可能漏判更冷门的写法。
- 稳定性保护为单进程内实现：并发上限 / 超时基于线程与信号量，超时只放弃等待、不会强杀正在执行的检索线程；多实例部署时内存会话、指标与熔断状态不共享（需外部存储 / 网关限流）。

## 免责声明

本项目仅用于技术学习与研究。财报数据请以官方公告为准，问答结果不构成任何投资建议。公开公告版权归各上市公司及披露平台所有，请遵守其使用条款。

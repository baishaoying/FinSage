# FinSage · 中文财报智能问答

面向中文上市公司年报/公告的 RAG 问答系统，聚焦四个工程亮点：**表格数值精准、引用溯源、公开评测集、轻量可复现**。

> 一句话：普通 RAG 会"算错数、编出处"，FinSage 把财报里的数字交给确定性计算而非 LLM 心算，并把答案里每个数字回溯到「文件 / 页码 / 表名 / 行列」。

## 亮点

| 能力            | 做法                                                                      |
| ------------- | ----------------------------------------------------------------------- |
| **表格数值精准**    | 财报表格结构化抽取 → 中文数值解析（万/亿/千分位/括号负数）→ 同比/占比/差额由代码精确计算，杜绝 LLM 心算错误           |
| **引用溯源**      | 每个答案数字可回溯到具体表格单元格（页 / 表 / 行 / 列），计算题直接引用参与计算的原始单元格                      |
| **双路召回 + 精排** | BM25（字符 bigram）+ 向量检索 → RRF 融合 → 财报规则精排                                 |
| **公开评测集**     | 10 条带标准答案与引用标注的 QA，评测脚本给出数值准确率 / 引用准确率 / 答案准确率                          |
| **轻量自包含**     | 核心仅依赖标准库 + pdfplumber，**不填任何 API Key 就能跑通全流程**；配置 Key 后自动启用 LLM 生成与语义嵌入 |

## 架构

```
PDF / Markdown 公告
   │
   ├── 导入流程 ──► 解析(页码/表格) ──► 表格结构化 ──► 切片(带引用) ──► BM25 + 向量索引
   │
   └── 查询流程 ──► 双路召回 ──► RRF 融合 ──► 精排 ──► 数值计算(确定性)
                                                        │
                                       ┌────────────────┴────────────────┐
                                       ▼                                 ▼
                               LLM 生成(可选)                    抽取式答案(默认)
                                       └────────────────┬────────────────┘
                                                        ▼
                                              引用溯源 → 带出处答案
```

安装 `langgraph` 后，`FinSageEngine.build_graphs()` 可导出可视化两张 `StateGraph`；核心引擎本身独立可运行。

## 快速开始

```bash
# 1. 安装核心依赖（可选 llm / api / eval 增强）
pip install -e .
# 或全量：pip install -e ".[all]"

# 2. （可选）配置 LLM，不配置也能跑
cp .env.example .env
# 编辑 .env 填入 OPENAI_API_KEY（兼容 DashScope / DeepSeek / OpenAI）

# 3. 用示例财报跑评测（无需任何 Key）
python eval/evaluate.py --doc sample_data/demo_report.md --dataset eval/dataset.json

# 4. 跑单元测试
python -m unittest discover -s tests -v
```

### 用真实财报

```bash
# 从巨潮资讯网下载公开公告 PDF 到 corpus/（只存脚本，数据不进仓库）
python scripts/fetch_cninfo.py --stock 600519 --year 2025 --keyword 年度报告

# 建索引
python scripts/build_index.py --dir corpus --out index/store.json

# 启动 API（需 pip install -e ".[api]"）
uvicorn finsage.api:app --host 127.0.0.1 --port 8000
```

API 接口：

- `POST /ingest`：上传 PDF/Markdown 并建索引
- `POST /query`：`{"question": "...", "stream": false}`，支持 SSE 流式
- `GET /health`：健康检查与切片数

## 评测结果（示例数据集，无 LLM）

```
答案准确率：100.0% | 数值准确率：100.0% | 引用准确率：100.0%
```

示例数据为**虚构教学数据**（`sample_data/demo_report.md`），不对应任何真实公司。真实评测集可按 `eval/dataset.json` 格式，基于下载的公告自行构造。

## 目录结构

```
FinSage/
├── finsage/
│   ├── config.py / models.py / llm.py      配置、数据结构、可选 LLM
│   ├── ingestion/      PDF/Markdown 解析、表格结构化、切片
│   ├── numeric/        中文数值解析、同比/占比/差额精确计算
│   ├── retrieval/      BM25、向量、RRF、精排
│   ├── citation/       答案数字的单元格级引用溯源
│   ├── graph/          FinSageEngine 与可选 LangGraph 双图
│   └── api.py          FastAPI + SSE
├── scripts/            巨潮语料获取、建索引
├── eval/               公开评测集 + 评测脚本
├── sample_data/        虚构示例财报
├── tests/              单元测试
└── .env.example / .gitignore / LICENSE
```

## 上传 GitHub 检查清单

- [x] `.gitignore` 忽略 `.env`、`corpus/`、`index/`、`*.pdf`
- [x] 仅提交 `.env.example`，无硬编码密钥
- [x] 语料只放获取脚本，不放数据文件（无版权风险）
- [x] `LICENSE`（MIT）
- [x] README 含架构、一键运行、评测结果
- [ ] 按需要补一张 Demo 截图 / GIF 到 README

## 免责声明

本项目仅用于技术学习与研究。财报数据请以官方公告为准，问答结果不构成任何投资建议。公开公告版权归各上市公司及披露平台所有，请遵守其使用条款。

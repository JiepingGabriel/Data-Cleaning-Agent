# Data Cleaning Agent

[English](#english) | [中文](#中文)

---

## English

A Python-based end-to-end data cleaning agent for CSV and Excel datasets.  
The agent profiles data, detects common data quality problems, builds an explainable cleaning plan, executes it, validates the result, and writes both cleaned data and a JSON audit report.

Two execution paths are supported:
- **Deterministic pipeline** — fully local, no LLM required
- **LangGraph / LangChain ReAct agent** — LLM-orchestrated with tool calls and human-in-the-loop checkpoints

A Gradio web UI is also included for conversational, upload-based workflows.

### Highlights

- **14 supported issue types** — missing values, duplicate rows, near-duplicates, messy column names, text inconsistencies, invalid datetimes, inconsistent date formats, IQR / Z-score numeric outliers, invalid JSON, JSON schema drift, invalid email, invalid URL, inconsistent booleans
- **15 cleaning actions** — from simple deduplication and text normalisation to custom sandboxed Python code
- **DuckDB acceleration** — automatically selected for large CSV files (≥ 100 MB) or forced manually
- **Human-in-the-loop** — optional review checkpoints for findings, plan approval, and result inspection
- **Gradio web UI** — file upload, English / Chinese language toggle, chat history, progress updates, output download
- **45 pytest tests** covering detectors, executors, session behaviour, and integration

### Tech Stack

Python 3.10+ · pandas · DuckDB · Pydantic · LangChain / LangGraph · OpenAI-compatible APIs · Gradio · pytest

### Project Structure

```
src/data_cleaning_agent/
├── agent.py              # Deterministic no-LLM pipeline
├── agents_langchain.py   # LangGraph ReAct agent + web bridge
├── detector.py           # Data quality issue detectors
├── executor.py           # Cleaning action executors
├── planner.py            # Issue-to-action planning rules
├── profiling.py          # Dataset and column profiling
├── validator.py          # Before/after validation
├── duckdb_engine.py      # DuckDB engine for large CSVs
├── io.py                 # CSV / Excel I/O
├── models.py             # Pydantic data models
├── reporting.py          # JSON report generation
├── constants.py          # Regex patterns and boolean maps
├── main.py               # Deterministic CLI entry point
├── main_agents.py        # LLM-orchestrated CLI (with fallback)
└── web_ui.py             # Gradio web UI

tests/                    # pytest suite (45 tests)
examples/                 # sample_dirty_data.csv / .xlsx
```

### Installation

**Option A — uv**

```bash
uv sync
```

**Option B — pip**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
```

### Configuration

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-your-key-here
OPENAI_BASE_URL=https://api.deepseek.com/v1   # optional, for OpenAI-compatible providers
MODEL=deepseek-chat
```

If `OPENAI_API_KEY` is not set, `main_agents.py` falls back to the deterministic pipeline automatically.

### Usage

**Deterministic (no LLM)**

```bash
uv run python -m src.data_cleaning_agent.main_agents \
  --input examples/sample_dirty_data.csv \
  --output-dir outputs/run_deterministic \
  --use-duckdb off
```

**LangGraph agent**

```bash
uv run python -m src.data_cleaning_agent.main_agents \
  --input examples/sample_dirty_data.csv \
  --output-dir outputs/run_agents
```

**Interactive (human-in-the-loop)**

```bash
uv run python -m src.data_cleaning_agent.main_agents \
  --input examples/sample_dirty_data.csv \
  --output-dir outputs/run_interactive \
  --interactive
```

**Web UI**

```bash
uv run python -m src.data_cleaning_agent.web_ui
# then open http://127.0.0.1:7860
```

**Run tests**

```bash
uv run pytest -q   # expected: 45 passed
```

### Output

Each run writes two files to the chosen output directory:

```
outputs/<run_name>/
├── <input_stem>_cleaned.csv
└── cleaning_report.json
```

The JSON report includes task metadata, before/after profiles, detected issues, the cleaning plan, execution logs, validation status, and an action impact summary.

---

## 中文

一个基于 Python 的端到端数据清洗 Agent，支持 CSV 和 Excel 数据集。  
系统自动完成数据画像、问题检测、生成可解释的清洗方案、执行清洗、验证结果，并输出清洗后的文件和 JSON 审计报告。

支持两种运行模式：
- **确定性流水线** — 完全本地化，无需 LLM
- **LangGraph / LangChain ReAct Agent** — 由大语言模型编排，支持工具调用和人机协同检查点

此外还提供了基于 Gradio 的 Web 界面，支持文件上传和对话式清洗流程。

### 核心特性

- **14 种问题类型** — 缺失值、重复行、近似重复、列名不规范、文本不一致、无效日期时间、日期格式不统一、IQR/Z-score 数值异常值、无效 JSON、JSON Schema 漂移、无效邮箱、无效 URL、布尔值不一致
- **15 种清洗动作** — 涵盖去重、文本标准化、自定义沙箱 Python 代码等
- **DuckDB 加速** — 大型 CSV（≥ 100 MB）自动切换至 DuckDB 引擎，也可手动指定
- **人机协同模式** — 可在问题发现、方案确认、结果审查等环节设置人工审核检查点
- **Gradio Web UI** — 文件上传、中英文切换、聊天历史、进度更新、结果下载
- **45 个 pytest 测试** — 覆盖检测器、执行器、会话行为和集成测试

### 技术栈

Python 3.10+ · pandas · DuckDB · Pydantic · LangChain / LangGraph · OpenAI 兼容 API · Gradio · pytest

### 项目结构

```
src/data_cleaning_agent/
├── agent.py              # 确定性无 LLM 流水线
├── agents_langchain.py   # LangGraph ReAct Agent + Web 桥接
├── detector.py           # 数据质量问题检测器
├── executor.py           # 清洗动作执行器
├── planner.py            # 问题到动作的规划规则
├── profiling.py          # 数据集和列级画像
├── validator.py          # 清洗前后验证
├── duckdb_engine.py      # 大型 CSV 的 DuckDB 引擎
├── io.py                 # CSV / Excel 读写
├── models.py             # Pydantic 数据模型
├── reporting.py          # JSON 报告生成
├── constants.py          # 正则表达式和布尔映射
├── main.py               # 确定性 CLI 入口
├── main_agents.py        # LLM 编排 CLI（含回退机制）
└── web_ui.py             # Gradio Web UI

tests/                    # pytest 测试套件（45 个测试）
examples/                 # sample_dirty_data.csv / .xlsx
```

### 安装

**方式 A — uv**

```bash
uv sync
```

**方式 B — pip**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
```

### 配置

在项目根目录创建 `.env` 文件：

```env
OPENAI_API_KEY=sk-your-key-here
OPENAI_BASE_URL=https://api.deepseek.com/v1   # 可选，用于 OpenAI 兼容服务商
MODEL=deepseek-chat
```

若未设置 `OPENAI_API_KEY`，`main_agents.py` 将自动回退至确定性流水线。

### 使用方法

**确定性模式（无 LLM）**

```bash
uv run python -m src.data_cleaning_agent.main_agents \
  --input examples/sample_dirty_data.csv \
  --output-dir outputs/run_deterministic \
  --use-duckdb off
```

**LangGraph Agent 模式**

```bash
uv run python -m src.data_cleaning_agent.main_agents \
  --input examples/sample_dirty_data.csv \
  --output-dir outputs/run_agents
```

**交互模式（人机协同）**

```bash
uv run python -m src.data_cleaning_agent.main_agents \
  --input examples/sample_dirty_data.csv \
  --output-dir outputs/run_interactive \
  --interactive
```

**Web UI**

```bash
uv run python -m src.data_cleaning_agent.web_ui
# 浏览器打开 http://127.0.0.1:7860
```

**运行测试**

```bash
uv run pytest -q   # 预期：45 passed
```

### 输出文件

每次运行会在指定输出目录生成两个文件：

```
outputs/<run_name>/
├── <input_stem>_cleaned.csv
└── cleaning_report.json
```

JSON 报告包含任务元数据、清洗前后的数据画像、检测到的问题、清洗计划、执行日志、验证状态和动作影响摘要。

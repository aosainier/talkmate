# TalkMate

AI 沟通教练 —— 基于 LangGraph / Function Calling / RAG / Memory 的 Agent Demo。

帮助不擅长表达的年轻男生，通过自然聊天、沟通分析、模拟练习和成长记录，逐步改善沟通能力。

## 技术栈

Python 3.12 · FastAPI · LangGraph · DeepSeek（经阿里云百炼 OpenAI 兼容端点接入，配置化可切换）

## 快速开始

```bash
# 1. 配置环境变量
cp .env.example .env   # 然后填入 DEEPSEEK_API_KEY

# 2. 安装依赖（自动创建 .venv）
uv sync

# 3. 跑测试
uv run pytest

# 4. 启动服务
uv run uvicorn app.main:app --reload
```

启动后访问 http://127.0.0.1:8000/docs 查看自动生成的接口文档。

## 开发进度

### 第一阶段：基础 Agent

- [x] 步骤 1：项目骨架 + 环境搭建
- [x] 步骤 2：LLM 接入与能力测试（普通对话 / 流式 / 结构化输出）
- [x] 步骤 3：State 与第一个 LangGraph 图（chat 节点 + 多轮会话记忆 + 线程隔离）
- [x] 步骤 4：意图识别节点 + 条件路由（7 类意图，含低置信度与异常兜底）
- [x] 步骤 5：四种基础工作流节点（节点内小决策：信息充分性判断 / 情绪支持策略）
- [x] 步骤 6：Function Calling（占位工具 + 工具循环：模型请求 → ToolNode 执行 → 结果回填）
- [x] 步骤 7：FastAPI 聊天接口接入图（POST /api/chat + 历史查询 + CORS + 统一异常出口）

**第一阶段完成** ✅：用户可经 HTTP 与 TalkMate 多轮对话，Agent 按意图分流工作流。

### 第二阶段：RAG 与知识检索

- [x] 步骤 8：PostgreSQL 连接配置、知识片段基础表与连通性检查
- [x] 步骤 9：文档读取与切分

#### 步骤 8 本地验证

连接本机 PostgreSQL，在 `psql` 或 pgAdmin 的 SQL 工具中执行一次 `CREATE DATABASE talkmate;`。然后在项目的 `.env` 中填写 `DATABASE_URL`，格式见 `.env.example`。如果密码含有 `@`、`:` 等 URI 保留字符，填写前先做百分号编码。

从项目根目录运行以下命令。连通性检查成功时打印 `OK`，`init_db()` 可重复运行。

```bash
uv run python -c "from app.core.db import check_connection; print(check_connection())"
uv run python -c "from app.core.db import init_db; init_db()"
```

`get_connection()` 用 Psycopg 3 在数据库操作时建立连接，并在操作结束后关闭。`init_db()` 创建 `knowledge_chunks` 基础表，用文档 ID 和片段序号共同标识一条记录。Embedding 接入时再添加向量字段，FastAPI 启动和现有聊天流程无需数据库。

`uv run pytest -rs` 默认运行离线测试。需要测试本机数据库时，在 PowerShell 中执行：

```powershell
$env:TALKMATE_TEST_LOCAL_POSTGRES = '1'
uv run pytest tests/test_db.py -rs
Remove-Item Env:TALKMATE_TEST_LOCAL_POSTGRES
```

#### 步骤 9 本地验证

`load_documents()` 从 `data/knowledge/` 读取 UTF-8 的 `.md` 和 `.txt` 文件。文件开头可以加一段由 `---` 包围的元数据，`title: 标题` 和 `category: 分类` 各占一行。没有元数据时，标题采用文件名，分类留空。文档 ID 是相对于知识目录的路径。

`chunk_text()` 识别 `#` 到 `######` 的标题，在同一节内优先于 300～500 字之间的段落边界切分。长段落按 500 字上限切分，相邻块回退 50 字，短节和尾块可以直接保留。读取和切分均使用 Python 标准库。

```bash
uv run python -c "from app.rag.loader import load_documents; from app.rag.chunker import chunk_text; doc = next(d for d in load_documents() if d.title == '冷场'); chunks = chunk_text(doc.content); print(doc.title, len(chunks)); print(chunks[0][:40]); print(chunks[-1][-40:])"
uv run pytest tests/test_rag_loader.py tests/test_rag_chunker.py
```

第二～第五阶段的开发交接说明见 [docs/HANDOFF-PHASE2-5.md](docs/HANDOFF-PHASE2-5.md)（交给其他 AI 助手逐步执行，每阶段完成后回炉复查）。

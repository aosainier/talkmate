<div align="center">

# TalkMate

**基于 Vue 3 + FastAPI + LangGraph + PostgreSQL 的 AI 沟通教练**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2+-1C3C3C?style=flat-square)
![Vue 3.5](https://img.shields.io/badge/Vue-3.5-4FC08D?style=flat-square&logo=vuedotjs&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-6.0-3178C6?style=flat-square&logo=typescript&logoColor=white)
![PostgreSQL 17](https://img.shields.io/badge/PostgreSQL-17-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![License MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

[在线演示](https://talkmate-demo.lustrousbatch16.chatgpt.site/) · [界面演示](#界面演示) · [核心亮点](#核心亮点) · [系统架构](#系统架构) · [性能与质量](#性能与质量) · [快速启动](#快速启动)

</div>

---

## 界面演示

![桌面端对话与会话复盘](docs/screenshot-chat.png)

<details>
<summary>查看移动端候选记忆确认面板</summary>

<img src="docs/screenshot-memory.png" width="390" alt="移动端候选记忆面板，一条项目延期沟通偏好等待确认，下方是两条已确认记忆" />

</details>

---

## 核心亮点

| 模块 | 工程实现 | 源码 |
| --- | --- | --- |
| **LangGraph 多意图编排与可控记忆** | 按意图路由至日常对话、模拟练习、外部聊天分析、沟通评分与会话复盘；候选记忆经用户修改与显式确认（`revision` 乐观锁条件更新防跨端覆盖，冲突返回 `409`）后按主题注入后续对话。 | [`graph.py`](app/agent/graph.py) · [`memory.py`](app/api/memory.py) |
| **SSE 流式对话与一致交互** | 基于 HttpOnly Cookie 会话与 `X-TalkMate-Request: 1` CSRF 防护头的 POST SSE 流式输出，支持停止生成与原位重新生成（已归档复盘/评分轮次仅改写文案，不重复触发副作用）；Markdown 经自定义 AST 渲染，零 `v-html` 注入。 | [`chat.py`](app/api/chat.py) · [`useChat.ts`](frontend/src/composables/useChat.ts) · [`formatMessage.ts`](frontend/src/views/talkmate/formatMessage.ts) |
| **混合检索 RAG、重排与引用溯源** | 按 Markdown 标题切分父/子块（子块 ≤500 字索引、父块 ≤1500 字回读）；多轮追问先经 Query Rewrite 消解指代（首轮零额外调用），再由 `pgvector` HNSW 向量索引与 GIN 倒排 Okapi BM25 双路召回、RRF（`k=60`）融合及 BGE-Reranker（FastEmbed ONNX / HTTP API）精排；最终命中的父块 ID 与来源标题落库并透传前端气泡下方可展开「参考依据」，同时兼容 `TOOL_BACKEND=mcp`。 | [`store.py`](app/rag/store.py) · [`bm25.py`](app/rag/bm25.py) · [`query_rewrite.py`](app/rag/query_rewrite.py) · [`reranker.py`](app/rag/reranker.py) |
| **简历、JD 与代码仓深挖** | 支持上传 PDF / DOCX 简历并校验魔数与体积上限，结构化提取教育、技能与项目经历；对照目标 JD 输出匹配度评分、优势点、技能缺口与定制提纲；输入公开 GitHub 仓库地址时经严格域名校验拉取 README、核心目录树与清单文件，生成锚定真实文件路径的架构追问并支持一键带入对话演练。 | [`interview.py`](app/api/interview.py) · [`resume_parser.py`](app/interview/resume_parser.py) · [`jd_matcher.py`](app/interview/jd_matcher.py) · [`github_analyzer.py`](app/interview/github_analyzer.py) |
| **程序规则闸门与开销优化** | `psycopg_pool` 连接池替代短连接、查询向量 `@lru_cache` 消除同轮重复嵌入、普通会话历史按索引截断最近 30 条、模拟动作与分析可行性由程序规则短路，控制单轮 LLM 与数据库开销。 | [`graph.py`](app/agent/graph.py) · [`store.py`](app/rag/store.py) |
| **隐私边界与前端容错** | 粘贴的外部聊天原文仅在带 30 分钟 TTL 与 1000 条上限的内存暂存区流转，零落库；前端以 `Promise.allSettled` 并行加载消息、复盘与记忆，单项失败不阻塞主界面。 | [`chat.py`](app/api/chat.py) · [`useChat.ts`](frontend/src/composables/useChat.ts) |

---

## 系统架构

```mermaid
flowchart LR
  Web["Vue 3 + TypeScript"] -->|"/talkmate-api"| Proxy["Vite 代理 / Nginx"]
  Proxy --> API["FastAPI + psycopg_pool"]
  API --> Graph["LangGraph 多意图工作流"]
  API --> Prep["简历 / JD / 代码仓深挖"]
  Graph --> LLM["LLM / Embedding API"]
  Prep --> LLM
  Prep --> GH["GitHub REST API（域名白名单）"]
  Graph --> Tools["进程内工具 / MCP 子进程"]
  Tools --> RAG["Query Rewrite + BM25/pgvector RRF + BGE-Reranker"]
  API --> DB[("PostgreSQL 17 + pgvector")]
  RAG --> DB
```

后端通过 `X-Request-ID` 贯穿 HTTP 请求与单行 JSON 结构化日志（`http_request` / `llm_call`），私人数据严格按 HttpOnly 会话账号隔离，关键业务写操作与状态流转均由程序代码控制。

---

## 性能与质量

- **对话链路开销控制**：无记忆普通聊天单轮串行 LLM 调用 ≤ **2 次**、数据库连接获取 ≤ **2 次**、同主题检索零重复向量化；模拟继续轮次由程序规则判定动作、零额外意图判断调用。
- **前端 Lighthouse 移动端基线**（生产构建 `/login`，Lighthouse 12.8.2）：性能 **100** · 无障碍 **100** · 最佳实践 **96**（FCP `1.3s` · LCP `1.6s` · TBT `10ms` · CLS `0`）。
- **自动化 CI 与离线验收**：[GitHub Actions](.github/workflows/ci.yml) 在每次 Push/PR 自动运行 `pytest`、Phase 5 离线端到端验收（隔离临时 PostgreSQL Schema + 模拟模型）、前端 `eslint`、`vue-tsc`、`vitest`、生产/演示双构建与 Docker Compose 配置校验。

---

## 技术栈与项目结构

| 层级 | 技术选型 |
| --- | --- |
| **前端** | Vue 3.5 · TypeScript · Vue Router 4 · Axios · Vite 6 · Vitest · Playwright |
| **后端与 Agent** | Python 3.12（`>=3.11`） · FastAPI · LangGraph · `psycopg_pool` · uv |
| **检索与协议** | PostgreSQL 17（`pgvector` HNSW + GIN BM25） · RRF 混合召回 · BGE-Reranker（FastEmbed ONNX） · MCP · SSE |
| **工程与部署** | Docker Compose · Nginx（History 路由 + SSE 反代） · GitHub Actions |

```text
talkmate/
├── app/                # 后端核心：FastAPI 路由、LangGraph 编排、RAG 检索、简历/JD/代码仓解析与 DB 层
├── frontend/           # Vue 3 + TypeScript 前端工程、工作台组件与独立零依赖演示模式
├── mcp_server/         # 可选独立 stdio MCP 工具服务（按进程参数绑定用户隔离）
├── data/knowledge/     # 内置沟通知识库（6 类 53 篇 Markdown 父子切片源数据）
├── data/eval/          # 离线效果评测数据集（108 条标注样本）与对照实验报告
├── scripts/            # 知识库入库校验、评测脚本与离线端到端验收工具
├── tests/              # 后端离线单元测试、API 契约测试与 PostgreSQL 集成测试
└── docker-compose.yml  # 后端 + PostgreSQL(pgvector) 编排（配合 docker-compose.frontend.yml）
```

---

## 快速启动

### 方式一：零依赖体验（无需数据库或模型 Key）

直接打开 [在线交互演示](https://talkmate-demo.lustrousbatch16.chatgpt.site/)，或在仓库根目录用 Node.js 22 本地启动演示：

```sh
npm --prefix frontend ci
npm --prefix frontend run build:demo
npm --prefix frontend run preview:demo
```

打开终端提示的地址，选择「怎么开口说项目延期」，发送一句话后点击「生成本次复盘」，或在「个人记忆」中修改并确认候选记录（刷新即重置）。

### 方式二：Docker Compose 启动完整应用

复制 [`.env.example`](.env.example) 为 `.env`，填写模型服务凭证与 `TALKMATE_POSTGRES_PASSWORD`，然后执行：

```sh
docker compose -f docker-compose.yml -f docker-compose.frontend.yml up --build --wait --wait-timeout 120
```

访问 `http://127.0.0.1:8080/talkmate` 注册账号即可开始使用。

<details>
<summary>进阶配置：本地开发、知识库入库、MCP 与离线测试</summary>

#### 本地前后端联调

准备 Python 3.12、`uv`、Node.js 22 与 PostgreSQL，在 `.env` 配置 `DATABASE_URL` 与模型凭证后运行：

```sh
uv sync --locked
npm --prefix frontend ci
npm --prefix frontend run dev
```

前端默认运行在 `http://127.0.0.1:5173`，FastAPI 接口文档位于 `http://127.0.0.1:8000/docs`。

#### 知识库向量入库与 MCP

内置知识库覆盖职场、面试、人际、冲突、情绪与商务沟通。每篇按场景组织，提供判断依据、可改写示例和常见分支。离线验收复用生产切片器，输出六类文档数量、父子块比例和完全相同的父子块数量。

```sh
# 离线检查内置知识库（无需数据库、模型或 API Key）
uv run --locked python -m scripts.verify_knowledge_chunks

# 本地环境入库（Compose 部署可改为 docker compose ... exec backend python -m scripts.ingest_knowledge）
uv run --locked python -m scripts.ingest_knowledge

# 独立启动 stdio MCP 工具服务（后端设置 TOOL_BACKEND=mcp 即可切换调用）
uv run --locked python -m mcp_server
```

#### 离线测试与检查

```sh
uv run --locked --offline pytest -q -rs
uv run --locked --offline python -m scripts.acceptance_phase5

npm --prefix frontend run lint
npm --prefix frontend run typecheck
npm --prefix frontend test
```

> 安全提示：Compose 默认仅绑定本机回环地址。对外部署请使用 HTTPS，并在后端配置 `AUTH_COOKIE_SECURE=true`、`EXPOSE_DOCS=false`，同时将 `TRUSTED_PROXY_IPS` 限定为实际反向代理地址。

</details>

---

## 许可证

采用 [MIT 许可证](LICENSE)。

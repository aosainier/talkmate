<div align="center">

# TalkMate

**基于 Vue 3 + FastAPI + LangGraph + PostgreSQL 的 AI 沟通教练与岗位模拟问答平台**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2+-1C3C3C?style=flat-square)
![Vue 3.5](https://img.shields.io/badge/Vue-3.5-4FC08D?style=flat-square&logo=vuedotjs&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-6.0-3178C6?style=flat-square&logo=typescript&logoColor=white)
![PostgreSQL 17 + pgvector](https://img.shields.io/badge/PostgreSQL-17%20%2B%20pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![License MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

[在线演示 · 无需 Key](https://aosainier.github.io/talkmate/) · [备用入口](https://talkmate-demo.lustrousbatch16.chatgpt.site/) · [界面演示](#界面演示) · [核心亮点](#核心亮点) · [系统架构](#系统架构) · [性能与质量](#性能与质量) · [快速启动](#快速启动)

</div>

---

## 界面演示

![TalkMate 对话教练与岗位模拟问答全流程演示](docs/talkmate-demo.gif)

<details>
<summary>查看桌面端静态截图与移动端候选记忆确认面板</summary>

![桌面端对话与会话复盘](docs/screenshot-chat.png)

<img src="docs/screenshot-memory.png" width="390" alt="移动端候选记忆面板，一条项目延期沟通偏好等待确认，下方是两条已确认记忆" />

</details>

---

## 核心亮点

| 模块 | 工程实现 | 源码 |
| --- | --- | --- |
| **LangGraph 多意图编排与评分防幻觉** | 按意图动态路由至日常对话、模拟练习、外部聊天分析、沟通评分与会话复盘；评分要求模型附带原话逐字引用句（`quote`），由程序执行精确子串 + 滑动窗口模糊校验（阈值 `0.72`），自动剔除未通过校验的幻觉证据，全部失效时降级为无分数点评。 | [`graph.py`](app/agent/graph.py) · [`scoring.py`](app/agent/scoring.py) |
| **LangGraph 岗位模拟问答工作流与代码仓深挖** | 校验 PDF / DOCX 文件头与大小后提取个人履历，并行分析履历、岗位要求和知识库。仅从白名单域名读取公开 GitHub 仓库，依据具体文件生成架构追问。LangGraph 支持基础知识、项目分析和 HR STAR 三种模式切换，限制追问次数和 Token 用量。PostgreSQL 检查点支持跨进程恢复，结束后自动归档低分题目并生成得分趋势图。 | [`interview.py`](app/api/interview.py) · [`workflow.py`](app/interview/workflow.py) · [`checkpointer.py`](app/interview/checkpointer.py) · [`growth.py`](app/interview/growth.py) |
| **混合检索 RAG、重排与引用溯源** | 6 类 53 篇垂直沟通知识库按 Markdown 标题切分为父/子块（123 父块 / 369 子块，比例 `1:3.00`）；多轮追问经 Query Rewrite 消解指代（首轮零额外调用），再由 `pgvector` HNSW 向量索引与 GIN 倒排 Okapi BM25 双路召回、RRF（`k=60`）融合与 BGE-Reranker 精排；命中的父块 ID 与来源标题落库并透传前端气泡下方可展开「参考依据」，同时兼容独立 `stdio` MCP 工具服务。 | [`store.py`](app/rag/store.py) · [`bm25.py`](app/rag/bm25.py) · [`query_rewrite.py`](app/rag/query_rewrite.py) · [`reranker.py`](app/rag/reranker.py) |
| **长期记忆生命周期与安全隐私边界** | 长期记忆支持查看、编辑、删除与 `revision` 乐观锁防并发覆盖（冲突返回 `409`）；内置互斥属性槽位冲突检测（如变更目标岗位/目标城市时自动覆盖旧记忆并写入审计历史）与 30 天指数半衰期时间衰减排序；粘贴的外部聊天原文仅在带 30 分钟 TTL 与上限的内存暂存区流转，零落库；全站采用 HttpOnly Cookie、`X-TalkMate-Request: 1` CSRF 防护头与滑动窗口限流。 | [`lifecycle.py`](app/memory/lifecycle.py) · [`memory.py`](app/api/memory.py) · [`chat.py`](app/api/chat.py) |
| **SSE 流式交互与性能开销控制** | POST SSE 流式对话支持断连监听取消与原位重新生成（已归档复盘/评分轮次仅改写文案，不重复触发副作用）；Markdown 经自定义 AST 安全渲染，零 `v-html` 注入；后端采用 `psycopg_pool` 连接池、读阶段连接作用域复用与查询向量 `@lru_cache`，前端以 `Promise.allSettled` 并行加载、单项故障不阻塞主界面。 | [`chat.py`](app/api/chat.py) · [`db.py`](app/core/db.py) · [`useChat.ts`](frontend/src/composables/useChat.ts) · [`formatMessage.ts`](frontend/src/views/talkmate/formatMessage.ts) |

---

## 系统架构

```mermaid
flowchart LR
  Web["Vue 3 + TypeScript"] -->|"/talkmate-api"| Proxy["Vite 代理 / Nginx"]
  Proxy --> API["FastAPI + psycopg_pool"]
  API --> Coach["对话教练 StateGraph"]
  API --> Interview["岗位模拟问答 StateGraph"]
  API --> Prep["个人履历 / JD / 代码仓解析"]
  Coach --> LLM["LLM / Embedding API"]
  Interview --> LLM
  Prep --> LLM
  Prep --> GH["GitHub REST API（域名白名单）"]
  Coach --> Tools["进程内工具 / MCP 子进程"]
  Tools --> RAG["Query Rewrite + BM25/pgvector RRF + BGE-Reranker"]
  Interview --> RAG
  API --> DB[("PostgreSQL 17 + pgvector + Checkpoint")]
  RAG --> DB
```

前后端通过同源代理与 HttpOnly Cookie 会话通信，`X-Request-ID` 贯穿 HTTP 请求与单行 JSON 结构化日志（`http_request` / `llm_call`），所有状态流转、权限校验与预算/追问闸门均由程序代码硬性控制。

<details>
<summary>展开查看：岗位模拟问答 LangGraph 状态图流转</summary>

```mermaid
flowchart TD
  S(["START"]) --> R["并行：个人履历/代码仓摘要"]
  S --> J["并行：JD 考察重点提炼"]
  S --> K["并行：内部知识库检索（故障可降级）"]
  R --> Q["generate_question（三模式出题）"]
  J --> Q
  K --> Q
  Q --> W["await_answer（interrupt + PostgreSQL Checkpoint）"]
  W -->|"submit answer"| E["evaluate_answer（评分 + 追问/Token 预算闸门）"]
  W -->|"switch mode"| Q
  W -->|"finish"| P["generate_report（综合复盘 + 错题自动归档）"]
  E -->|"followup（未达上限）"| F["ask_followup"]
  F --> W
  E -->|"next_question"| Q
  E -->|"finish_report（题完或超预算）"| P
  P --> END(["END"])
```

</details>

<details>
<summary>展开查看：核心业务时序图（SSE 流式对话 + RAG 检索 + 记忆确认）</summary>

```mermaid
sequenceDiagram
  actor User as 用户
  participant Web as Vue 3 前端
  participant API as FastAPI
  participant Graph as LangGraph
  participant RAG as BM25 + pgvector + Reranker
  participant DB as PostgreSQL 17

  User->>Web: 发送消息（携带 HttpOnly Cookie + CSRF 头）
  Web->>API: POST /api/chat/stream (SSE)
  API->>DB: 读阶段作用域复用连接（历史 + 衰减加权记忆 + 状态）
  API->>Graph: 流式执行多意图 StateGraph
  Graph->>RAG: 多轮指代重写 + 双路召回 + RRF(k=60) + 重排
  RAG->>DB: 查询 HNSW 向量索引与 GIN 倒排索引
  RAG-->>Graph: 返回父块上下文与引用溯源
  Graph-->>Web: SSE token 事件逐段推送（断连即时 CancelScope 回收）
  API->>DB: 落库消息与 citations + 可选复盘/评分存档
  Web-->>User: 渲染气泡与可展开「参考依据」
  User->>API: POST /api/memory/{id}/confirm (revision 乐观锁)
  API->>DB: 条件更新确认 + 同事务覆盖互斥槽位旧记忆(superseded)
```

</details>

<details>
<summary>展开查看：核心数据库 ER 图</summary>

```mermaid
erDiagram
  users ||--o| accounts : "登录凭证"
  accounts ||--o{ auth_sessions : "会话令牌"
  users ||--o{ chat_sessions : "拥有"
  chat_sessions ||--o{ chat_messages : "包含"
  users ||--o{ user_memory : "维护"
  chat_sessions ||--o{ user_memory : "提取来源"
  knowledge_documents ||--o{ knowledge_sections : "父块"
  knowledge_documents ||--o{ knowledge_chunks : "子块"
  knowledge_sections ||--o{ knowledge_chunks : "父子关联"
  users ||--o{ interview_resumes : "上传"
  users ||--o{ interview_prep_reports : "生成"
  interview_resumes ||--o{ interview_prep_reports : "关联"
  users ||--o{ interview_sessions : "进行"
  interview_sessions ||--o{ interview_checkpoints : "thread_id 恢复"
  users ||--o{ interview_mistake_book : "归档"
  interview_sessions ||--o{ interview_mistake_book : "低分来源"
```

</details>

---

## 性能与质量

### TalkMate RAG 检索效果评测报告

在同一批 **60 条标注查询**上，加入 BM25 并用 RRF 融合后，Recall@5 提高约 **1.67 个百分点**，MRR@5 提高 **0.1447**。混合检索让首篇相关文档的平均倒数排名更高。仅将子块替换为父块时，两项文档级指标均未变化。

| 检索方案 | 有效样本 | Recall@5 | MRR@5 |
| --- | ---: | ---: | ---: |
| 向量召回，返回子块 | 60/60 | 94.17% | 0.7706 |
| 向量召回，回读父块 | 60/60 | 94.17% | 0.7706 |
| **向量 + BM25 + RRF（k=60）** | 60/60 | **95.83%** | **0.9153** |

<details>
<summary>评测环境、指标定义与复现命令</summary>

- **数据**来自[人际与情绪沟通](data/eval/retrieval-social.json)和[职场与商务沟通](data/eval/retrieval-professional.json)各 30 条虚构查询，覆盖内置 53 篇文档、369 个子块。另有 48 条纯路由样本，单独统计。
- **实测环境**使用百炼 `text-embedding-v3`（1024 维）逐条评测。临时 PostgreSQL 未启用 pgvector，各组均用精确余弦检索。该结果仅反映内置数据集上的文档排名，未测 HNSW 近似检索、BGE 重排与查询改写的增益，也未评价最终回答质量。
- [评测程序](scripts/evaluate_talkmate.py)每条查询最多取 20 个检索结果，按文档 ID 首次出现顺序去重后取前 5 篇。[计分脚本](scripts/eval_metrics.py)对每条查询计算命中相关文档的比例和首篇相关文档的排名倒数，未命中记 0，再分别对所有有效查询取均值。

在仓库根目录按 [配置模板](.env.example) 设置百炼端点和 API Key，将 `DATABASE_URL` 指向允许创建临时 schema 且未启用 pgvector 的测试库。以下命令会重新向量化语料，可能产生模型费用。

```sh
uv run --locked python -m scripts.evaluate_talkmate --mode retrieval --variant baseline --variant parent_child --variant hybrid --output eval-retrieval.local
```

每次使用新的输出目录。打开 `report.md` 查看汇总，在 `results.json` 核对逐条结果、数据集与语料摘要，以及 `vector_backend` 是否为 `exact_cosine`。离线回归使用模拟向量，仅校验流程和计分逻辑。

</details>

### Agent 回答质量评测

[评测工具](scripts/eval_quality.py)按七种意图分别配置[六维评分权重](data/eval/rubrics/v1.json)，评估相关性、忠实性、完整性、可执行性、共情和自然度。报告保留回复、生成时可见的检索证据和逐项判分理由。缺测单列，禁项命中进入复核。

<details>
<summary>离线验证与已有回复重评</summary>

以下命令使用内置样本和合成分数验证数据、校准和版本对比流程，无需模型密钥。合成结果仅用于检查程序逻辑。

```sh
uv run --locked python -m scripts.verify_eval_dataset
uv run --locked python -m scripts.eval_calibration --simulate --output eval-demo.local/calibration.json
uv run --locked python -m scripts.eval_baseline --simulate --output eval-demo.local/comparison.json
```

已有对话评测的 `results.json` 时，可复用回复和证据。以下命令默认使用模拟裁判，生成 `quality.json` 和 `quality-report.md`。每次使用新的输出目录，自定义子集需用 `--sample-ids` 提供原顺序的 ID 数组文件。

```sh
uv run --locked python -m scripts.eval_quality --input eval-chat.local/results.json --output eval-quality.local
```

显式加上 `--judge deepseek` 会将问题、历史、回复和证据发送至配置的模型服务，并产生费用。仅使用已获授权的数据，密钥放在本地 `.env`。重新生成回复会另行调用业务模型。

</details>

### 对话路由、性能与自动化基线

- **流式路由与消耗（历史实测）**（`deepseek-v4.1-flash`，`temperature=0`，48 条虚构消息覆盖 6 种意图，检索固定返回空结果）：意图路由准确率 **48/48（100%）** · 工具调用准确率 **48/48（100%）** · TTFT P50 **2.74s** · 总延迟 P95 **11.21s** · 平均用量 **784.21 Token**。本次引导和分析策略更新后尚未复测。可运行 `uv run --locked python -m scripts.evaluate_talkmate --mode chat --routes-only --output eval-routes.local` 复测，会产生模型费用。
- **链路开销控制**：无记忆普通聊天单轮串行 LLM 调用 ≤ **2 次**、数据库连接获取 ≤ **2 次**、同主题检索零重复向量化；模拟练习继续轮次由程序规则判定动作、零额外意图判断调用。
- **前端 Lighthouse 移动端基线**（生产构建 `/login`，Lighthouse 12.8.2）：性能 **100** · 无障碍 **100** · 最佳实践 **96**（FCP `1.3s` · LCP `1.6s` · TBT `10ms` · CLS `0`）。
- **自动化 CI 与离线验收**：[GitHub Actions](.github/workflows/ci.yml) 在每次 Push/PR 自动运行 `pytest`、离线端到端验收（隔离临时 PostgreSQL Schema + 阻断外网）、前端 `eslint`、`vue-tsc`、`vitest`、生产/演示双构建与 Docker Compose 配置校验。

---

## 技术栈与项目结构

| 层级 | 技术选型 |
| --- | --- |
| **前端** | Vue 3.5 · TypeScript 6 · Vue Router 4 · Axios · Vite 6 · Vitest · Playwright |
| **后端与 Agent** | Python 3.12（`>=3.11`） · FastAPI · LangGraph 1.2 · `psycopg_pool` · `pypdf` · `python-docx` · uv |
| **检索与协议** | PostgreSQL 17（`pgvector` HNSW + GIN Okapi BM25） · RRF 融合 · BGE-Reranker（FastEmbed ONNX） · MCP · SSE |
| **工程与部署** | Docker Compose · Nginx（History 路由 + SSE 反代 + 上传体限额） · GitHub Actions |

```text
talkmate/
├── app/                # 后端核心：FastAPI 路由、LangGraph 编排、RAG 检索、岗位问答准备与 DB 层
├── frontend/           # Vue 3 + TypeScript 前端工程、工作台组件与独立零依赖演示模式
├── mcp_server/         # 可选独立 stdio MCP 工具服务（按进程参数绑定用户隔离）
├── data/knowledge/     # 内置沟通知识库（6 类 53 篇 Markdown 父子切片源数据）
├── data/eval/          # 离线效果评测数据集（108 条标注样本）
├── scripts/            # 知识库入库校验、评测脚本与离线端到端验收工具
├── tests/              # 后端离线单元测试、API 契约测试与 PostgreSQL 集成测试
└── docker-compose.yml  # 前端 + 后端 + PostgreSQL（pgvector）一键编排
```

---

## 快速启动

### 方式一：零依赖体验（无需数据库或模型 Key）

直接打开 [在线交互演示](https://aosainier.github.io/talkmate/)，或在仓库根目录用 Node.js 22 本地启动演示：

```sh
npm --prefix frontend ci
npm --prefix frontend run build:demo
npm --prefix frontend run preview:demo
```

打开终端提示的地址即可体验完整双工作区（数据保存在浏览器内存，刷新即重置）：
- **对话教练**：选择「怎么开口说项目延期」体验流式对话、生成会话复盘，并在「个人记忆」中审核、编辑、删除记录与查看时间衰减权重。
- **岗位模拟问答**：切换到第二个工作区，查看示例履历、岗位匹配结果和代码仓分析，再体验模拟问答与复盘。演示使用预设数据和模拟回复。

### 方式二：Docker Compose 启动完整应用

首次在仓库根目录将 [`.env.example`](.env.example) 复制为 `.env`，已有配置请保留。设置随机密码 `TALKMATE_POSTGRES_PASSWORD` 即可启动、检查服务和注册账号。真实对话或岗位问答还需按模板配置 `LLM_PROVIDER`、对应的 API Key、端点和模型。Compose 自动连接内部 PostgreSQL，无需填写 `DATABASE_URL`。

```sh
docker compose up --build --wait --wait-timeout 120
```

默认依次启动 PostgreSQL、FastAPI 和 Nginx，并自动初始化数据库。打开 [注册页](http://127.0.0.1:8080/register) 或 [工作区](http://127.0.0.1:8080/talkmate)。[健康检查](http://127.0.0.1:8080/talkmate-api/health) 通过 Nginx 访问后端，不调用模型。

- 端口占用时在 `.env` 调整 `TALKMATE_WEB_PORT`（默认 8080）或 `TALKMATE_BACKEND_PORT`（默认 8000）。两个入口仅监听本机，数据库无宿主机端口映射。
- 使用 `docker compose ps` 查看状态，用 `docker compose logs --tail=80 backend` 排查启动失败。使用 `docker compose down` 停止服务并保留数据库卷。
- 只启动后端及数据库可执行 `docker compose up --build --wait backend`。默认前端与 API 同源，无需额外的 CORS 和可信代理设置。

<details>
<summary>进阶配置：本地开发、知识库入库、MCP 与离线测试</summary>

#### 本地前后端联调

准备 Python 3.12、`uv`、Node.js 22 与 PostgreSQL，在 `.env` 配置 `DATABASE_URL` 与模型凭证后运行：

```sh
uv sync --locked
# 另开终端运行后面的前端命令
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
npm --prefix frontend ci
npm --prefix frontend run dev
```

前端默认运行在 `http://127.0.0.1:5173`，FastAPI 接口文档位于 `http://127.0.0.1:8000/docs`。

#### 知识库向量入库与 MCP

内置知识库覆盖职场、岗位沟通、人际、冲突、情绪与商务沟通 6 大分类，共 53 篇场景文档（123 父块 / 369 子块）。

```sh
# 离线检查内置知识库与评测集（无需数据库、模型或 API Key）
uv run --locked python -m scripts.verify_knowledge_chunks
uv run --locked python -m scripts.verify_eval_dataset

# 本地环境入库（Compose 部署可改为 docker compose exec backend python -m scripts.ingest_knowledge）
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

代码采用 [MIT 许可证](LICENSE)。演示与评测使用虚构数据，仓库不包含真实用户记录。界面截图与动图用于展示本项目，第三方资源的权利归原作者所有。

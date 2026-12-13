# TalkMate

AI 沟通教练 —— 基于 LangGraph / Function Calling / RAG / Memory 的 Agent Demo。

帮助不擅长表达的年轻男生，通过自然聊天、沟通分析、模拟练习和成长记录，逐步改善沟通能力。

## 技术栈与项目结构

- **后端**：Python 3.12 · FastAPI · LangGraph · PostgreSQL · DeepSeek（经阿里云百炼 OpenAI 兼容端点接入，配置化可切换）
- **前端**（[frontend/](frontend/)）：Vue 3.5 · TypeScript · Vue Router 4 · Axios · Vite 6 · Nginx

## 快速开始

```bash
# 1. 配置环境变量
cp .env.example .env   # 然后填入 DEEPSEEK_API_KEY

# 2. 安装依赖（自动创建 .venv）
uv sync

# 3. 跑测试
uv run pytest

# 4. 配好 .env 中的 DATABASE_URL 后，初始化数据库并启动服务
uv run python -c "from app.core.db import init_db; init_db()"
uv run uvicorn app.main:app --reload --no-access-log
```

启动后访问 http://127.0.0.1:8000/docs 查看自动生成的接口文档。

### 账号与旧工作区

更新后对现有 PostgreSQL 运行上面的初始化命令，再重启后端。前端的 `/register` 可注册并自动登录，`/login` 用于重新登录，聊天页左下角可退出。应用使用用户名和密码，账号的已保存会话、复盘和个人记忆可以跨设备读取。对外部署时使用 HTTPS 并设置 `AUTH_COOKIE_SECURE=true`。

旧浏览器工作区的记录仍在数据库中。先注册目标账号，再由有数据库权限的操作者在原来使用 TalkMate 的浏览器中读取旧工作区标识（浏览器控制台中执行 `JSON.parse(localStorage.getItem('talkmate.workspace.v1'))?.userId`）。在连接同一个数据库的后端目录预览并核对记录数量和目标用户名，确认后给命令加 `--apply`。重新打开聊天页即可看到迁移的会话。

```powershell
uv run --locked python -m scripts.migrate_workspace --workspace-id <旧工作区标识> --username <账号用户名>
```

聊天和记忆接口使用登录后的会话 Cookie。浏览器自动携带 Cookie，API 客户端也应复用登录响应设置的 Cookie。写请求继续发送 `X-TalkMate-Request: 1`。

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
- [x] 步骤 10：百炼 Embedding 与 PostgreSQL JSONB 入库
- [x] 步骤 11：Python 余弦相似度检索
- [x] 步骤 12：沟通知识工具接入 RAG 与相关性筛选
- [x] 步骤 13：知识不足时搜索 Tavily 公开资料
- [x] 步骤 14：记录和查看知识缺口

#### 步骤 8 本地验证

连接本机 PostgreSQL，在 `psql` 或 pgAdmin 的 SQL 工具中执行一次 `CREATE DATABASE talkmate;`。然后在项目的 `.env` 中填写 `DATABASE_URL`，格式见 `.env.example`。如果密码含有 `@`、`:` 等 URI 保留字符，填写前先做百分号编码。

从项目根目录运行以下命令。连通性检查成功时打印 `OK`，`init_db()` 可重复运行。

```bash
uv run python -c "from app.core.db import check_connection; print(check_connection())"
uv run python -c "from app.core.db import init_db; init_db()"
```

`get_connection()` 用 Psycopg 3 在数据库操作时建立连接，并在操作结束后关闭。`init_db()` 已随步骤 10 更新为创建 `knowledge_documents` 和 `knowledge_chunks`。如果库里有步骤 8 的基础片段表，初始化会将其另存为 `knowledge_chunks_step8`。从步骤 15 起，聊天和历史接口使用已初始化的 PostgreSQL。

`uv run pytest -rs` 默认运行离线测试。需要测试本机数据库时，在 PowerShell 中执行：

```powershell
$env:TALKMATE_TEST_LOCAL_POSTGRES = '1'
uv run pytest tests/test_db.py -rs
Remove-Item Env:TALKMATE_TEST_LOCAL_POSTGRES
```

#### 步骤 9 本地验证

`load_directory()` 从 `data/knowledge/` 读取 UTF-8 的 `.md` 和 `.txt` 文件。文件开头可以加一段由 `---` 包围的元数据，`title: 标题` 和 `category: 分类` 各占一行。文档 ID 是去掉扩展名的文件名。省略整个元数据块时，标题采用文件名，分类留空。空的元数据块或正文会被记录并跳过。

知识库支持 Markdown 和纯文本。切片保留标题层级，优先按段落、句末分隔知识点。短小完整的节可以直接入库，只有标题的节跳过。默认子块最多 500 字符、父块最多 1500 字符。第一版借助父块补足上下文，相邻子块默认不重叠。

```bash
uv run python -c "from app.rag.loader import load_directory; from app.rag.chunker import chunk_document; doc = load_directory()[0]; chunks = chunk_document(doc); print(doc.title, len(chunks)); print(chunks[0][:40]); print(chunks[-1][-40:])"
uv run pytest tests/test_rag_loader.py tests/test_rag_chunker.py
```

#### 步骤 10 本地验证

默认使用百炼 `text-embedding-v3`（1024 维），复用当前百炼端点与 API Key。可以通过 `.env` 的 `EMBEDDING_MODEL` 配置模型名，所用模型需支持 1024 维输出。入库逐篇处理，每批向百炼发送最多 10 条文本。确认一篇文档的向量齐全且维度正确后，才开启写入事务。

从项目根目录手动执行以下命令，会调用真实百炼 API，可能产生用量费用。

```bash
uv run python scripts/ingest_knowledge.py
```

默认读取 `data/knowledge/`。三份种子文档应写入五个子块。只有子块生成向量，以 `JSONB` 保存，并记录 `dim` 和 `embed_model`。检索按子块余弦分数排名，每个父块保留分数最高的命中，向模型提供父块正文。旧索引仍可按原文检索，重跑入库命令即可按新规则重建父子块，并清理多余的旧块。

已有数据库升级时，在启动新版后端前先按[快速开始](#快速开始)执行一次 `init_db()`，创建父块表和关联列。重新入库也会执行数据库初始化。

自定义目录用于可信本地资料，执行时加 `--trusted-local`。外部资料使用下文的[知识补充审核流程](#步骤-27-知识库持续完善)。

```sql
SELECT d.doc_id, count(*) AS chunks, c.dim, c.embed_model
FROM knowledge_documents d JOIN knowledge_chunks c ON c.document_pk = d.id
GROUP BY d.doc_id, c.dim, c.embed_model
ORDER BY d.doc_id;
```

`uv run pytest -rs` 使用假 Embedding。配置了本机 PostgreSQL 时，普通集成用例共享一个临时 schema 和连接，并在每个用例后回滚。空库初始化、迁移以及依赖真实提交的用例使用各自的临时 schema。数据库不可达时会提示并跳过。

#### 步骤 11 本地验证

```bash
uv run python scripts/search_knowledge.py "怎么避免冷场"
```

`search_knowledge()` 从 PostgreSQL 读取与当前 Embedding 模型和维度相同的片段，计算余弦相似度并返回前四条候选。默认采纳阈值为 `0.60`。在当前种子知识库中，三条相关测试问题的最佳分数约为 `0.69～0.72`，三条库外问题的最佳分数均低于 `0.50`。

步骤 12 将检索接入 `query_communication_knowledge` 工具。相关片段附上知识文档标题，低分候选得到「暂无相关条目」提示，数据库或向量服务故障得到「知识库暂不可用」提示。

#### 步骤 13 本地验证

在 `.env` 填入 `TAVILY_API_KEY`，启动服务后可问「线上会议中有哪些无障碍沟通做法？请给出处」。`problem_solving` 检查本轮内部检索结果，知识不足时通过现有的 `ps_tools` 节点调用一次 `search_web_resources`。工具返回标题、来源链接和摘要，模型根据实际资料回答。超时或缺少配置时会回填服务不可用的提示。

#### 步骤 14 本地验证

```bash
uv run python -c "from app.core.db import init_db; init_db()"
uv run python scripts/list_gaps.py --limit 20
```

内部检索与 Tavily 都完成查询且没有可用结果时，`search_web_resources` 会把本轮检索主题写入 `knowledge_gaps`。同一来源的未解决主题重复出现时只保留一条待处理记录。服务故障仅影响本轮资料查询。公网搜索内容供本轮回答参考，入库仍需经过审核。

### 第三阶段：Memory 与业务功能

- [x] 步骤 15：持久化会话与归属校验
- [x] 步骤 16：经用户确认的个人 Memory
- [x] 步骤 17：聊天复盘、存档与 Memory 自动提取
- [x] 步骤 18：沟通表现分析（双来源 + 背景追问 + 有限分析 + 结论存档，外部原文不落库）
- [x] 步骤 19：动态评分（聊天分析入口分流、单次/长期双模式、评分存档读回、长期数据门槛）
- [x] 步骤 20：模拟聊天练习（预设/自定义场景、沉浸/教练双模式、模式切换、场景化复盘存档）
- [x] 步骤 21：改善建议与跟进（基于历史 Memory 的反复问题跟进：换方式/了解原因/拆小目标）
- [x] 步骤 22：成长轨迹（文字时间线、删除个人记录；查看/修改沿用 Memory 接口，评分仍需主动索要）
- [x] 步骤 23：第三阶段整体验收（scripts/acceptance_phase3.py 全链路 20/20 通过，记录见 [docs/ACCEPTANCE-PHASE3.md](docs/ACCEPTANCE-PHASE3.md)）

**第三阶段完成** ✅：Memory 确认闭环、复盘/分析/评分/模拟练习与成长轨迹全部实现并经真实链路验收。

#### 步骤 15 本地验证

运行快速开始里的初始化命令，为现有数据库增加 `users`、`chat_sessions` 和 `chat_messages`。登录后向 `POST /api/chat` 发送 `{"thread_id":"demo-session-1","message":"你好"}`，再用同一会话 Cookie 请求 `GET /api/chat/demo-session-1/history`。首次保存时由服务端将会话归到当前账号。读取不存在的会话或访问其他账号的会话会返回 `404`。

PostgreSQL 保存完整的用户提问与助手回复。LangGraph 检查点用于单轮中间状态，每轮会从已保存的历史恢复上下文。模型失败时返回 `502`，数据库不可用时返回 `503`。如果生成期间另一轮已更新同一个会话，后提交的请求返回 `409`，调用方可以重新发送该轮消息。进入聊天分析占位流程的输入会跳过保存。

#### 步骤 16 本地验证

运行快速开始里的初始化命令增加个人记忆表 `user_memory`。步骤 16 使用单独的审核入口，可以在 Swagger 的 `/docs` 中操作。先登录并发起一段包含明确沟通反馈的聊天，例如「我习惯在主持会议前先列要点」。

1. `POST /api/chat/{thread_id}/memory/candidates` 无需请求体。从这段会话提取一条候选，给出记录 `id`、`revision` 和审核提示。
2. `POST /api/memory/{memory_id}/confirm` 传 `{"revision":0}`。`revision` 使用你刚看到的版本号。
3. 如需拒绝，调用 `POST /api/memory/{memory_id}/reject`，可附上 `reason`。如需更正，调用 `POST /api/memory/{memory_id}/modify`，附上更新后的 `observation`，也可填写 `topic` 和 `reason`。更正后会生成一条待确认的个人学习案例，历史中保留原观察和反馈。
4. `GET /api/memory/{memory_id}` 读取当前草稿或审核状态。`GET /api/memory` 查看已确认记录及修改历史。后续聊天再次明示相关主题时，会选用本人该主题最新的已确认观察。

草稿和版本保存在 PostgreSQL。审核图用 `interrupt()` 产出确认提示，用 `Command(resume=...)` 接收用户决定。服务重启后可以从草稿重建暂停点。个人记忆由会话 Cookie 对应的账号访问。

#### 步骤 17 本地验证

登录后用同一个 `thread_id` 完成一次聊天，再发「帮我复盘这次聊天」。`POST /api/chat` 返回结构化的 `review`，写入成功时包含 `id` 和 `created_at`。调用 `GET /api/chat/{thread_id}/reviews`，应读回同一个 `id`。数据库里 `chat_reviews.source_revision` 对应复盘轮提交后的会话版本。符合条件时，响应也会带出待确认的 `memory_candidate`。

### 第四阶段：MCP 与持续学习

- [x] 步骤 24：独立 MCP 工具服务
- [x] 步骤 25：LangGraph 接入 MCP 工具，保留本地调用
- [x] 步骤 26：公共经验案例库与授权、脱敏、人工审核
- [x] 步骤 27：知识缺口补充、人工审核与发布

#### 步骤 24 本地验证

在项目根目录配置 MCP 客户端，以 `uv` 为启动命令，参数为 `run --locked python -m mcp_server`。客户端会通过标准输入输出连接独立进程。该进程直接使用已有的 PostgreSQL 和 `.env` 配置。

- `query_communication_knowledge` 输入 `topic`，返回命中状态、知识片段及来源。
- `query_confirmed_memory` 输入 `utterance`，只返回与本次发言相关的已确认观察。查询个人记忆时，由受信任的启动方在命令末尾加 `--user-id <归属标识>`。同一进程只服务此用户，未绑定用户时拒绝记忆查询。
- `record_knowledge_gap` 输入适合公开搜索的 `topic`。仅在内部知识和外部搜索均未命中时写入。相同主题的待处理缺口会去重。

```powershell
uv run --locked --offline pytest tests/test_mcp_server.py -q
```

测试通过独立子进程验证 MCP 握手和工具发现。工具调用测试使用模拟外部服务和本机隔离数据库。

#### 步骤 25 切换工具调用方式

默认使用进程内工具。要在聊天中启用 MCP，在项目根目录的 `.env` 中设置 `TOOL_BACKEND=mcp` 并重启后端。后端按需启动并关闭本地 MCP 子进程。切回进程内调用时设为 `TOOL_BACKEND=internal`。

两个模式共用工具名称、知识来源格式和外部搜索条件。MCP 模式下，聊天入口把会话的用户归属绑定到记忆查询子进程。确认内外检索都未命中之后，工作流才请求记录缺口。MCP 服务在写入前独立复核，因此这条少见路径会再次检索。MCP 连接或返回格式异常时回退到相应的进程内调用。

```powershell
uv run --locked --offline pytest tests/test_mcp_chat.py -q
```

对照测试覆盖知识命中、公开搜索接管、双未命中记录缺口和 MCP 连接故障，并通过本机 PostgreSQL 验证两种模式向聊天注入的已确认记忆一致。

#### 步骤 26 公共经验案例

在项目根目录运行初始化命令创建案例表。案例提交、审核和撤回由可访问本机项目与数据库的受信任操作者执行。

```powershell
uv run python -c "from app.core.db import init_db; init_db()"
```

1. 用户先通过个人 Memory 的修改及确认流程得到 `confirmed` 的 `learning_case`，记录其 ID 与当前 `revision`。
2. 用户准备并授权一份 12～400 字的 UTF-8 摘要，只写可独立理解的沟通方法，去掉姓名、组织、地点、联系方式、可识别的组合信息和私人对话原文。提交方核对后提交。下面的 ID、归属和版本号需替换为实际值。

   ```powershell
   uv run python -m scripts.public_cases submit "MEMORY_ID" --user-id "demo-user" --revision 2 --summary-file "summary.txt" --consent --deidentified
   ```

3. 审核者通过 `pending` 查看授权的摘要，检查内容价值和残余识别风险，再选择 `approve` 或 `reject`。通过时使用当前 Embedding 模型向量化。

   ```powershell
   uv run python -m scripts.public_cases pending
   uv run python -m scripts.public_cases approve "CASE_ID" --verified-deidentified
   uv run python -m scripts.public_cases reject "CASE_ID"
   ```

4. 用户可撤回授权。删除原个人记忆时，关联公共案例也会删除。

   ```powershell
   uv run python -m scripts.public_cases withdraw "CASE_ID" --user-id "demo-user"
   ```

聊天只把相关的已批准摘要交给建议节点作备选思路。个人记忆原文与归属信息留在原表。测试使用本机隔离数据库和离线替身，运行 `uv run --locked --offline pytest tests/test_public_cases.py -q` 验收。

#### 步骤 27 知识库持续完善

运行 `init_db()` 创建补充资料表。具备本机项目和数据库访问权限的操作者可按下列流程补齐缺口。

1. 查看待补充缺口。选择一条缺口，准备一份 UTF-8 Markdown 或纯文本，写明与缺口相关、可核实的沟通建议。使用 `--source-url` 记录外部来源，或使用 `--local-source` 记录可信的本地资料名称。下列数字为示例，以命令输出的实际 ID 为准。

   ```powershell
   uv run python scripts/list_gaps.py --open
   uv run python -m scripts.knowledge_supplements stage 1 "summary.md" --source-url "https://example.org/communication"
   ```

2. 审核人查看数据库中的资料快照，核对来源、准确性、适用范围和与缺口的对应关系，并检查隐私与引用。确认后记录审核人。修改文件后重新暂存，取得新的资料 ID。

   ```powershell
   uv run python -m scripts.knowledge_supplements show 1
   uv run python -m scripts.knowledge_supplements approve 1 --reviewer "审核员"
   ```

3. 发布已审核资料。此操作调用当前 Embedding 模型，并在同一个数据库事务里写入文档、向量和发布记录，将缺口标为 `resolved`。发布失败时审核记录保留，缺口仍为 `open`，可重试。

   ```powershell
   uv run python -m scripts.knowledge_supplements publish 1
   ```

检索使用现有知识查询工具。资料来源、审核人和发布文档可通过 `knowledge_supplements` 记录追溯。外部来源由命令参数或文档元数据声明，普通目录导入以操作者确认的本地来源为准。

离线验收使用 `uv run --locked --offline pytest tests/test_knowledge_supplements.py -q`。

### 第五阶段：部署与完善

- [x] 步骤 28：后端 Docker 打包文件
- [x] 步骤 29：Docker Compose 联动 PostgreSQL
- [x] 步骤 30：容器化前端对接
- [x] 步骤 31：日志与异常完善
- [x] 步骤 32：接口与端到端测试
- [x] 步骤 33：安全检查

#### 步骤 28 构建和验证后端镜像

在项目根目录使用可运行 Linux 容器的 Docker 引擎构建。镜像使用 Python 3.12 slim 和 `uv.lock`，以普通用户运行 FastAPI，容器端口为 `8000`。

```powershell
docker build -t talkmate-backend:local .
docker run --rm -p 127.0.0.1:18000:8000 talkmate-backend:local
```

看到 Uvicorn 启动后，从另一个终端验证接口。

```powershell
Invoke-RestMethod http://127.0.0.1:18000/health
```

健康检查访问 FastAPI 的 `/health`。运行聊天或知识库命令时，通过容器环境变量或 `docker run --env-file .env` 提供已有配置。此时 `DATABASE_URL` 要指向容器可访问的 PostgreSQL。密钥文件由构建上下文排除。

Linux 镜像构建与容器健康检查已随步骤 29 验证。

#### 步骤 29 用 Docker Compose 启动后端和 PostgreSQL

启动 Docker Desktop 的 Linux 引擎。在项目根目录的 `.env` 填写 `TALKMATE_POSTGRES_PASSWORD`，作为这套容器数据库的独立密码。Compose 使用现有的模型和搜索配置，后端通过 `postgres:5432` 连接内部数据库。直接在 Windows 上运行后端时，仍用 `.env` 中的 `DATABASE_URL`。

```powershell
docker compose config --quiet
docker compose up --build --wait --wait-timeout 120
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/health
docker compose exec backend python -c "from app.core.db import check_connection; print(check_connection())"
```

PostgreSQL 通过健康检查后，后端先初始化业务表，再启动 FastAPI。连库检查成功时打印 `OK`。后端默认在本机 `8000` 端口提供服务，可用 `.env` 的 `TALKMATE_BACKEND_PORT` 调整本机端口。

容器数据库从空库初始化，数据保存在 `talkmate_postgres_data` 命名卷中。用 `docker compose down` 停止这套服务并保留数据，用 `docker compose up --wait` 可再次启动。

#### 步骤 30 用 Nginx 容器部署前端

前后端位于同一仓库，`frontend/` 目录下包含 Vue 3 + TypeScript 前端工程与多阶段 `Dockerfile`。

**本地联调前端**：

```powershell
cd frontend
npm ci
npm run dev
```

**容器化联合部署**（在仓库根目录执行，由 Docker 多阶段构建前端并联动后端与 PostgreSQL）：

```powershell
docker compose -f docker-compose.yml -f docker-compose.frontend.yml up --build --wait --wait-timeout 120
```

在浏览器打开 `http://127.0.0.1:8080/talkmate`。Nginx 托管前端页面，并把 `/talkmate-api/` 下的请求转发给后端。叠加配置会把后端 `CORS_ORIGINS` 收紧为该端口的 `127.0.0.1` 和 `localhost`，并在 `TRUSTED_PROXY_IPS` 中允许 Docker 内网代理转发真实客户端 IP。如果 `8080` 已被占用，在 `.env` 修改 `TALKMATE_WEB_PORT` 后用同一条 Compose 命令启动。

> **生产部署提示**：对外部署时务必使用 HTTPS，并在 `.env` 中设置 `AUTH_COOKIE_SECURE=true`、`EXPOSE_DOCS=false`，以及将 `TRUSTED_PROXY_IPS` 严格限定为实际反向代理所在地址或网段。

```powershell
Invoke-RestMethod http://127.0.0.1:8080/talkmate-api/health
docker compose -f docker-compose.yml -f docker-compose.frontend.yml ps
```

#### 后端并发与 Uvicorn worker

镜像保留 `PYTHONDONTWRITEBYTECODE=1`，运行时导入源码不会尝试写入 `.pyc` 文件。默认启动一个 Uvicorn worker。聊天接口是同步的，等待串行 LLM 调用期间会占用一个线程令牌。当前默认每个进程有 40 个线程令牌，由同步接口和同步依赖共享。实际能同时处理的聊天数还受模型限流和数据库连接数影响。 [Starlette 线程池说明](https://starlette.dev/threadpool/)

当前分析追问的材料保存在处理请求的 worker 内存中。下一轮落到其他 worker 时可能丢失这份上下文，使用完整聊天功能时建议保持单 worker。测试多进程启动时，可在镜像名后覆盖启动命令，再按上文验证 `/health`。每个 worker 的 PostgreSQL 连接池上限为 8，两个 worker 合计最多 16 条池连接。 [FastAPI 多 worker 部署说明](https://fastapi.tiangolo.com/deployment/server-workers/)

```powershell
docker run --rm -p 127.0.0.1:18000:8000 talkmate-backend:local `
  python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2 --no-access-log
```

#### 步骤 31 查看请求日志与接口错误码

TalkMate 应用日志以单行 JSON 输出，通过 `X-Request-ID` 关联请求耗时、模型调用和供应商返回的 token 用量。接口响应格式和错误排查方式见 [API 错误码与日志](docs/API-ERRORS.md)。

#### 步骤 32 运行离线接口与 Agent 验收

在项目根目录运行下面的命令。验收脚本读取 `.env` 的 `DATABASE_URL`，需要本机 PostgreSQL 可达。模型、向量化和网页搜索使用离线替身，数据库写入在测试事务结束后回滚。

```powershell
uv run --locked --offline python -m scripts.acceptance_phase5
```

验收覆盖接口校验、故障响应和 CORS，以及复盘存档与记忆确认、分析评分与模拟练习存档、知识检索与历史读回。出现失败、跳过或外部 Python 网络尝试时，脚本返回非零退出码。上述用例也随全量 `pytest` 执行。

#### 步骤 33 安全检查与会话存档清理

密钥轮换、SQL 和工具边界、按用户与会话预览和确认删除存档的命令见 [安全检查](docs/SECURITY.md)。

### 性能优化（docs/PERF-BACKLOG.md）

- [x] 性能1：查询向量缓存（`embed_query`，lru_cache 256 条）——知识检索与公共案例检索共用一次向量化，同一轮不再重复 embed；
- [x] 性能2：模拟进行中的动作由程序判定，结束指令排除否定、疑问和引述，短结束指令按整句匹配，「重新开始」按句首匹配。普通 continue 轮在模拟节点只调用一次角色生成。问题解决的信息充分性判断并入意图识别（无记忆轮为意图识别和生成，最多两次调用）。
- [x] 性能3：psycopg_pool 进程级连接池替换短连接；聊天读阶段（历史/记忆/摘要/轨迹/进行中练习）经 connection_scope 共享一次连接获取，一轮普通聊天固定 2 次（读 1 + 提交 1，有集成计数测试）。摘要/轨迹两条 chat_scores 查询已共享同一连接；按意图延迟加载需改图结构，暂缓；
- [x] 性能4：沿用 `internal` 默认工具后端，离线回归验证默认配置的工具调用零 MCP 子进程启动。显式设置 `TOOL_BACKEND=mcp` 可演示 MCP。
- [x] 性能5：追问时的分析材料按用户和会话暂存，30 分钟失效，最多 1,000 条。分析节点读取该材料，普通聊天提示词使用会话消息。
- [x] 性能6：会话快照默认读取最近 30 条，普通聊天模型输入上限为 30 条对话消息和 1 条系统提示。历史接口仍返回完整记录。
- [x] 性能7：知识与公共案例检索每批读取最多 500 条，并从所有兼容候选中选出最高分结果。有效的新向量入库时归一化，已有向量按原格式兼容读取。运行 `init_db()` 以更新现有数据库的字段和索引。
- [x] P2-1：`GET /api/chat/{thread_id}/{reviews|analyses|scores|simulations}` 支持 `limit` 和 `offset`。默认最新 50 条，`limit` 可设为 1～100，`offset` 默认 0。第二页可传 `?limit=50&offset=50`，返回体为 JSON 数组。
- [x] P2-2：已确认的个人记忆加部分索引，覆盖用户、主题和同主题最新记录的排序。运行 `init_db()` 更新已有数据库。
- [x] P2-3：为成长轨迹的评分和模拟练习查询新增用户与创建时间的组合索引，个人记忆沿用已有的更新时间索引。运行 `init_db()` 更新已有数据库。
- [x] P2-4 网页搜索在每个进程中复用 Tavily HTTP 客户端和连接池，进程退出时关闭客户端。
- [x] P2-5 部署说明补充单 worker 的并发限制、多 worker 启动命令和分析追问的上下文限制。
- [x] P2-6 分析、评分和模拟复盘在本轮节点内复用相同的对话文本，各流程沿用原有材料范围。
- [x] P2-7 材料充分时，分析节点一次调用返回可行性和结构化结论。结论缺失、来源不符或追问后仍需有限分析时补一次生成。聊天复盘按程序检查材料，随后一次生成。
- [x] P2-8 PostgreSQL 集成测试复用连接和初始化结果，每个普通用例末尾回滚，事务失败在保存点内隔离。

第二～第五阶段的开发交接说明见 [docs/HANDOFF-PHASE2-5.md](docs/HANDOFF-PHASE2-5.md)。

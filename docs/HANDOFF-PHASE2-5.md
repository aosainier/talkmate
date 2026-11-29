# TalkMate 交接开发说明（第二～第五阶段）

> **使用方式**：本文档交给 AI 助手（ChatGPT）逐步执行。
> **铁律：一次只做一步。每步完成后运行测试、汇报结果，等用户确认后再进入下一步。**
> 用户会定期把代码交给另一位 AI（ZCode）复查，复查标准见文末第 6 节。

---

## 0. 项目现状（开始前必读）

### 0.1 技术栈与环境

| 项 | 值 |
|---|---|
| 项目路径 | `D:\It\pythoncode\talkMate`（git 已初始化，尚未有过提交） |
| OS / Shell | Windows 11 / Git Bash |
| Python | 3.12.16，由 uv 管理，位于 `D:\It\uv\python`；项目虚拟环境在 `talkMate\.venv` |
| 运行命令 | 一律在项目根目录用 `uv run ...`（如 `uv run pytest`、`uv run uvicorn app.main:app --reload`） |
| Web 框架 | FastAPI + pydantic-settings，应用工厂模式（`create_app`） |
| Agent 框架 | LangGraph 1.x + langchain-openai |
| LLM | DeepSeek 系模型，经**阿里云百炼** OpenAI 兼容端点接入：`https://dashscope.aliyuncs.com/compatible-mode/v1`，当前模型 `deepseek-v4.1-flash` |
| PostgreSQL 19 | 已装在 `D:\It\Post`（Windows 服务 `postgresql-x64-19`，端口 5432），**尚未接入项目** |
| 密钥 | 只存在于项目根 `.env`（已被 .gitignore 排除）；配置字段用 `SecretStr` |
| 前端（第五阶段） | 用户计划直接改 `D:\It\javacode\RuoYi\RuoYi-Vue3-master`（只用其 Vue 前端，Java 后端弃用） |

### 0.2 现有代码结构（第一阶段成果）

```
talkMate/
├── app/
│   ├── main.py              # FastAPI 入口：/health + CORS + 挂载聊天/Memory 路由
│   ├── api/
│   │   ├── chat.py          # POST /api/chat + history/reviews/analyses/scores/simulations 读取端
│   │   └── memory.py        # Memory 候选提取、确认/拒绝/修改、已确认列表
│   ├── core/
│   │   ├── config.py        # Settings（.env 读取，SecretStr；database_url/tavily_api_key）
│   │   ├── db.py            # PostgreSQL 连接 + init_db 建表（advisory lock，幂等）
│   │   └── llm.py           # get_llm()：全项目唯一 LLM 客户端工厂（lru_cache 单例）
│   ├── agent/
│   │   ├── state.py         # ChatState：messages/intent/next_action + 各功能负载字段
│   │   ├── intent.py        # 7 类意图、IntentResult、classify_intent（含兜底、感知进行中模拟）
│   │   ├── judgments.py     # 节点内小判断：信息充分性 / 情绪支持策略（含兜底）
│   │   ├── memory.py        # Memory 候选提取（证据须引用用户原话）+ interrupt 审核图
│   │   ├── review.py        # 聊天复盘（REQ-03）：标准/深度/仅内容/降级
│   │   ├── analysis.py      # 沟通表现分析（REQ-04）：双来源 + 可行性分流（含评分入口）
│   │   ├── scoring.py       # 沟通评分（REQ-05）：单次/长期、程序闸门、schema 从宽
│   │   ├── simulation.py    # 模拟练习（REQ-06）：预设/自定义场景、双模式、场景化复盘
│   │   ├── nodes.py         # 意图节点、各工作流节点、路由函数
│   │   ├── tools.py         # RAG 知识查询 + Tavily 同主题兜底 + 缺口记录 + 时间
│   │   └── graph.py         # build_graph() + get_chat_graph()（进程级单例）
│   ├── chat/store.py        # 会话持久化（归属校验、revision 并发控制）+ 复盘/分析/评分/模拟练习存档
│   ├── memory/store.py      # 用户 Memory 存取（按 user_id 隔离、修订历史）
│   └── rag/
│       ├── loader.py / chunker.py        # 文档读取与切分
│       ├── embedder.py                   # 百炼 text-embedding-v3（分批≤10）
│       ├── store.py                      # 入库（幂等）+ 向量检索 + 知识缺口
│       └── web_search.py                 # Tavily REST 直连（未命中兜底）
├── data/knowledge/          # 种子知识文档（3 篇 5 条，已入库）
├── tests/                   # 141 个离线测试 + 本机 PG 集成测试
├── conftest.py              # FakeLLM/FakeEmbedder + 全部 patch 覆盖
├── scripts/                 # ingest_knowledge / search_knowledge / list_gaps / try_llm
└── .env.example             # 配置模板
```

### 0.3 图的当前拓扑

```
START → intent ──┬─(问题解决)→ problem_check ─(信息不足:只回澄清问题)→ END
                 │                    └(信息足够)→ problem_solving ⇄ ps_tools(ToolNode)
                 │                                      └(无工具调用)→ END
                 ├─(探索引导)→ explore_guide → END
                 ├─(情绪倾诉)→ emotional_sharing → END   （内部先判断纯共情/共情+轻建议）
                 ├─(普通交流)→ normal_chat → END
                 ├─(聊天分析)→ chat_analysis ─(request=analysis)→ 六维度分析（REQ-04）
                 │             └(request=scoring)→ 单次/长期评分（REQ-05，步骤19）
                 ├─(聊天复盘)→ chat_review → END
                 └─(模拟练习)→ simulation → END（REQ-06：开始/继续/教练/切换/结束+场景化复盘）
```

- **会话事实源（重要，受控设计偏离）**：PostgreSQL 是唯一事实源。每轮请求流程：
  从 `chat_messages` 读已提交历史 → 重建消息列表（含主题命中的已确认 Memory 注入
  `confirmed_memory`）→ 用一次性 run_id 调图（工具循环仍走 checkpointer，用完即删）→
  `append_turn` 校验归属和 revision 后落库。checkpointer 不再承载跨轮记忆。
- 工具循环：模型返回 tool_calls → 条件边 → ToolNode 执行 → 结果回填 → 模型继续。
  知识库未命中时由**程序**在 problem_solving 节点强制发起同主题外部搜索
  （模型不能自由决定搜索任意内容，REQ-09 顺序由代码保证）。

### 0.4 必须遵守的开发纪律（含本项目踩坑记录，违反会被复查打回）

1. **离线测试原则**：单元测试绝不调用真实 LLM API。当前基线：`uv run pytest` 全量 **约 1 秒**。如果跑出十几秒以上，说明测试联网了，必须修。
2. **新增任何调用 `get_llm` 的模块**，必须在 `conftest.py` 的 `make_fake_llm` 里补一行 `monkeypatch.setattr("app.agent.<新模块>.get_llm", ...)`。因为 `from ... import get_llm` 会在每个模块持有独立引用，漏 patch 的模块会绕过 FakeLLM 直连真实 API。
3. **测试具体分支时必须显式预设意图**（FakeLLM 默认意图是"普通交流"），否则测试会静默走错分支。
4. **所有 LLM 判断必须有程序兜底**：结构化输出失败/超时 → 降级到保守行为（意图→普通交流、信息判断→直接回答、情绪策略→纯共情）。图不允许因模型异常而崩。
5. **关键流程程序控制**（说明书约束 #6/#7）：数据保存、用户确认、权限校验由代码分支决定，不交给 LLM 自由发挥。
6. **敏感信息只进 `.env`**，配置字段用 `SecretStr`；`.env.example` 只放占位符。API key / 数据库密码绝不硬编码、绝不进 git。
7. **依赖纪律**：不为炫技引入依赖。每个新依赖在提交说明里写清"为什么需要"。
8. **Windows 坑**：curl 命令行直接传中文会损坏 UTF-8 请求体（测接口用 Python httpx 或 `curl -d @文件.json`）；Windows 注册表系统代理会让 httpx 走代理超时，LLM 客户端已用 `trust_env=False` 直连（见 `app/core/llm.py`），新增 HTTP 客户端时注意同样问题。
9. **LangGraph 坑**：`add_conditional_edges` 的 path_map 键必须是**路由函数的返回值**；`graph.nodes` 包含框架的 `__start__` 伪节点。
10. **文档同步**：每个模块文件头用中文 docstring 说明业务目的；每完成一步更新 README 的进度清单；每步一个 git commit（信息格式：`步骤N: 简述`）。
11. **已知限制（顺手改进的候选，不强制本阶段修）**：意图识别只看最后一条人类消息（澄清对话中用户补充信息会被误判为探索引导）；每次请求串行多次模型调用导致响应数十秒级。

---

## 1. 决策点（D1~D4 已拍板，后续新决策仍须先问用户）

- **D1（已定 c）**：不装 pgvector。embedding 存 JSONB，Python 端算余弦；表结构已按可迁移设计（`embed_model`/`dim` 列过滤）。
- **D2（已定）**：Embedding 用百炼 `text-embedding-v3`（1024 维），复用现有端点与 key。
- **D3（已定）**：外部搜索用 Tavily，httpx 直连 REST（未引入 SDK），key 在 `.env` 的 `TAVILY_API_KEY`。
- **D4（已定）**：库名 `talkmate`，连接串在 `.env` 的 `DATABASE_URL`（SecretStr）。
- **设计决策记录（2026-11-28 验收时确认）**：
  1. 会话事实源 = PostgreSQL，checkpointer 仅作单轮工具循环暂存（认可，见 0.3）。
  2. Memory 候选恢复 REQ-08 的"自动提取"：主触发点 = 会话结束复盘时（随步骤 17 实现）；
     情绪倾诉会话不自动触发；同一会话版本去重（复用 find_proposal）；确认闸门不变；
     现有手动提取接口保留并存。
- **步骤 19 设计决策（实现前经用户逐项确认）**：
  3. 评分入口 = 聊天分析意图内的程序分流（可行性判断新增 request/score_mode 字段），
     REQ-02 的 7 类意图清单不变；
  4. 长期评分数据源 = 该用户跨会话的已存档单次评分（scope=single），至少 3 次才可评，
     不足时程序直接拒绝并说明（不调模型编分数）；摘要由 API 层注入，节点不碰库；
  5. 分数制 = 1~5 整数；综合分为维度均分，由程序计算。
- **步骤 20 设计决策（实现时按既有模式拍板，验收时可调整）**：
  6. 模拟练习按会话作用域：每个会话同一时间最多一个进行中的练习
     （simulations 表 partial unique index 兜底）；匿名会话可用
     （user_id 可空，与 chat_sessions 同构）；进行中配置由 API 层按会话注入；
  7. 进行中要求换场景由程序拒绝（先「结束练习」再开始新的），不自动覆盖旧练习；
     沉浸模式中求建议不跳出角色，由程序引导回复「切换教练」，两种模式随时互切；
  8. 结束练习的场景化复盘存 simulations.review（不改 chat_reviews 的 mode CHECK）；
     模拟轮发言正常落库（append_turn），复盘材料即会话历史；
  9. 配置/动作/模式沿用步骤 19 的"schema 从宽 + 程序收紧"：自由文本 + 白名单归一
     （未知动作回落"继续对话"，未知场景回落预设关键字或自定义，未知模式回落沉浸）。
- **步骤 21 设计决策（实现时按既有模式拍板，验收时可调整）**：
  10. 跟进判断只在确有主题相关历史观察时运行（程序前置条件，新用户零额外模型调用）；
      策略作用于问题解决路径（主建议通道），复盘/模拟复盘的提示词已含温和约束；
      不新增表、不新增意图，历史素材复用 REQ-08 的已确认 Memory（含对建议的
      反馈与实际尝试结果，随步骤 16/17 的提取流程积累）。
- **步骤 22 设计决策（实现时按既有模式拍板，验收时可调整）**：
  11. 成长轨迹 = 聊天分析入口第三种 request 分支（trajectory），纯程序渲染零模型生成；
      数据由 API 层按用户注入（load_growth_timeline：已确认 Memory + 全部存档评分 +
      全部模拟练习；复盘文字不入轨迹，避免刷屏）；删除权先覆盖 user_memory 记录
      （DELETE /api/memory/{id}），评分/复盘/模拟存档的批量删除归入步骤 33
      安全清单（用户数据删除权端到端）一并处理。

- **D1 pgvector 安装方案**：本机是 Windows 原生 PG19（无 Docker）。三选一：
  - (a) 找 pgvector 的 Windows 预编译包装进现有 PG19（有版本匹配风险）；
  - (b) 安装 Docker Desktop，用 postgres+pgvector 官方镜像跑数据库容器；
  - (c) **起步推荐**：先不用 pgvector——embedding 存 JSONB/float 数组，Python 端算余弦相似度（知识库万条以内性能足够），表结构设计成以后可平滑迁到 pgvector。
- **D2 Embedding 模型**：推荐继续用百炼兼容端点的 `text-embedding-v3`（1024 维），与现有 key 通用；需用户确认（百炼控制台开通）。
- **D3 外部搜索服务**：Tavily（免费额度、需注册 key、国内可直连）/ 博查（国内付费）/ duckduckgo-search 库（免费无 key、国内连通不稳）。推荐 Tavily，需用户注册并给 key。
- **D4 数据库连接**：数据库名建议 `talkmate`，需要用户提供 postgres 密码写入 `.env` 的 `DATABASE_URL`（只写 .env，不进 git）。

---

## 2. 第二阶段：RAG 与知识检索（步骤 8~14）✅ 已完成并通过验收（2026-11-28）

> 目标（说明书）：Agent 能检索内部知识库，判断检索结果相关性，不足时外部搜索，并记录知识缺口。
> 外部搜索结果**不得未经审核直接入库**（REQ-09）。
> 遗留小项：knowledge_gaps 的 source 值 "tavily" 建议改为语义化名称（如 web_fallback）；
> 旧迁移表 knowledge_chunks_step8 可在二阶段收尾时删除。

### 步骤 8：PostgreSQL 接入

- 安装 `psycopg[binary]`（v3，直接 SQL，先不引 ORM；表多了再评估 SQLAlchemy Core）。
- `config.py` 增加 `database_url: str`（默认空，从 `.env` 读）。
- 新建 `app/core/db.py`：连接管理（简单连接池即可）+ `init_db()` 建表。
- 建库脚本/说明：`CREATE DATABASE talkmate`（用户用 psql 或 pgAdmin 执行一次）。
- 测试：DB 连接测试（连本机 PG 属本地资源，允许在测试中跑；连不上时 skip 并给出清晰提示）。
- **验收**：`uv run pytest` 通过；`uv run python -c "from app.core.db import check_connection; print(check_connection())"` 打印 OK。

### 步骤 9：文档读取与切分

- 新建 `app/rag/loader.py`：读取 `data/knowledge/` 目录下的 `.md`/`.txt` 文件（自带简单 front-matter：标题/分类）。
- 新建 `app/rag/chunker.py`：按标题和段落切分，块目标 300~500 字、重叠 50 字。可用 `langchain-text-splitters` 的 RecursiveCharacterTextSplitter，也可手写（二选一，说明理由）。
- 在 `data/knowledge/` 放入种子文档：把现有 `tools.py` 里 `_KNOWLEDGE` 的 5 条知识写成 markdown 文档（内容迁移，不要丢）。
- **验收**：对任一种子文档跑切分函数，输出块数与首尾内容预览；写 2~3 个切分测试（空文档、超长段落、正常文档）。

### 步骤 10：Embedding 与入库

- `config.py` 增加 `embedding_model`（默认按 D2 结论）。
- 新建 `app/rag/embedder.py`：用 `langchain_openai.OpenAIEmbeddings`（base_url 同百炼兼容端点；注意百炼 embedding 单批上限 10 条，要分批）。
- 新建 `app/rag/store.py`：`ingest_directory()` 读文档→切分→embed→写 `knowledge_chunks` 表；表结构含 `document_id, chunk_index, content, embedding, metadata`；重复 ingest 按 (document_id, chunk_index) 幂等覆盖。
- 提供 `scripts/ingest_knowledge.py` 命令行入口。
- 测试：切分与入库逻辑用假 embedder（返回固定维度向量）离线测；真实 embedding 调用放 `scripts/` 手动验证。
- **验收**：真实跑一次 ingest，库里能看到 5 条种子知识对应的块与向量。

### 步骤 11：向量检索

- `app/rag/store.py` 增加 `search_knowledge(query: str, top_k=4) -> list[SearchHit]`：query embed → 余弦相似度 → top_k（按 D1 结论决定是 SQL 端 pgvector 还是 Python 端计算）。
- 命中分与阈值常量放进 config 或模块常量，写明默认值的依据。
- 测试：用固定向量数据验证相似度排序正确（离线）。
- **验收**：脚本查询"怎么避免冷场"能召回种子知识对应条目且排序合理。

### 步骤 12：替换知识查询工具（含相关性判断）

- `app/agent/tools.py` 的 `query_communication_knowledge` 改为：调 `search_knowledge` → 对结果做**相关性判断**（相似度阈值为主；低于阈值视为"知识库暂无相关内容"）。函数签名与 docstring 对模型的说明不变——工具是接口、实现可替换。
- 保留：查无结果时返回明确"暂无"文案（模型据此转自身知识并说明局限，现有行为不变）。
- 测试：更新/新增 FakeLLM 无法覆盖的 DB 检索测试（本地 PG）+ 工具层离线测试（mock store）。
- **验收**：完整测试套件通过；手动冒烟"冷场怎么办"的回答引用了知识库条目。

### 步骤 13：外部搜索

- 按 D3 结论接入（如 Tavily：`tavily-python`，key 放 `.env` 的 `TAVILY_API_KEY`）。
- 新建 `app/rag/web_search.py`：`search_web(query, max_results=5) -> list[SearchHit]`（含标题/链接/摘要），超时与异常返回空列表并记录日志。
- 作为**新工具** `search_web_resources` 注册进 `PS_TOOLS`，系统提示词补充使用规则（内部知识库查不到再搜，引用时给出来源链接）。
- 测试：离线（mock 搜索函数）；真实搜索手动验证。
- **验收**：问一个知识库没有的问题，观察模型先查库（未命中）再搜索、回答带来源。

### 步骤 14：知识缺口记录

- 新表 `knowledge_gaps(id, question, source, status(open/resolved), created_at)`。
- 触发点：知识检索未命中 **且** 外部搜索也无可用结果时记录（在工具层实现，程序控制）。
- 提供 `scripts/list_gaps.py` 查看。
- **验收**：故意问一个两边都查不到的问题，gap 表多一行记录。

---

## 3. 第三阶段：Memory 与业务功能（步骤 15~23）✅ 已完成并通过整体验收（2026-11-29）

> 每步仍遵循"一次一步、先测后行"。这一阶段开始引入 `user_id` 概念，**所有用户数据必须按 user_id 隔离**（说明书约束 #8）。
> 验收记录见 [ACCEPTANCE-PHASE3.md](ACCEPTANCE-PHASE3.md)；可重复脚本 `scripts/acceptance_phase3.py`。

- **步骤 15 持久化会话** ✅ 已完成（实现为 DB 唯一事实源，见 0.3 设计决策记录）。
- **步骤 16 用户长期 Memory** ✅ 已完成（含 interrupt 审核图、证据校验、修改→学习案例）。
- **步骤 17 聊天复盘** ✅ 已完成。新增意图"聊天复盘"的真实实现节点：标准复盘 5 项（REQ-03）；
  深度复盘（表达习惯/情绪变化/交流逻辑）；用户只要求总结内容时不做能力评价；复盘结果可存档。
  **并实现 Memory 自动提取（决策记录第 2 条）**：
  用户明确表示结束聊天 → 生成复盘 → 对该会话自动提取候选观察 → 与复盘一并展示 → 用户确认后保存。
  护栏：情绪倾诉为主的会话不自动触发；同一会话版本去重（复用 find_proposal）；
  复盘读历史一律从 DB（chat_messages）取，不从 checkpointer 取。
  存档已在实际 `talkmate` 库验收，写入后的复盘可通过列表接口读回，来源版本与已提交的复盘轮一致。
- **步骤 18 沟通表现分析** ✅ 已完成（app/agent/analysis.py + chat_analysis 节点 + chat_analyses 存档表 + GET /chat/{id}/analyses）。
  实现要点：可行性判断先分来源（本会话/外部粘贴）并判定材料充分性；材料不足回一条带
  `【分析需要背景】` 标记的追问，用户坚持则注入内存暂存的材料做**有限分析**
  （`_PENDING_ANALYSIS_MATERIAL`，仅内存、重启即丢——外部原文不落库的落地方式）；
  六维度只列有依据的，无依据发现被程序剔除，主观推测独立标注，不臆测对方想法；
  可行性故障降级为普通文本分析。遗留小项：`_PENDING` 为进程内存，多实例部署时需改集中存储。
  步骤 18 本地验证：同一 thread 先发一段模糊外部聊天（应收到追问），再回复"直接分析"
  （应得到 limited=true 的结论并存档），GET analyses 读回一致，history 保持为空。
- **步骤 19 动态评分** ✅ 已完成（app/agent/scoring.py + 分析节点内评分分流 + chat_scores 存档表 + GET /chat/{id}/scores）。
  实现要点：评分请求归入"聊天分析"意图，可行性判断加 request/score_mode 分流（7 类意图不变，见设计决策 3~5）；
  单次评分材料不足时先邀请补充；长期评分的数据门槛由程序检查（score_history ≥ 3 次已存档单次评分，
  不足直接拒绝、不调模型）；维度白名单、越界分数截断、无依据剔除、同维度去重、综合分均分全部程序强制；
  人格/情商类维度由维度白名单在程序层剔除。**schema 从宽 + 程序收紧**：评分 schema 不用 Literal/min_length
  约束模型（冒烟实测真实模型解析失败率不低，失败即整次降级），维度用自由文本经白名单匹配归一、
  分数用数值经截断取整；结构化失败或过滤后无有效项才降级为文字点评（不给分数、不入档）。
  API 层每轮为具名用户注入跨会话单次评分摘要（load_score_digest，最近 10 条，与 confirmed_memory 同模式）；
  评分轮不写会话消息（与分析同源），结论只存档（含分项证据），纯评分会话由存档层补建骨架。
  步骤 19 本地验证：真实模型 + 本机库端到端——单次评分返回分项证据与程序综合分；只有 1 次单次评分时
  长期请求被程序拒绝；在三个会话积累 3 次单次评分后，长期评分成功且引用历史记录；GET scores 读回一致。
- **步骤 20 模拟聊天练习** ✅ 已完成（app/agent/simulation.py + simulation 节点替换 not_available 兜底 + simulations 表 + GET /chat/{id}/simulations）。
  实现要点：意图=模拟练习进入真实实现节点；开始时模型提配置提案（预设 6 场景/自定义背景角色目标），
  程序归一（build_config：场景类型白名单、模式归一、字段逐级兜底）；信息不足回程序场景菜单（零模型调用），
  提案故障按预设关键字兜底。进行中的配置由 API 层按会话注入（load_active_simulation），意图提示词附加判据
  使场景内发言仍归模拟练习；进行中每轮先做动作调度判断（continue/coach_advice/switch_mode/end/new_scenario，
  自由文本 + 程序归一，判断失败降级为角色内生成）；沉浸模式不跳出角色，求建议由程序引导「切换教练」；
  换新场景程序拒绝（先结束旧练习）；结束练习生成场景化复盘（对照目标、引用原话，建议程序截断 ≤2 条，
  材料过少只结束不复盘），存 simulations.review；每会话单活跃约束由 partial unique index 兜底；
  模拟轮发言正常落库，复盘材料即会话历史。设计决策见第 1 节第 6~9 条。
  步骤 20 本地验证：真实模型 + 本机库端到端——开始（生成具体人设与开场白）→ 两轮角色内对话 →
  切换教练 → 暂停拿建议（引用原话 + 替代示例句）→ 继续对话仍在角色内 → 结束练习生成针对性复盘 →
  GET simulations 读回（coach/finished/review 一致）。全程 7 轮意图均正确归入模拟练习，无误判。
- **步骤 21 改善建议与跟进** ✅ 已完成（app/agent/coaching.py + 问题解决节点接入跟进策略）。
  实现要点：REQ-07 基调（温和有依据、不刻意夸奖、不批评指责、不归咎不努力）写入问题解决
  提示词，始终生效；跟进判断以 API 层注入的主题相关历史观察（confirmed_memory，REQ-08 的
  已确认 Memory）为材料，判断当前问题是否反复出现，反复时按三种策略在生成提示词追加约束：
  adjust=换一种不同类型的做法（不重复旧建议）、explore=只回一个温和的原因探询（困难正常化、
  不堆建议）、break_down=拆一个本周可完成的小练习。沿用"schema 从宽 + 程序收紧"：strategy
  自由文本按别名白名单归一，未知回落 standard；判断失败降级 standard（普通建议路径）。
  设计决策见第 1 节第 10 条（程序前置条件：新用户零额外调用；不新增表/意图）。
  步骤 21 本地验证：真实模型 + 本机库端到端——会话 A 聊出反复问题（提前想话题仍没敢开口）→
  提取候选观察（topic=聚会开口）并确认 → 会话 B 明示主题词再现同类问题（旧方法已试过无效），
  观察注入后跟进判断命中，next_action=ps_generate:explore，回复只回一个温和的原因探询
  （"从进门到说出第一句话，最难的是哪一步"），困难正常化、不堆建议、不归咎，并如实说明
  知识库在该侧面无内容。两点行为边界（实测记录备查）：主题注入沿用步骤 16 的字面匹配设计
  （用户再次明示主题词才触发，语义匹配列为后续增强候选）；大而笼统的目标可能被意图层归入
  "探索与引导"（REQ-01 模糊表达流程），break_down 策略主要作用于仍归入"问题解决"的大目标。
- **步骤 22 成长轨迹** ✅ 已完成（app/agent/growth.py + 聊天分析入口 trajectory 分支 +
  load_growth_timeline 汇总 + DELETE /api/memory/{id}）。
  实现要点：查看成长轨迹经聊天分析意图分流（可行性判断 request=trajectory），时间线为
  **纯程序渲染（零模型生成）**：数据由 API 层按用户注入（已确认 Memory + 全部存档评分 +
  全部模拟练习三类汇总，未确认候选不出现）；评分仍需主动索要——时间线只展示既有记录，
  尾部仅附一句"想看评分随时说"的引导（主动评分闸门在步骤 19 已由程序保证）；
  删除权落地为 DELETE /api/memory/{id}（归属不符按 404 处理，不泄露记录存在性），
  查看/修改沿用步骤 16 既有接口。设计决策见第 1 节第 11 条。
  步骤 22 本地验证：真实模型 + 本机库端到端——三类用户（评分/模拟练习/个人 Memory）
  分别请求轨迹，均返回按时间排列的文字时间线与评分引导；删除已确认记录后轨迹中该条目
  消失、重复删除与越权删除均 404。
- **步骤 23 第三阶段整体验收** ✅ 已完成（scripts/acceptance_phase3.py + docs/ACCEPTANCE-PHASE3.md）。
  可重复验收脚本：每次运行生成全新 user_id（即注册）与独立 thread_id，跑通
  "注册→聊天→复盘→候选 Memory→确认→二次聊天体现记忆→分析外部聊天→评分→模拟练习→成长轨迹"，
  20 项程序断言（状态码/存档 id/库内记录/程序渲染文案），模型措辞仅打印供人工复核。
  首轮 18/20，验收发现并修复三个真实缺陷：①提取主题为句子式长词导致字面检索永不命中
  （topic 收紧 4~8 字核心词、schema 上限 16 字）；②外部聊天来源偶发误判（提示词强化 +
  程序事实修正：会话无已提交回复时来源强制 external_chat 且结论标签对齐，新增回归测试）；
  ③验收脚本 thread_id 复用致 404（改按运行生成）。修复后 **20/20 全部通过**
  （验收用户 accept-20261129-113602），pytest 157 全绿。**第三阶段（步骤 15~23）至此全部完成**，
  REQ-03~08 均已实现并经真实链路验收。

## 4. 第四阶段：MCP 与持续学习（步骤 24~27）

- **步骤 24** ✅：用 MCP Python SDK（FastMCP）把知识检索、已确认 Memory 查询、缺口记录包装成独立 MCP Server（`mcp_server/` 目录），通过 stdio 独立运行。个人记忆归属由启动方绑定，缺口记录由程序核实内外均未命中后写入。
- **步骤 25** ✅：LangGraph 聊天流程通过 `langchain-mcp-adapters` 连接 MCP Server。用 `TOOL_BACKEND=internal|mcp` 切换，默认进程内调用。离线对照测试验证工具消息、知识缺口写入和已确认记忆注入一致。
- **步骤 26** ✅：公共经验案例库（`public_cases`）。本人已确认的学习案例经独立授权和脱敏后由本地 CLI 提交，人工审核通过后向量化。相关摘要作为聊天建议的备用思路，撤回或删除原记忆会移除案例。
- **步骤 27** ✅：缺口清单 → 固定资料快照与来源 → 人工质量复核 → 向量发布。发布和关闭缺口共用数据库事务。审核人、时间和来源存档，普通目录导入会拦截声明了资料来源的文件和补充文档 ID。

## 5. 第五阶段：部署与完善（步骤 28~33）

- **步骤 28**：后端多阶段 `Dockerfile` 和 `.dockerignore` 已就绪。用 Python slim 和 uv 按锁文件安装依赖，运行镜像包含 MCP 模块和知识维护脚本。构建和健康检查命令见 README。
- **步骤 29**：`docker-compose.yml`：postgres(+pgvector，若 D1 选了 b) + backend；环境变量统一管理，敏感项不写死。
- **步骤 30**：前端对接：RuoYi-Vue3 增加聊天页（axios 调 `/api/chat`、历史、Memory 确认界面）；构建产物由 nginx 容器服务；CORS 从 `*` 收紧到实际域名。
- **步骤 31**：日志与异常：统一日志格式、请求耗时、LLM 调用耗时与 token 用量记录；接口错误码整理成文档。
- **步骤 32**：接口测试补全 + Agent 流程端到端测试脚本（可离线跑的部分进 pytest）。
- **步骤 33**：安全检查清单：密钥轮换说明、SQL 注入（参数化查询）、prompt injection 基本防护（工具参数白名单、输出不过度信任）、用户数据删除权（REQ-08）端到端可用。

---

## 6. 复查清单（ZCode 会按此检查，写代码时对照自查）

1. `uv run pytest` 全绿且耗时秒级（无真实 API 泄漏）。
2. 新增 get_llm 消费模块是否都在 `conftest.py` 补了 patch。
3. 所有新的 LLM 结构化判断是否有异常兜底与降级路径。
4. 保存/确认/权限/隐私规则是否由程序控制（尤其：Memory 确认流程、外部聊天原文不落库、公共案例授权链）。
5. 用户数据是否全部按 user_id 隔离（表结构 + 查询条件 + API 归属校验）。
6. `.env` 新增项是否同步进 `.env.example`（占位符）；config 是否 SecretStr；git 历史无密钥。
7. 每个新节点/工具/表有中文 docstring 说明业务目的；README 进度同步；每步一个 commit。
8. 图拓扑变更后：条件边 path_map 键与路由函数返回值一致；README/文档里的拓扑图更新。
9. 依赖增量是否最小且有必要（复查时会质询每个新依赖）。
10. 说明书 REQ 条款逐条对照（第二阶段对 REQ-09，第三阶段对 REQ-03/04/05/06/07/08）。

> **给用户的话**：每完成一个阶段（或你觉得合适的节点），把代码交给 ZCode 复查一次，再继续下一阶段。中途遇到决策点（第 1 节 D1~D4 及后续新决策）必须先问你，不要让 AI 擅自选。

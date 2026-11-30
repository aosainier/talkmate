# TalkMate 性能优化待办（步骤 19~28 验收产出，2026-11-29）

> **使用方式**：交给 AI 助手按 P0 → P1 → P2 顺序执行，每个任务一个独立提交。
> **铁律**（与 HANDOFF-PHASE2-5.md 第 0.4 节一致）：测试全离线（FakeLLM/FakeEmbedder 计数断言）、
> 新增 get_llm/get_embedder 消费模块必须补 conftest patch、关键规则程序控制、每步一个 commit。

## 验收时的确认基线（不要误改的"合格项"）

- 工厂单例（get_llm/get_embedder/get_chat_graph/get_memory_review_graph）全部 lru_cache，无人绕过；
- 检查点无泄漏：聊天图/审核图的一轮一 run_id + finally delete_thread 已到位；
- 检索按 embed_model + dim 过滤正确；全部端点为同步 def（线程池），无 time.sleep；
- 新表索引总体覆盖良好（simulations_one_active_per_thread 部分唯一约束等）。

## 当前基线指标（优化后对照）

- 全量测试：183 过 1 跳过，约 58s（主因：每个 DB 测试建/删 schema + 2 个 MCP 子进程测试约 10s）；
- 一轮"问题解决"聊天：串行 4+ 次 LLM 往返、5~8 次数据库短连接、同主题 embed 两次。

---

## P0 立即做（低改动、每轮都省）

### 任务 1：查询嵌入缓存 + 消除同轮双 embed

- 问题：`app/agent/tools.py:82-89` 对同一主题词先 `_search_relevant_knowledge`（embed 一次）
  再 `search_public_cases`（对同一文本再 embed 一次），串行双份 API 调用。
- 改法：`app/rag/embedder.py` 新增 `embed_query(text: str)` 带 `@lru_cache(maxsize=256)`；
  `search_public_cases` 增加可选参数接受 `search_knowledge` 已算出的向量（或提取公共
  `_embed_query_cached` 供两处调用）。
- **验收**：FakeEmbedder 计数断言——同一主题连续两次工具调用只发生 1 次向量化。

### 任务 2：程序规则短路 LLM 判断链

- 2a 模拟轮：`app/agent/simulation.py` 的 `judge_turn` 用程序规则判定动作。结束指令排除否定、
  疑问和引述，「就到这」一类短指令按整句匹配，「重新开始」按句首匹配。未命中时继续角色对话。
- 2b 问题解决轮：`judge_answerability`（judgments.py）与 `plan_followup`（coaching.py，
  有 confirmed_memory 时）材料高度重叠——合并为一次结构化调用；或无记忆场景直接省略 followup 计划。
- **验收**：普通 continue 轮在模拟节点只调用一次角色生成，全轮另外保留一次通用意图识别。无记忆的问题解决轮最多调用两次（意图识别和生成）。

### 任务 3：psycopg_pool 连接池替换短连接

- 问题：`app/core/db.py:20-27` 每次 `psycopg.connect` 新建连接；一轮聊天串行开 5~8 个
  （read_history / relevant_observations / score_digest / growth_timeline / active_simulation /
  append_turn / 各存档 / 提案），握手开销数百 ms。
- 改法：引入官方 `psycopg_pool`（`ConnectionPool`，进程级单例）；`get_connection` 从池取、
  用完归还，保持现有 contextmanager 签名（测试的 monkeypatch 替换点不变）。
  顺带合并 `load_score_digest` 与 `load_growth_timeline` 对 chat_scores 的重复查询
  （`app/api/chat.py:143-148`、`app/chat/store.py` 两处），并只在意图相关时才查询。
- **验收**：计数桩断言一轮普通聊天的数据库连接获取次数 ≤ 2；全量测试不劣化。

---

## P1 短期做

### 任务 4：MCP 子进程长驻复用（或默认回落 internal）

- 问题：`app/agent/mcp_client.py:43-58` 每次工具调用 `stdio_client` 新起 `python -m mcp_server`
  子进程 + 新事件循环，冷启动 1~3 秒；一轮最多 3 次。
- 改法（择一）：(a) dict[user_id, ClientSession] 长驻复用 + TTL 回收 + 异常重建；
  (b) 默认 `tool_backend=internal`，MCP 仅作演示开关——(b) 同时消灭任务 LLM-4
  （MCP 端重复主进程已做过的检索与搜索，`mcp_server/server.py:60-75`）。
- **验收**：mcp 模式一轮聊天 0 次子进程冷启动；或 internal 默认下回归测试全绿。
- **结果**：采用方案 (b)。`internal` 已是默认配置，对照测试恢复真实配置开关，验证命中、缺口及异常路径均为零 MCP 会话启动。显式开启 MCP 时按调用启动子进程。

### 任务 5：_PENDING_ANALYSIS_MATERIAL 加 TTL 与条数上限

- 问题：`app/api/chat.py:53` 模块级 dict 无界增长；值可含粘贴的外部聊天原文（隐私驻留风险）。
- 改法：存 `(timestamp, text)`，写入时顺带清理过期项（TTL 30 分钟）+ 总量上限 1000 条丢最旧；
  不引入新依赖。
- **验收**：过期条目不再被注入；写入第 1001 条时最旧条目被淘汰。
- **结果**：按用户和会话隔离，分析节点单独读取暂存材料。写入时清理过期项和最旧条目，普通聊天退回暂存时沿用原到期时间。

### 任务 6：会话历史截断

- 问题：`app/chat/store.py:41-67` read_history 无 LIMIT；`app/agent/nodes.py` 普通聊天三个
  节点把全部历史拼进提示词（分析/复盘有 30 条截断，普通聊天没有）→ 长会话 token 线性膨胀。
- 改法：read_history 支持 limit 参数（默认取最近 30 条，倒序取再正序返回）；
  三个聊天节点同样只取最近 30 条。
- **验收**：构造 100 条历史的会话，聊天请求的模型输入消息数 ≤ 31。
- **结果**：数据库按索引取最近 30 条并恢复时间顺序。普通聊天上下文包含本轮消息，最多 30 条对话消息和 1 条系统提示，历史接口可读回完整记录。

### 任务 7：检索过渡优化（pgvector 前的廉价版）

- 改法：(a) 入库时即存归一化后的向量（`write_document` 处先 `unit_vector`），
  检索端省掉逐候选归一化（`app/rag/store.py:136-141`、`app/rag/public_cases.py:200`）；
  (b) 两处检索 SQL 加候选上限（如 LIMIT 500）；(c) 加 `(embed_model, dim)` 与
  `(status, dim, embed_model)` 索引。
- **验收**：检索结果排序与优化前一致（用固定向量数据的既有测试验证）；全表载入行数有上限。
- **结果**：采用每批最多 500 条的精确检索。服务端游标遍历全部兼容候选，Python 仅保留当前批次及最高分结果。有效的新向量入库时归一化，已有向量可继续检索。新增了覆盖模型、维度及案例审核状态的索引。

---

## P2 择机做

- [x] 复盘、分析、评分和模拟练习列表按 ID 倒序分页，使用 `limit`（默认 50，最大 100）和 `offset`（默认 0），保持数组响应。
- [x] 已确认的个人记忆加部分索引。索引条件为 `status = 'confirmed'`，覆盖 `user_id`、`lower(topic)`、`updated_at DESC` 和 `id DESC`，与 `relevant_observations` 的筛选和排序一致。
- [x] 成长轨迹的评分和模拟练习查询新增 `(user_id, created_at DESC)` 索引，个人记忆沿用 `(user_id, updated_at DESC)` 索引。
- [x] `web_search.py` 在每个进程中复用一个 `httpx.Client`，首次搜索时创建，进程退出时关闭。
- [x] 保留 `PYTHONDONTWRITEBYTECODE=1`。README 记录单 worker 默认 40 个共享线程令牌、`--workers` 启动方法和分析追问材料的进程限制。
- [x] 对话文本在本轮节点内按材料范围构建并复用，覆盖分析判断与生成、评分降级和模拟复盘降级。分析仍取最近 30 条对话，评分仍取本轮传入的完整会话记录。
- [x] 分析节点一次调用返回可行性与完整结论，结论缺失、来源不符时补生成。有限分析保留程序追问规则。聊天复盘已有程序材料检查和一次结构化生成，回归验证调用次数。
- [x] PostgreSQL 普通集成测试使用会话级共享连接和临时 schema，每个用例结束回滚。真实连接池、跨进程提交、事务时间戳、空库初始化与迁移用例各自使用独立 schema。
  启用本机 PostgreSQL 连通性检查后，全量 233 个用例通过，耗时 37.64 秒。两个真实 MCP 子进程用例共 18.71 秒，全量耗时仍高于 20 秒验收目标。

---

## 整批验收标准（全部完成后自检）

1. `uv run pytest` 全绿全离线，耗时 ≤ 60s（或完成测试提速项后 ≤ 20s）；
2. 一轮普通聊天（无记忆）：串行 LLM 调用 ≤ 2、DB 连接获取 ≤ 2、零重复 embed；
3. 一轮模拟 continue：模拟节点只调用一次角色生成，动作判定为零调用；
4. 内部工具一轮知识查询只发生 1 次向量化；
5. `_PENDING_ANALYSIS_MATERIAL` 有 TTL 与上限，外部原文依旧零落库；
6. 每个任务一个 commit（格式：`性能N: 简述`），README 同步；
7. 复查人将对照本文件逐条验证，重点复核 FakeEmbedder/FakeLLM 计数断言的真实性
   （防"测试悄悄联网"与"断言恒真"）。

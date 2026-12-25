# TalkMate 技术难点与解决方案

本文梳理 TalkMate 在混合检索 RAG、LangGraph 多工作流编排、大模型防幻觉校验、长期记忆治理与安全流式交互中的核心工程难点、权衡依据与边界设计。

---

## 一、混合检索 RAG 架构与父子块召回升级

### 问题背景
早期版本仅依赖少量种子文档与 Python 游标全量余弦相似度计算，存在三个明显短板：父块与子块内容完全一致无法补充上下文、专有名词与精确短语容易漏召回、缺乏引用溯源链路。

### 工程方案与权衡
1. **父子切片分层存储（1:3）**：按 Markdown 二级/三级标题切分，将 53 篇垂直沟通指南切分为 **123 个父块 / 369 个子块**（子块 ≤ 500 字用于精准索引，父块 ≤ 1500 字用于回读生成上下文），父子完全相同对数为 `0`。
2. **多轮指代消解（Query Rewrite）**：首轮单句查询由程序规则短路（零额外模型调用），仅在存在历史上下文且出现指代词时触发结构化重写。
3. **双路召回 + RRF 融合 + BGE 重排**：使用 `pgvector` HNSW 向量索引（`vector_cosine_ops`）与基于 `jieba` 分词 + PostgreSQL GIN 倒排索引的 Okapi BM25 并行召回，通过 **RRF（`k=60`）** 按父块聚合消除量纲差异；再接入本地 FastEmbed ONNX `BAAI/bge-reranker-v2-m3-int8` 精排（异常自动回退 RRF）。
4. **引用溯源落库**：将最终命中的 `parent_id`、`doc_id`、`title`、`category` 与摘要透传至 `/api/chat`、SSE `done` 事件并持久化到 `chat_messages.citations`，前端渲染可展开「参考依据」。

### 量化验证
在 53 篇文档 / 369 子块 / 60 条检索样本（`text-embedding-v3`，按文档去重截断至 Top-5）下对照实测（完整记录见 [`data/eval/report-2.2.md`](../data/eval/report-2.2.md)）：
- 普通向量基线：`Recall@5 = 94.17%`，`MRR@5 = 0.7706`
- 混合检索（BM25 + 向量 + RRF）：`Recall@5 = 95.83%`（**+1.67%**），`MRR@5 = 0.9153`（**+0.1447**）

相关源码：[`app/rag/chunker.py`](../app/rag/chunker.py) · [`app/rag/bm25.py`](../app/rag/bm25.py) · [`app/rag/query_rewrite.py`](../app/rag/query_rewrite.py) · [`app/rag/reranker.py`](../app/rag/reranker.py) · [`app/rag/store.py`](../app/rag/store.py)

---

## 二、LangGraph 模拟面试状态图与 PostgreSQL 断点恢复

### 问题背景
多轮模拟面试需要同时结合简历、目标 JD 与知识库出题，且必须支持用户中途离开后恢复进度、实时切换面试模式、限制单题追问死循环与 Token 失控消耗。

### 工程方案与权衡
1. **三路并行扇出与无冲突状态合并**：`START` 并行触发 `analyze_resume`、`analyze_jd`、`retrieve_knowledge`，各分支独占写入独立状态键，而 `token_used` 与 `degraded_notes` 采用 `Annotated[..., operator.add]` 累加 reducer，避免并行汇聚覆盖。
2. **中断挂起与零重复开销恢复**：`await_answer` 仅调用 LangGraph `interrupt()` 挂起等待回答/切换模式/提前结束，不执行任何模型调用，避免恢复节点重入时产生重复 Token 费用。
3. **自研 PostgreSQL Checkpointer**：[`PostgresInterviewCheckpointer`](../app/interview/checkpointer.py) 实现 `BaseCheckpointSaver`，将快照与挂起写入落库到 `interview_checkpoints` / `interview_checkpoint_writes`；负索引系统写入幂等覆盖，并发写入通过线程锁保护共享连接顺序安全，实现跨图实例与进程重启的断点恢复。
4. **程序硬性路由闸门与故障降级**：`evaluate_answer` 完成后由程序严格按 `Token 预算上限 > 单题追问上限 > 预设总题数` 执行条件路由；任意工具（如知识库不可用）或模型异常均平滑降级至内置题库/规则评估/聚合报告，并记录 `degraded_notes`。
5. **成长闭环**：会话进入 `completed` 时自动幂等归档低分题目（`≤ 3` 分）至 `interview_mistake_book`，聚合历次综合得分与高频薄弱知识点驱动纯 SVG 趋势图。

相关源码：[`app/interview/workflow.py`](../app/interview/workflow.py) · [`app/interview/checkpointer.py`](../app/interview/checkpointer.py) · [`app/interview/growth.py`](../app/interview/growth.py)

---

## 三、大模型结构化输出防幻觉与评分证据强校验

### 问题背景
让模型直接输出沟通评分时，容易出现两类失真：一是越界评价人格/情商，二是编造不存在于对话记录中的“原话依据”支撑高分或低分。

### 工程方案与权衡
1. **宽 Schema 解析 + 程序白名单收紧**：模型输出允许自由文本维度名与浮点分数，由后端按六维度行为白名单过滤、四舍五入截断至 `1–5` 并重算综合均分，避免严格 Schema 频发解析失败而只剩空洞降级文案。
2. **两阶段原话引用强校验**：要求模型输出逐字引用句 `quote`，后端先剔除说话人前缀、标点与空白执行**精确子串匹配**，未命中再做行级与滑动窗口 `SequenceMatcher` **模糊匹配（阈值 `0.72`）**。
3. **拦截与降级边界**：未通过校验的维度直接剔除并计入 `dropped_unverified_count`；若全部维度失效，抛错触发图内 `score_degraded` 降级为无分数文字点评，保证绝不存档编造的评分。

相关源码：[`app/agent/scoring.py`](../app/agent/scoring.py)

---

## 四、长期记忆生命周期治理：乐观锁、冲突检测与时间衰减

### 问题背景
长期记忆如果只做简单追加，会出现跨端并发审核覆盖、用户目标变更后新旧矛盾记忆同时注入提示词、陈旧偏好长期挤占上下文槽位等问题。

### 工程方案与权衡
1. **版本乐观锁（`revision`）**：候选确认、拒绝、修改与已确认编辑均在 SQL `UPDATE ... WHERE revision = %s` 条件更新，版本不一致返回 HTTP `409`，保留完整的 `revision_history` 审计链路。
2. **跨主题互斥槽位冲突覆盖**：除同主题变更外，内置互斥属性槽位（如 `target_role`、`target_city`、`primary_stack`、`communication_goal`）识别。确认新记忆或编辑已确认记忆时，同事务将冲突旧记忆标记为 `rejected` 并记录 `superseded` 审计条目。
3. **30 天指数半衰期时间衰减**：使用 `max(0.20, 0.5 ** (age_days / 30.0))` 计算时效权重，结合主题具体度排序选取 Top-3 注入对话，并在前端以「权重 XX%」徽章透明展示。

相关源码：[`app/memory/lifecycle.py`](../app/memory/lifecycle.py) · [`app/memory/store.py`](../app/memory/store.py) · [`app/api/memory.py`](../app/api/memory.py)

---

## 五、SSE 流式断连回收、连接池复用与安全边界

### 问题背景
大模型流式接口耗时较长，若用户中途停止或断网而后端继续生成，会造成 Token 浪费与脏写；高频短连接握手也会显著拉高单轮延迟；外部聊天原文与公开 GitHub 仓库拉取则带来隐私与 SSRF 风险。

### 工程方案与权衡
1. **POST SSE 断连取消与原位重生**：继承 `StreamingResponse` 监听 ASGI disconnect 事件并触发 `CancelScope` 及时 `aclose` 生成器；原位重新生成对已归档复盘/评分轮次仅改写文案，不重复触发写入副作用。
2. **连接池与读阶段作用域复用**：以 `psycopg_pool` 替代短连接，结合 `ContextVar` 实现 `connection_scope()`，将无记忆普通聊天单轮数据库连接获取稳定控制在 **≤ 2 次**、串行 LLM 调用 **≤ 2 次**。
3. **隐私与网络安全边界**：粘贴的外部聊天原文仅存带 30 分钟 TTL 与上限的内存暂存区，零落库；Markdown 渲染采用自定义 AST 解析，零 `v-html`；GitHub 抓仓严格校验 `https://github.com/<owner>/<repo>` 域名并禁用重定向防 SSRF；全站使用 HttpOnly Cookie、`X-TalkMate-Request: 1` CSRF 防护头及按用户滑动窗口限流。

相关源码：[`app/api/chat.py`](../app/api/chat.py) · [`app/core/db.py`](../app/core/db.py) · [`app/interview/github_analyzer.py`](../app/interview/github_analyzer.py) · [`frontend/src/views/talkmate/formatMessage.ts`](../frontend/src/views/talkmate/formatMessage.ts)

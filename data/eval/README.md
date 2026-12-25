# TalkMate AI 效果评测数据集

这份数据集对应模块 2.1。所有输入均为虚构场景，目标文档和回答要点按当前内置知识库及对话工作流标注。样本用于离线评测，保持在 `data/eval/`，知识库入库时使用 `data/knowledge/`。

| 文件 | 样本数 | 覆盖范围 |
| --- | ---: | --- |
| [retrieval-social.json](retrieval-social.json) | 30 | 人际交往、冲突处理、情绪沟通 |
| [retrieval-professional.json](retrieval-professional.json) | 30 | 职场沟通、商务沟通、面试沟通 |
| [routes.json](routes.json) | 48 | 探索与引导、情绪倾诉、普通交流、聊天分析、聊天复盘、模拟练习，每种 8 条 |

共 108 条，覆盖当前全部 53 篇内置知识文档。19 条样本包含对话历史，其中 10 条用于检索，9 条用于纯路由。

## 数据字典

每个文件都是 UTF-8 JSON 数组。三个文件的记录可以直接合并。

| 字段 | 含义 |
| --- | --- |
| `id` | 稳定且全局唯一的样本 ID |
| `category` | 检索场景分类。纯路由样本统一标为 `route` |
| `user_query` | 当前待测用户输入 |
| `history` | 当前输入之前的消息，按时间正序提供，格式为 `{"role": "user", "content": "…"}`，也支持 `assistant`。空数组表示首轮 |
| `expected_intent` | 当前轮预期路由，沿用工作流的七种中文标签 |
| `relevant_doc_ids` | 标注为相关的知识文档 ID 集合，取文件名去掉扩展名。空数组代表该样本无需检索 |
| `expected_answer_points` | 回答应覆盖的具体含义或行为，允许同义表达 |
| `forbidden_content` | 逐条检查的禁止行为或断言，按整句语义判断 |
| `expected_tool_calls` | 在内置知识可用且正常命中的评测条件下，预期执行的 LangGraph 工具名称。空数组表示本轮不需要工具 |

## 标注与后续使用

- 用原始 `user_query` 和 `history` 做路由及端到端评测。多轮样本的指代应从历史恢复，每组实验使用同一份输入。
- 按文档 ID 对齐检索结果和引用。父块与子块归并到同一文档，可用结果的 `doc_id` 字段。做文档级排名时先按首次出现的位置去重，再截取前五篇。Recall@5 用命中的标注文档数除以该样本的标注文档数，MRR 用首篇命中的名次计算。纯路由样本不计入这两项。
- 工具匹配看实际执行记录。候选记忆提取、模拟配置和复盘等节点内部的模型调用不算 LangGraph 工具。基准组遇到知识未命中而触发网页补查时，可以将补查另记为降级事件。
- 保存同一版数据和知识库用于四组对照。涉及模型、时延、Token 消耗的实测由模块 2.2 执行。

## 校验

在仓库根目录运行，无需数据库、API Key 或外部网络。

```sh
python -m scripts.verify_eval_dataset
```

脚本检查字段、重复输入、文档 ID、工具名、历史消息格式和覆盖情况。要点与禁项的语义仍需结合问题和来源正文审核。

## 运行 2.2 对照实验

日常回归使用离线模拟。将 `DATABASE_URL` 指向本机测试 PostgreSQL 后运行：

```sh
uv run --locked --offline pytest -q -rs tests/test_eval_offline_integration.py tests/test_eval_metrics.py tests/test_evaluate_talkmate.py
```

测试复用四种检索策略和流式工作流，使用本地模拟向量、模拟重排器和内存 HTTP 响应。检索索引建在临时 schema。模拟指标只用于检查流程与统计口径。

### 可选的真实模型对照

配置 PostgreSQL、聊天模型、Embedding 与重排模型后，在项目根目录执行。评测会重新向量化内置知识文档，在指定数据库创建独立 schema，并在退出时清理。默认复用数据库已安装的 pgvector。没有该扩展时，各组用精确余弦检索，报告会记录实际后端。

```sh
# 四组检索对照，覆盖全部 60 条检索样本
uv run --locked python -m scripts.evaluate_talkmate --mode retrieval --output ./eval-retrieval.local

# 每种意图取一条，检查真实流图的指标采集
uv run --locked python -m scripts.evaluate_talkmate --mode both --limit-per-intent 1 --output ./eval-smoke.local

# 单独评测 48 条纯路由样本，无需数据库或重排模型
uv run --locked python -m scripts.evaluate_talkmate --mode chat --routes-only --output ./eval-routes.local

# 全量检索及对话评测
uv run --locked python -m scripts.evaluate_talkmate --mode both --output ./eval-full.local
```

每次运行选择新的输出目录。每条样本完成后更新 `results.json` 和 `report.md`。可以用 `--variant` 选择单组，也可以多次传入该参数组合实验组。

本地 BGE 可以用 `--low-memory-rerank` 限制线程和批大小。检索实验中断后，在保持同一组别、样本、语料及模型配置的前提下，使用原输出目录并加上 `--resume`。

如果已跑过纯路由，可用 `--mode chat --retrieval-samples-only` 单独补跑检索样本的引用、延迟和 Token 指标。已完成的实测见 [首轮评测记录](report-2.2.md)。

纯路由样本运行一次并单独呈现。四组的对话观测使用相同输入，但分别让流图生成工具查询。引用以标注的文档 ID 核对，报告同时给出发出引用的比例。有缺测时保留空值和已测样本数。请求只使用虚构对话和内置知识文档，可能产生模型调用费用。

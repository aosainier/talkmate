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

第二～第五阶段的开发交接说明见 [docs/HANDOFF-PHASE2-5.md](docs/HANDOFF-PHASE2-5.md)（交给其他 AI 助手逐步执行，每阶段完成后回炉复查）。

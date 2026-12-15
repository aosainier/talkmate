# TalkMate · AI 沟通教练

项目延期了，怎么开口才能让同事及时调整联调计划？TalkMate 让用户先和 AI 扮演的同事练习，再根据会话复盘调整措辞。用户可以确认一条值得保留的经验，让教练在相关对话中参考。

**Vue 3 · TypeScript · FastAPI · LangGraph · PostgreSQL**

[在线交互演示](https://talkmate-demo.lustrousbatch16.chatgpt.site/) · [本地体验](#快速体验) · [技术实现](#技术实现) · [运行完整应用](#运行完整应用)

![项目延期沟通演示，对话区比较两种开场，右侧复盘建议明确交付日期和交接内容](frontend/docs/screenshot-chat.png)

## 快速体验

在线演示使用虚构案例和预设回复，无需注册或配置模型。打开演示后选择「怎么开口说项目延期」，发送「周三先给你接口清单，够你开始联调吗？」，再打开教练面板，点击「生成本次复盘」。打开「个人记忆」，可以体验修改和确认候选记录。刷新页面会重置演示。

本地体验时，在仓库根目录用 Node.js 22 运行以下命令，再打开终端显示的地址。

```sh
npm --prefix frontend ci
npm --prefix frontend run build:demo
npm --prefix frontend run preview:demo
```

## 技术实现

| 模块 | 设计与实现 | 源码 |
| --- | --- | --- |
| LangGraph 对话与记忆 | 按用户意图路由至模拟练习、分析、复盘等流程。个人记忆可以修改、确认或拒绝，只有已确认且与主题相关的记录才进入后续对话。 | [对话图](app/agent/graph.py) · [记忆审核接口](app/api/memory.py) |
| SSE 流式聊天 | 逐段传输回复，支持停止生成和原位重新生成。对已归档复盘、评分等轮次，重新生成只改写回复文字，避免重复生成记录。 | [流式接口](app/api/chat.py) · [前端状态管理](frontend/src/composables/useChat.ts) |
| 父子切片 RAG | 按 Markdown 标题组织知识，用子块向量匹配问题，按父块去重后取回所在主题的上下文。使用 PostgreSQL 游标分批读取候选向量。 | [切片](app/rag/chunker.py) · [检索](app/rag/store.py) |

## 运行完整应用

使用 Docker Compose 时，先将 [`.env.example`](.env.example) 复制为 `.env`，填写模型服务凭证和 `TALKMATE_POSTGRES_PASSWORD`。在仓库根目录执行以下命令，打开 [本地应用](http://127.0.0.1:8080/talkmate) 并注册账号。

```sh
docker compose -f docker-compose.yml -f docker-compose.frontend.yml up --build --wait --wait-timeout 120
```

本地开发和知识库导入见 [运行与维护](docs/OPERATIONS.md)。界面细节、交互状态及浏览器测试见 [前端文档](frontend/README.md)。

## 测试与许可

[GitHub Actions](.github/workflows/ci.yml) 运行 Python 测试、离线验收、前端类型检查、单元测试与构建。离线验收使用模拟模型和检索服务，命令与数据库准备方式见 [离线验收](docs/OPERATIONS.md#离线验收)。

项目采用 [MIT 许可证](LICENSE)。

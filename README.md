# TalkMate

一个 AI 沟通教练，支持练习开场、模拟对话和聊天复盘，帮你把难开口的话说得更清楚。

**Vue 3 · TypeScript · FastAPI · LangGraph · PostgreSQL**

[快速体验](#快速体验) · [运行完整应用](docs/OPERATIONS.md#运行完整应用) · [自动化测试](.github/workflows/ci.yml)

![TalkMate 聊天界面，右侧显示本次会话的复盘建议](frontend/docs/screenshot-chat.png)

## 项目亮点

- **Agent 工作流**。LangGraph 按意图进入聊天、分析、模拟练习或复盘流程，个人记忆经用户确认后用于相关对话。
- **流式聊天**。SSE 支持停止生成和原位重新生成，此前的会话、复盘和记忆可随账号跨设备读取。
- **父子切片 RAG**。用子块检索匹配的问题，再回读父块中的完整建议和例句，同一父块只传给模型一次。

## 快速体验

演示使用内置案例。在仓库根目录用 Node.js 22 运行以下命令，无需账号、数据库或模型 API Key。

```sh
npm --prefix frontend ci
npm --prefix frontend run build:demo
npm --prefix frontend run preview:demo
```

打开终端显示的地址，选「怎么开口说项目延期」，发一句话后点击「生成本次复盘」。

[前端实现](frontend/README.md) · [使用与维护](docs/OPERATIONS.md) · [MIT 许可证](LICENSE)

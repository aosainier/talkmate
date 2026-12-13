# TalkMate · AI 沟通教练

TalkMate 是一款 AI 沟通教练，帮你在开口前排练一段难说的对话，练完后复盘具体措辞，再决定哪些经验值得留到下一次。

[在线体验（模拟数据）](https://talkmate-demo.lustrousbatch16.chatgpt.site)　·　[本地体验交互演示](#体验独立演示)　·　[运行完整应用](#本地运行)

![桌面端对话与复盘，比较两种项目延期开场，右侧给出交接建议](./docs/screenshot-chat.png)

<details>
<summary>查看手机端如何修改、确认或拒绝候选记忆</summary>

<img src="./docs/screenshot-memory.png" width="390" alt="手机端个人记忆面板，一条项目延期沟通偏好等待确认，下方是两条已确认记忆" />

</details>

## 从一次延期沟通开始

> “原定周三交付，现在要推到周五。我怎么跟同事说，才能让他及时调整安排？”

请 AI 扮演同事，试两种说法。第一轮先解释延期原因，第二轮把“周五交付”放在第一句。练完点击「生成本次复盘」，就能对照聊天记录查看沟通亮点、可改进之处和具体建议。

如果你在对话中提到“我发现先说交付时间，对方更容易安排工作”，可以打开「个人记忆」，点击「提取候选记忆」。如果 AI 把这条经验概括得太宽，你可以把它改成“跟项目同事讨论延期时，先说明新的交付时间”。**修改后仍需本人确认**，后续聊到相关主题时，AI 才能参考它。

## 主要功能

| 功能 | 用户可以做什么 |
| --- | --- |
| 多会话与 AI 对话 | 为不同场景新建会话，练习开场、模拟对话或优化表达。登录后可继续已保存的对话。删除会话经确认后由服务端标记，其他设备刷新后也会从列表移除。 |
| 会话复盘 | 生成本次复盘，展开同一会话中的历史复盘，对照原话查看建议。 |
| 候选记忆 | 在复盘后审核候选，也可主动提取。支持确认、修改和拒绝，已拒绝的观察可以更正后重新审核。 |
| 深色模式与响应式布局 | 手动切换明暗主题，浏览器记住偏好。宽屏可并排查看会话列表、对话和复盘，窄屏按需展开侧栏。 |

## 技术实现

前端使用 **Vue 3.5**（Composition API、`<script setup lang="ts">`）、**TypeScript**、Vue Router 4、Axios 和 Vite 6。界面使用自定义 CSS 和 `@element-plus/icons-vue` 图标。配套后端使用 Python、FastAPI、LangGraph 和 PostgreSQL，单独维护。

```mermaid
flowchart LR
    Web["浏览器 · Vue 3"] -->|本地开发| Vite["Vite 开发服务器"]
    Web -->|可选部署| Nginx["Nginx 静态资源与反向代理"]
    Vite -->|转发 API| API["FastAPI"]
    Nginx -->|转发 API| API
    API --> Graph["LangGraph 对话流程"]
    Graph --> LLM["大语言模型 · LLM"]
    API --> DB[("PostgreSQL")]
```

浏览器默认向同源路径 `/talkmate-api` 发请求。[Vite 代理](./vite.config.js)在开发和预览时去掉这段前缀，例如把 `/talkmate-api/api/chat` 转发到 FastAPI 的 `/api/chat`。部署时可由 Nginx 托管 `dist/`，并按同样的规则转发接口。

### 交互与数据一致性

- **流式聊天与停止。** 正式聊天使用带 Cookie 的 POST 请求读取 SSE。浏览器按动画帧合并文本更新，停止后保留已收到的内容。完整回复保存后才返回复盘和候选记忆。最新回复可以原位重新生成；对已归档复盘、评分或改变模拟状态的回复只改写文字，不重复执行原轮动作。未落库的聊天分析仅能在当前会话中重新生成。
- **中文选词时避免误发。** 输入框用 `isComposing` 和 `keyCode === 229` 识别输入法组合状态，给输入法保留确认选词的回车键。输入完成后，Enter 发送，Shift + Enter 换行。
- **发送失败时，先看输入框里有没有新内容。** 页面先显示刚发出的消息。请求失败时，按本地消息标识撤回这一条。如果输入框仍为空，就恢复原草稿。如果用户已经开始写下一句，就保留新内容。
- **复盘加载失败时仍能读历史。** [聊天逻辑](./src/composables/useChat.ts)用 `Promise.allSettled` 并行获取消息、复盘和已有的候选记忆，分别处理结果。一个请求失败时，其他成功返回的内容仍可展示。
- **防止旧页面确认新内容。** 同一条候选记忆在手机和电脑上同时打开。手机端修改了措辞，电脑端还显示旧版本。此时在电脑上点击确认，请求会带上旧的 `revision`。后端按账号、记忆 ID 和版本号执行条件更新，用乐观锁拦下这次提交并返回 `409`。用户重新读到新文案后，再决定是否确认。

### 消息渲染与身份校验

- **安全渲染 Markdown 子集。** [消息解析器](./src/views/talkmate/formatMessage.ts)识别标题、列表、引用、代码、表格和行内样式。Vue 模板和 `h()` 按类型创建节点，原始 HTML 按文本显示，避免使用 `v-html` 注入模型输出。链接仅识别 HTTP 和 HTTPS，新窗口链接设置 `rel="noopener noreferrer"`。
- **Cookie 会话与 CSRF 防护。** [请求封装](./src/api/talkmate.ts)启用 `withCredentials`，写请求附带 `X-TalkMate-Request: 1`，供后端校验。后端通过 HttpOnly 会话 Cookie 确定当前账号，聊天和记忆请求无需传入 `user_id`。浏览器按账号记录上次打开的会话。

## 本地运行

在前端仓库根目录执行以下命令。推荐使用 Node.js 22 和 npm。使用 Node.js 18 时，ESLint 工具链需要 18.18.0 或更高的 18.x 版本。

```sh
npm ci
```

安装完成后，按需选择一种启动方式。

### 体验独立演示

无需账号和后端。运行下面的命令，打开终端显示的 Local 地址。

```sh
npm run build:demo
npm run preview:demo
```

在「怎么开口说项目延期」中发送“周三先给你接口清单，够你开始联调吗？”，再点击「生成本次复盘」，对比两次建议。打开「个人记忆」，把候选改成自己的说法，看看它何时会从「待确认」变为「已确认」。手机上先点击右上角的笔记本图标打开教练面板。

演示复用正式聊天页，使用虚构案例与预设回复。输入和更改只保留在当前页面，刷新或点击「重置演示」即恢复初始状态。静态文件输出到 `demo/dist/`，与正式构建的 `dist/` 分开。

### 只启动前端

可先查看登录和注册页面。登录、对话及复盘需要配套的 TalkMate 后端。

```sh
npm run dev:frontend
```

### 联调前后端

如果 FastAPI 已经运行，启动脚本会检查 `/health` 和 `/api/auth/me` 并复用服务。需要自动启动本地后端时，先准备好开发环境。

1. 安装 Python、uv 和 PostgreSQL，启动 PostgreSQL 并创建开发数据库。
2. 将带有账号接口的 TalkMate 后端放在前端项目同级的 `talkmate-backend/`，或按下方示例指定路径。
3. 在后端目录按其配置模板设置 `DATABASE_URL` 和模型服务凭证。前端的 `VITE_*` 变量只用于公开配置。

```sh
npm run dev
```

[启动脚本](./scripts/talkmate-dev.mjs)会在需要时用 uv 初始化数据库表并启动本地 FastAPI，再启动 Vite。浏览器打开终端显示的 Local 地址，默认为 `http://127.0.0.1:5173/`。首次使用可在登录页选择「去注册」。

升级已有后端时，在后端目录执行一次数据库初始化，再启动新版本。命令可以重复运行，会为流式轮次添加字段和索引，并为会话添加软删除所用的 `deleted_at` 字段。

```sh
uv run --locked python -c "from app.core.db import init_db; init_db()"
```

### 自定义路径和代理

可将 [.env.example](./.env.example) 复制为 `.env.local`，供 Vite 读取。运行 `npm run dev` 时，启动脚本会先于 Vite 检查后端，因此自定义后端目录或代理目标时请在**同一个终端**设置对应变量。

| 变量 | 默认值 | 用途 |
| --- | --- | --- |
| `TALKMATE_BACKEND_DIR` | `../talkmate-backend` | 供启动脚本定位后端，相对路径从前端项目根目录算起。 |
| `VITE_TALKMATE_PROXY_TARGET` | `http://127.0.0.1:8000` | Vite 的代理目标，也是联调脚本检查后端的地址。 |
| `VITE_TALKMATE_API_BASE` | `/talkmate-api` | 浏览器请求前缀。使用内置代理时保留默认值。 |

下面以 PowerShell 为例。请将示例目录替换为本机后端路径。

```powershell
$env:TALKMATE_BACKEND_DIR = 'D:\path\to\TalkMate'
$env:VITE_TALKMATE_PROXY_TARGET = 'http://127.0.0.1:8000'
npm run dev
```

## 前端测试

```sh
npm run typecheck
npm test
npm run coverage
npx playwright install chromium
npm run test:e2e
```

覆盖率报告保存在 `tests/unit/coverage/`。端到端测试自动启动生产构建预览并在浏览器中模拟 API，可以在本机没有 FastAPI、PostgreSQL 或模型凭证时运行。若使用本机已安装的 Google Chrome，将 `TALKMATE_TEST_BROWSER_CHANNEL` 设置为 `chrome` 后运行端到端测试。

## 容器化部署

仓库包含多阶段构建的 [Dockerfile](./Dockerfile)、关闭 SSE 代理缓冲并支持 History 路由的 [nginx.conf](./nginx.conf)，以及编排前端、后端与 PostgreSQL 的 [docker-compose.yml](./docker-compose.yml)。将后端仓库放在同级 `../talkmate-backend`（或设置 `TALKMATE_BACKEND_DIR`）并准备好后端 `.env` 后，可直接一键启动：

```sh
docker compose up -d --build
```

启动后访问 `http://127.0.0.1:8080`。GitHub Actions 工作流（[.github/workflows/ci.yml](./.github/workflows/ci.yml)）会在 push 和 PR 时自动执行 `lint`、`typecheck`、`test`、构建和 Compose 校验。

## 目录结构

```text
├── .github/workflows/ci.yml     GitHub Actions CI 检查
├── demo/                        演示入口、虚构案例与本地交互
├── docs/                        README 截图
├── src/
│   ├── main.ts                   路由、登录守卫与会话过期处理
│   ├── auth.ts                   当前账号状态与会话恢复
│   ├── api/talkmate.ts           Axios/Fetch 请求封装与类型定义
│   ├── composables/              聊天、会话、记忆、主题与连接逻辑
│   ├── styles/tokens.css         聊天页颜色与布局变量
│   └── views/talkmate/
│       ├── AuthPage.vue          注册和登录
│       ├── index.vue             聊天页组件组装
│       ├── components/           会话、聊天与教练面板及各自的样式
│       ├── formatMessage.ts      消息解析与 AST 类型
│       └── coach-layout.css      页面布局与公共控件
├── scripts/
│   ├── talkmate-dev.mjs          前后端联调
│   └── analyze.mjs               构建体积分析
├── Dockerfile                    前端多阶段构建镜像
├── nginx.conf                    Nginx 静态托管、History 路由与 SSE 反代
├── docker-compose.yml            web + api + postgres 一键编排
├── vite.demo.config.js           演示专用构建配置
└── vite.config.js                Vue 插件、路径别名与代理
```

## 构建与性能基线

`npm run lint` 检查 JavaScript、TypeScript 和 Vue 文件，`npm run typecheck` 运行 `vue-tsc --noEmit` 类型检查，`npm run format` 用 Prettier 格式化文件。提交前，Husky 调用 lint-staged 检查已暂存的脚本和 Vue 文件。

```sh
npm run build:prod
npm run preview -- --host 127.0.0.1 --port 4173
```

生产构建输出到 `dist/`。单独运行 `npm run analyze` 会重新构建，并在前端根目录生成 `bundle-report.html`。用浏览器打开报告可查看各模块的原始体积及 gzip、Brotli 压缩后的体积。

### 登录页 Lighthouse 记录

2026-12-12，使用 Lighthouse 12.8.2 在本机对生产构建的 `/login` 页面做了一次审计。测试使用 Vite Preview、真实 FastAPI 后端和 Lighthouse 默认的移动端模拟环境。

| 性能 | 无障碍 | 最佳实践 | SEO |
| ---: | ---: | ---: | ---: |
| 100 | 100 | 96 | 82 |

FCP 为 1.3 秒，LCP 为 1.6 秒，TBT 为 10 毫秒，CLS 为 0。测试时未登录，会话检查按预期返回 `401`，Lighthouse 将该响应计入控制台错误。

复测时先启动 FastAPI，再执行上面的构建和预览命令，在 Chrome 中对 `http://127.0.0.1:4173/login` 运行移动端 Lighthouse 审计。

## 致谢与许可

项目最初基于若依 Vue3（RuoYi-Vue3）搭建，保留了原工程的 [MIT 许可证](./LICENSE)。

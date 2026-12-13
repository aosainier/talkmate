# TalkMate 使用与维护

以下命令从仓库根目录运行。独立演示见 [README](../README.md#快速体验)。

## 运行完整应用

### Docker Compose

复制 [配置模板](../.env.example)为 `.env`，填写模型服务凭证和 `TALKMATE_POSTGRES_PASSWORD`。

```sh
docker compose -f docker-compose.yml -f docker-compose.frontend.yml up --build --wait --wait-timeout 120
```

打开 [TalkMate](http://127.0.0.1:8080/talkmate)，首次使用时注册账号。

### 本地开发

准备 Python 3.12、uv、Node.js 22 和 PostgreSQL。复制 [配置模板](../.env.example)为 `.env`，填写 `DATABASE_URL` 与模型服务凭证。

```sh
uv sync --locked
npm --prefix frontend ci
npm --prefix frontend run dev
```

开发脚本会复用可用的后端，或初始化数据库后启动后端。前端默认位于 [5173 端口](http://127.0.0.1:5173)，FastAPI 接口文档位于 [8000 端口](http://127.0.0.1:8000/docs)。

## 知识库

默认从 [data/knowledge](../data/knowledge) 读取 UTF-8 的 Markdown 和纯文本。可以在文件开头使用 `---` 包围 `title`、`category` 等元数据。省略元数据时，去掉扩展名的文件名用作标题和文档 ID。

```sh
uv run --locked python -m scripts.ingest_knowledge
uv run --locked python -m scripts.search_knowledge "怎么避免冷场"
```

使用 Compose 时，在后端容器里执行入库，写入容器内的 PostgreSQL。

```sh
docker compose -f docker-compose.yml -f docker-compose.frontend.yml exec backend python -m scripts.ingest_knowledge
```

入库会调用当前模型的 Embedding 接口。配置模板使用百炼 `text-embedding-v3`，向量维度为 1024。切片保留标题层级，优先按段落、句末切分。默认子块最多 500 字符，父块最多 1500 字符。只有子块生成向量，检索命中时按父块去重并读取正文。重新入库按文档覆盖旧片段并清理多余的父子块。

可信本地资料可以用自定义目录导入。

```sh
uv run --locked python -m scripts.ingest_knowledge ./my-knowledge --trusted-local
```

填写 `TAVILY_API_KEY` 可启用公开资料查询。内部和公开检索均无结果时，系统会记录待补充主题。

### 审核并发布外部资料

查看缺口，为所选缺口暂存 UTF-8 文档。以命令输出的实际缺口和资料 ID 替换下方示例。审核人核对来源、内容和隐私后再发布。

```sh
uv run --locked python -m scripts.list_gaps --open
uv run --locked python -m scripts.knowledge_supplements stage 1 summary.md --source-url "https://example.org/communication"
uv run --locked python -m scripts.knowledge_supplements show 1
uv run --locked python -m scripts.knowledge_supplements approve 1 --reviewer "审核员"
uv run --locked python -m scripts.knowledge_supplements publish 1
```

可信本地补充资料使用 `--local-source` 记录来源。发布成功后，资料入库并关闭对应缺口。失败时保留已审核的快照，可重试发布。

### 审核公共经验案例

用户先确认一条 `learning_case` 记忆，再授权一份 12～400 字的 UTF-8 脱敏摘要。摘要写可独立理解的沟通方法，并去除姓名、联系方式、组织地点、私人对话原文和可识别的组合信息。受信任的操作者可提交、审核或撤回。

```sh
uv run --locked python -m scripts.public_cases submit "MEMORY_ID" --user-id "ACCOUNT_ID" --revision 2 --summary-file summary.txt --consent --deidentified
uv run --locked python -m scripts.public_cases pending
uv run --locked python -m scripts.public_cases approve "CASE_ID" --verified-deidentified
uv run --locked python -m scripts.public_cases reject "CASE_ID"
uv run --locked python -m scripts.public_cases withdraw "CASE_ID" --user-id "ACCOUNT_ID"
```

聊天可引用相关的已批准摘要。删除原个人记忆时，关联公共案例也会删除。

## MCP

聊天默认使用进程内工具。设置 `TOOL_BACKEND=mcp` 并重启后端，可改用本机 MCP 子进程。独立 MCP 客户端可在仓库根目录通过标准输入输出启动服务。

```sh
uv run --locked python -m mcp_server
```

工具提供沟通知识检索、已确认记忆查询和缺口记录。查询个人记忆时，由受信任的启动方传入 `--user-id` 并绑定到对应账号。聊天模式下由后端根据登录账号完成绑定。

## 数据库升级与账号迁移

更新本机后端前，对现有 PostgreSQL 执行一次幂等初始化。它会创建必要的表、字段和索引，原有知识片段可继续检索。通过新版入库程序重导后，文档会生成父子索引。

```sh
uv run --locked python -c "from app.core.db import init_db; init_db()"
```

旧浏览器工作区可迁移到已注册的账号。在原工作区页面的浏览器控制台读取标识。

```js
JSON.parse(localStorage.getItem('talkmate.workspace.v1'))?.userId
```

在连接同一个 PostgreSQL 的项目目录预览记录数量。核对来源和目标账号后，追加 `--apply` 进行迁移。

```sh
uv run --locked python -m scripts.migrate_workspace --workspace-id "local-旧标识" --username "目标用户名"
```

API 客户端应保存登录响应的会话 Cookie，并在写请求上发送 `X-TalkMate-Request: 1`。接口与排障信息见服务的 `/docs` 和 [API 错误与日志](API-ERRORS.md)。

## Compose 与对外部署

Compose 默认绑定本机回环地址，前端使用 8080，后端使用 8000。可在 `.env` 调整 `TALKMATE_WEB_PORT` 和 `TALKMATE_BACKEND_PORT`。容器使用独立的 `talkmate_postgres_data` 卷，普通的 `docker compose down` 会保留卷。

对外部署使用 HTTPS，在生效的后端配置中设置 `AUTH_COOKIE_SECURE=true`、`EXPOSE_DOCS=false`，并将 `TRUSTED_PROXY_IPS` 限定为实际反向代理。参见[安全与部署](SECURITY.md)。

## 离线验收

测试以模拟模型、向量和搜索服务运行。要覆盖数据库集成测试，`.env` 的 `DATABASE_URL` 需指向可访问的本机 PostgreSQL。测试使用临时 schema 隔离写入。

```sh
uv sync --locked
uv run --locked --offline pytest -q -rs
uv run --locked --offline python -m scripts.acceptance_phase5
npm --prefix frontend test
```

验收脚本在失败、跳过或发生外部 Python 网络尝试时返回非零退出码。性能细节见 [性能记录](PERF-BACKLOG.md)。

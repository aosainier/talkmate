# TalkMate 步骤 33 安全检查

默认部署面向本机。Compose 的前端和后端绑定 `127.0.0.1`，PostgreSQL 通过容器内部网络提供服务。登录会话由后端验证，私人数据按会话对应的账号查询。聊天和记忆接口均需要登录。对外部署使用 HTTPS，并设置 `AUTH_COOKIE_SECURE=true`。

## 密钥轮换

1. 在实际使用的供应商控制台创建新凭证。凭证曾被公开或在聊天中分享时，优先撤销对应旧凭证并补发。 [阿里云百炼 API Key](https://help.aliyun.com/zh/model-studio/get-api-key) · [Tavily 控制台](https://app.tavily.com/home)
2. 在本机 `.env` 更新相应的 `DEEPSEEK_API_KEY`、`OPENAI_API_KEY` 或 `TAVILY_API_KEY`。模型与向量化共用当前 LLM 供应商的密钥。Git 排除本机环境配置与常见私钥文件，使用 `.env.example` 保存配置模板。
3. 重启直接运行的后端，或按实际启动方式重建 Compose 服务以读取新环境。可以用 `docker compose config --quiet` 校验配置。
4. 在对应供应商控制台或受控的实际请求中验证新凭证后，撤销仍有效的旧凭证。`/health` 用于查看进程状态，模型凭证有效性由供应商调用验证。

使用步骤 30 的前端部署时，重建并等待服务就绪可用下面的命令。 [Docker Compose 启动文档](https://docs.docker.com/reference/cli/docker/compose/up/)

```powershell
docker compose -f docker-compose.yml -f docker-compose.frontend.yml up --wait
```

已经初始化的 Docker 数据库先在 `psql` 交互环境中修改 `talkmate` 角色密码。修改后在 `.env` 同步 `TALKMATE_POSTGRES_PASSWORD`，再带原数据卷重建 Compose 服务。直接运行在 Windows 上的 PostgreSQL 使用对应角色执行同样的交互式改密，再同步本机 `DATABASE_URL`。 [psql 密码命令](https://www.postgresql.org/docs/17/app-psql.html) · [PostgreSQL 镜像说明](https://hub.docker.com/_/postgres)

```powershell
docker compose exec postgres psql -U talkmate -d talkmate
```

```text
\password talkmate
\q
```

重建后检查后端数据库连接，成功时输出 `OK`。

```powershell
docker compose exec backend python -c "from app.core.db import check_connection; print(check_connection())"
```

## SQL 与工具边界

- SQL 值使用 Psycopg 参数绑定。动态 SQL 的表名由程序固定，并用 `psycopg.sql.Identifier` 处理。 [Psycopg 参数绑定](https://www.psycopg.org/psycopg3/docs/basic/params.html)
- 模型可请求知识检索和时间查询，执行前由程序核对工具名、字段和值。本轮内部检索无可用结果时，应用按同一主题发起外部搜索。知识、网页和案例内容以工具资料提供给模型，关键业务动作由应用代码控制。
- 后端请求日志使用路由模板和请求编号。模型日志记录耗时、用量和错误类型。

## 删除会话存档

受信任的部署操作者可按一个具名用户和会话清理复盘、分析、评分和已结束的模拟练习。用户可从该会话的历史请求地址获取 `thread_id`，从自己的 `GET /api/auth/me` 响应中获取 `user_id`，并将这两个标识告知操作者。

Docker 部署时，先在项目根目录用下面的命令预览。直接运行后端时，可将 `docker compose exec backend python` 换为 `uv run --locked --offline python`。

```powershell
docker compose exec backend python -m scripts.delete_archives --user-id '用户标识' --thread-id '会话标识'
```

核对范围后，在该命令末尾加上 `--apply`。命令会重新显示各类记录的数量，输入 `DELETE` 后永久删除本次预览对应的记录，并打印实际删除数量。会话历史、个人记忆、进行中的练习及预览后新增的存档保留。个人记忆可通过 `DELETE /api/memory/{memory_id}` 由所有者登录后带 `X-TalkMate-Request: 1` 请求头单独删除。

删除验证使用本机 PostgreSQL 的测试事务。通过聊天档案 API 读回测试数据，确认目标记录已消失、会话与其他归属的记录仍可读取。

```powershell
uv run --locked --offline pytest tests/test_delete_archives.py tests/test_tools_loop.py -q -rs
```

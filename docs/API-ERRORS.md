# TalkMate API 错误码与日志

后端为每个 HTTP 请求生成 `X-Request-ID`，并在响应头和本轮日志中使用同一个编号。可在浏览器网络面板中查看响应头，再按该编号查询后端日志。

## HTTP 错误码

- **400** 跨域预检被拒绝。检查请求来源和 Compose 前端端口是否匹配 CORS 配置。
- **404** 找不到路由、会话或记忆。会话或记忆归属不符时也返回 404。
- **405** 请求方法与路由定义不匹配。
- **409** 会话或记忆已被更新。重新读取当前历史或记忆版本后再提交。
- **422** 请求字段未通过校验，例如聊天内容为空、参数越界或格式错误。按 `detail` 中的字段位置和说明修正请求。
- **500** 后端发生未预期异常。用响应的 `X-Request-ID` 查找对应的异常类型和位置。
- **502** 聊天流程未能生成有效回复。按请求编号查看模型及聊天处理日志。
- **503** 当前无法读取或写入聊天记录或个人记忆。检查 PostgreSQL 连通性和初始化状态。

业务错误沿用 `{"detail":"说明"}`。422 的 `detail` 是 FastAPI 校验明细数组，未预期的 500 沿用纯文本 `Internal Server Error`，跨域预检错误由 CORS 中间件返回。

## 查看日志

从项目根目录运行以下命令可以查看最近的后端应用日志。

```powershell
docker compose logs --no-log-prefix --tail 80 backend | Where-Object { $_ -match '^\{' }
```

应用日志以单行 JSON 输出。公共字段包括 UTC 时间 `timestamp`、级别 `level`、模块 `logger`、事件 `event` 和 `request_id`。

- `http_request` 记录 `method`、路由模板 `route`、`status_code` 和 `duration_ms`。预检和未匹配路由的 `route` 可为 `null`。
- `llm_call` 记录配置的 `provider` 和 `model`、模型调用耗时 `duration_ms`、`outcome` 以及 `input_tokens`、`output_tokens`、`total_tokens`。供应商未提供用量时对应值为 `null`。耗时覆盖一次模型调用及其 SDK 重试，结构化输出的后续解析和业务降级由应用处理。
- 失败日志可带 `error_type`、`error_location` 或数据库 `sqlstate`。请求与模型日志使用路由模板、用量和异常元数据，应用日志中的故障定位使用请求编号。

# M8.3b — 会话问答的 SSE 进度与结果恢复

## 启用

保留原 POST /sessions/{session_id}/messages 和旧 /agent/chat 接口。
业务 API 已启用的前提下，配置 BUSINESS_STREAM_ENABLED=true 后重启 FastAPI。
无需新的数据库迁移，复用现有用户、会话、消息和 Checkpoint。
新的状态查询接口随业务 API 开启，独立于 SSE 开关。

## 调用协议

登录取得 JWT，创建普通或绑定私有知识库的会话。每轮生成一个唯一、
最长 64 个 ASCII 字母、数字、下划线或连字符的 Idempotency-Key。
重试同一轮时必须保留同一 key 和 query。

```bash
# TOKEN 为登录取得的 JWT，SID 为有权限的会话 UUID。
KEY="$(python -c 'import uuid; print(uuid.uuid4().hex)')"
curl -N --fail-with-body -X POST "http://127.0.0.1:8000/sessions/$SID/messages/stream" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: $KEY" \
  -d '{"query":"What is the main topic of this document?"}'
```

浏览器使用 fetch POST 和 ReadableStream 解析 SSE（原生 EventSource 不支持 POST
及自定义 Authorization 请求头）。代理部署时还需关闭响应缓冲并配置读取超时；
服务每 10 秒空闲时发送心跳注释。响应禁止缓存。

| 事件 | 数据 |
|---|---|
| stream_open | idempotency_key，表示连接已开启，不代表 DB 已接收 |
| stage | sequence、stage、state、可选 elapsed_ms；只含执行状态，不含问题、文档、Prompt 或生成文本 |
| done | idempotency_key、turn（持久化的 user/assistant 消息及引用） |
| error | idempotency_key、http_status、统一 error 对象（含服务 request_id） |

鉴权、请求参数、会话归属错误或无并发槽位在流开启前以正常 HTTP 错误返回。
流开启后 HTTP 200 只表示传输开始，客户端必须根据最终 done/error 判断结果。
终端错误可能是 409、502、504 等；不会把失败伪装成成功答案。
SSE 的 X-Process-Time-Ms 是响应头生成前耗时，不是最终端到端延迟。

阶段事件由每次请求独立的 ContextVar 发布，队列最多 32 条；
慢客户端可能丢失旧阶段事件，sequence 可识别缺口。阶段事件不持久化、
不支持 Last-Event-ID 补播。终端事件独立于此队列，正常传输情况下不会被挤出。
生成结果先通过现有引用校验（启用时含语义校验）及业务数据库提交，
再通过 done 返回。当前不是逐 Token 输出。

## 断线或超时

```bash
curl -sS "http://127.0.0.1:8000/sessions/$SID/messages/$KEY/status" \
  -H "Authorization: Bearer $TOKEN"
```

- 404：无权限或尚未写入 pending；刚开始时可能短暂为 404，先确认会话和 key，
  稍候再查询。若需重新提交，使用原 key 及原 query。
- pending：已占用该轮请求；继续查询，不换 key 再次调用模型。
- completed：turn 包含数据库中原始答案与引用；可直接展示，
  或用原 key/原 query 重新 POST，返回相同结果，不重复调用 Agent。
- failed：失败后沿用原有保守恢复机制，不自动重放存在歧义的 Checkpoint。
  进程崩溃也可能留下 pending；本阶段没有跨 Checkpoint/消息表的自动修复。

流断开或等待超时只取消 HTTP 等待，实际任务继续运行，并在完成后释放共享 Agent
信号量槽位。若超时，客户端可通过状态接口确认是否最终成功。并发槽位仍为原配置；
不新增独立无限队列。重启后的已提交结果可查询，进程内执行中的任务没有跨进程续跑保证。

## 验收

```bash
python -m compileall -q app migrations tests
python -m pytest -v tests/test_sse_protocol.py tests/test_conversation_sse.py \
    tests/test_conversation_api.py tests/test_knowledge_agent.py \
    tests/test_agent_api.py tests/test_agent_memory.py -rs
# 已配置独立可丢弃的 TEST_BUSINESS_DATABASE_URL 时：
python -m pytest -v tests/test_conversation_sse.py -k postgres -rs
```

测试使用可控 fake LLM/检索器，覆盖阶段顺序、所有权隔离、幂等、错误、超时、
槽位释放、私有引用和 PostgreSQL 重启。无需真实 LLM 额度。真实网络代理下的
断线、首事件延迟及端到端体验还需要后续部署验收。

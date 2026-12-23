# M6: 多用户会话业务层

## 兼容边界

原 feature/retrieval-service 的 /retrieve、/search、/rerank、/rag、/agent/chat、
/agent/threads/.../history、检索与 Agent 评估脚本均保留。默认 BUSINESS_ENABLED=false；
未安装业务依赖时不加载新路由。旧 API Key 仍属于单运营者，JWT 仅用于新业务接口。
不改变检索、重排、RRF、上下文构建、证据保留和引用校验算法；不迁移旧会话记录。

新业务会话由服务端生成 UUID 和 biz_ 前缀的 LangGraph thread_id，客户端不能指定
内部 thread_id。旧 HTTP Agent 线程由 API Key + 外部 thread_id 的 HMAC 生成，
与新线程命名空间隔离。业务消息表保存完整聊天记录，Checkpoint 保存有界短期记忆
及工作流状态。证据引用和改写后的问题保存在 assistant 消息的 JSONB metadata 中。
不在消息表复制完整 Agent trace。数据库连接由应用 lifespan 管理，SQLAlchemy async
连接池与 LangGraph Saver 独立；业务模式要求 PostgreSQL Checkpoint。

## 安装和运行

在原项目虚拟环境执行（不要重新安装 PyTorch、FAISS、模型）：

```bash
git fetch origin
git switch feature/conversation-management
pip install -r requirements-conversation.txt

# 使用独立业务库（推荐）或已有专用 agent_memory 库。
# 配置 BUSINESS_DATABASE_URL，密码特殊字符需 URL 编码。
# PostgreSQL 连接字符串示例（仅示例，勿使用其中的占位符作为真实密码）：
# postgresql+psycopg://USER:PASSWORD@127.0.0.1:15432/agent_memory
# 若仅有 Unix socket，URL query 可设置 host=/absolute/socket/path&port=15432。
# 保留原 AGENT_POSTGRES_DSN、AGENT_API_KEY、LLM_*、索引与模型配置。
# 启用前用 python -c 'import secrets; print(secrets.token_urlsafe(48))'
# 生成独立 JWT 密钥，写入仅本用户可读的 .env；不要提交 .env。

python -m alembic upgrade head
python -m alembic current
```

迁移只管理 users、sessions、messages 和专用 conversation_alembic_version；
不会修改 Checkpoint 表。若目标库已有同名业务表，不要覆写或 stamp，先检查冲突。
迁移成功后，在 .env 设置：

```dotenv
AGENT_ENABLED=true
AGENT_MEMORY_BACKEND=postgres
BUSINESS_ENABLED=true
BUSINESS_TOKEN_MINUTES=30
BUSINESS_POOL_SIZE=5
```

BUSINESS_DATABASE_URL 和 BUSINESS_JWT_SECRET 必须已配置。
仍使用单个 Uvicorn worker（沿用模型复用和旧 Agent 进程内并发设计）：

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

关闭业务模块只需 BUSINESS_ENABLED=false 后重启服务，不删除数据库记录。
不要为了回滚代码执行 downgrade，downgrade 会删除业务三表和历史消息。

## 数据模型与 API

- users: UUID 主键，规范化用户名全局唯一，Argon2id 密码哈希。
- sessions: UUID，user_id 外键，thread_id 唯一，标题，创建/更新时间、软删除时间。
  联合索引 (user_id, created_at, id)，只包含未删除会话。
- messages: BIGINT 自增主键，session_id 外键，角色、文本、request_id、状态、
  JSONB metadata、创建时间。每问每答分别占一行；(session_id, request_id, role) 唯一。
  (session_id, id) 支持消息游标分页；部分唯一索引限制每个会话最多一个 pending 用户消息。

| Method | Path | 功能 |
|---|---|---|
| POST | /auth/register | username (3–64)、password (12–128)，返回用户 ID |
| POST | /auth/login | 返回短期 JWT access_token |
| POST | /sessions | 创建会话（title 可选） |
| GET | /sessions?limit=20&cursor=UUID | 按 created_at、id 倒序 |
| GET | /sessions/{id} | 会话详情 |
| PATCH | /sessions/{id} | 修改 title |
| DELETE | /sessions/{id} | 幂等软删除 (204)，pending 时 409 |
| GET | /sessions/{id}/messages?limit=20&cursor=ID | 消息按 id 倒序 |
| POST | /sessions/{id}/messages | body: {"query":"..."}，需 Idempotency-Key |

注册与登录以外均需 Authorization: Bearer <JWT>。所有会话读取及写入都按当前用户 ID
过滤；跨用户返回 404。分页返回 items 与 next_cursor（null 表示结束）；limit 1–100。
cursor 是上一页返回的 next_cursor，不是页码；会话列表按不可变创建时间排序避免改标题
或新消息导致翻页重复；非数据库快照，期间插入/删除可能改变可见集合。
新的消息在列表顶部，客户端可将当前页反转以按时间顺序显示。

## 幂等、事务和失败语义

1. 短事务对所属 session 行执行 SELECT FOR UPDATE，检查幂等键、未完成状态，
   写入 pending 用户消息并提交。相同 key 不同 query 返回 409。
2. 释放事务及业务 DB 连接后调用现有 ConversationEngine，复用 Agent 并发限制和
   asyncio.shield 接口等待超时语义。不会在 LLM 执行期间持有业务数据库行锁。
3. 成功后另一个短事务将用户消息标记 completed，同时插入 assistant 消息，
   更新时间，一起提交。重复完成的 key 返回原始两条消息，不再次调用 Agent。
4. 429 可能发生在槽位饱和时，稍后用原幂等键重试。504 仅表示接口等待超时，
   后台任务可能继续完成。可先用 GET messages 检查状态；pending 时重复请求为 409。
5. 若 Agent 或最终提交异常，尽力标记 failed；若进程中断或 DB 不可用，
   pending 可能保留。Checkpoint 与业务事务没有跨连接原子提交能力，故未完成或
   failed 的会话禁止继续生成，避免自动重放导致历史重复。用户可新建会话继续。
   failed 可以软删除；遗留 pending 需运维确认任务终止并对照 Checkpoint 后人工处置。
   不宣称端到端 exactly-once，也不自动重试不确定的 LLM 调用。

软删除仅在业务层隐藏会话，不清除历史消息与 checkpoint。真实删除、保留期限、
灾难恢复、审核日志、用户禁用、刷新/吊销 JWT、登录限速及多 worker 全局限流
均为后续功能。当前密码哈希工作有进程内并发限制（不是登录频率限制）；对外部署应
加 TLS、网关限速、独立最小权限数据库用户，并做好密钥管理与备份。

## 验收

```bash
pip install -r requirements-conversation-test.txt
python -m compileall -q app migrations tests
python -m pytest -q tests/test_conversation_api.py
python -m pytest -q tests/test_main.py tests/test_agent_api.py tests/test_agent_memory.py tests/test_config.py tests/test_routes.py tests/test_http_benchmark.py
```

无真实 PostgreSQL 时，新业务 API 测试使用 SQLite 及 InMemorySaver，仅验证逻辑
与接口，不验证 PostgreSQL 行锁、JSONB、迁移或 Checkpoint 重启恢复。
真实 PostgreSQL 用例需一个新建、可丢弃的数据库（**禁止使用现有业务或实验库**）：

```bash
export TEST_BUSINESS_DATABASE_URL='postgresql://USER:PASSWORD@127.0.0.1:15432/conversation_test'
python -m pytest -q tests/test_conversation_api.py -k postgres -rs
```

该测试执行迁移及 Alembic schema 检查、真实 PostgreSQL 同会话并发幂等、服务重启
后业务消息与 Checkpoint 恢复。使用 Fake LLM 与检索器，不产生 API 费用。
测试不擦除数据库；结束后由操作者清理专用测试库。

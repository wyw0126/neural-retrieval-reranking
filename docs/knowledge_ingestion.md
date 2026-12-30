# M8.1 知识库资源与文本入库验收

## 已实现范围

新增 migration 0002_knowledge（0001 不变），`knowledge_bases`、
`knowledge_documents`、`knowledge_chunks` 三表。复用 JWT、异步数据库连接池和用户表。
私有文本仅存 PostgreSQL，不改公共 MS MARCO 或 FAISS。文件名仅用于展示，
不作为文件系统路径；当前保存解码后的完整文本和原始上传字节 SHA-256，
不保存原始二进制文件（不能无损下载含 BOM 的原始字节）。支持 TXT/Markdown，暂不支持 PDF/DOCX。
上传和分段在短数据库事务前执行；重新校验所属知识库并以行锁串行化同库写操作，
在一个事务中保存文档及分段；同库相同原始字节重复上传返回原文档（HTTP 200）。
设置上限：每用户 50 库、每库 100 文档、单文档 1 MiB、最多 4096 分段、
4 个在途读取/解析槽位，上传读取期限 30 秒。原文通过 text/plain 接口访问。
UUID 游标按 ID 升序，分段按 ordinal 升序，分页不是跨修改的快照。

本阶段状态为 parsed，未执行 embedding、向量索引或知识库 Agent 绑定。
`content_version` 随文档新增/删除增加，用于下一阶段索引一致性；重复上传不增版本。
删除为硬删除，删除分段及文档，旧会话与 Checkpoint 不涉及。
不要在正式用户数据上运行 downgrade 或删除验收库以外的数据。

## 先在独立可丢弃的数据库测试

保持已有业务 DSN、安全密钥和模型配置不变，pytest 使用先前已配置的
TEST_BUSINESS_DATABASE_URL（必须是专门的可丢弃 PostgreSQL 库，不可使用业务数据库或 Checkpoint 库）。

```bash
python -m compileall -q app migrations tests
python -m unittest discover -s tests -p test_knowledge_chunking.py -v
KNOWLEDGE_ENABLED=false python -m pytest -q tests/test_knowledge_api.py tests/test_conversation_api.py -rs
# 必须确认 TEST_BUSINESS_DATABASE_URL 是独立测试库后再执行：
KNOWLEDGE_ENABLED=false python -m pytest -v tests/test_knowledge_api.py tests/test_conversation_api.py -k postgres -rs
```

上述 HTTP 测试模拟检索与 LLM，无付费模型调用；PostgreSQL 测试验证迁移一致性、
同库并发上传去重与重启恢复。若缺少依赖，使用项目原 requirements-conversation-test.txt。
如果 PostgreSQL 测试被跳过，不能作为真实库通过的证据。

## 独立服务启用（验收后）

使用旧业务 DB 或专门的新 DB 前先确认配置与备份；不要将迁移指向测试/业务以外的数据库。
服务关闭时通过配置指向需要升级的业务数据库并执行：
```bash
python -m alembic current
python -m alembic upgrade head
python -m alembic current
```
确认版本为当前 head（0004_session_knowledge）后，在原 FastAPI 启动环境加 `KNOWLEDGE_ENABLED=true`，
并保留已验证的 BUSINESS_ENABLED=true、AGENT_ENABLED、POSTGRES 配置和模型路径。
只重启 FastAPI；若关闭新功能，旧业务 API 也需要当前 0004 迁移，但关闭新功能不需要降级迁移。

## 接口

所有请求使用原业务 JWT（Authorization: Bearer <token>），不是旧 Agent API Key。
`POST /knowledge-bases` JSON：{"name":"My KB","description":"Optional"}
`GET /knowledge-bases`、`GET/PATCH/DELETE /knowledge-bases/{base_id}`
PATCH 可单独改名称/描述；DELETE 不可恢复。
`POST /knowledge-bases/{base_id}/documents?filename=sample.md`：原始 UTF-8 文本请求体，
Content-Type: text/plain、text/markdown 或 application/octet-stream。
不使用 multipart；Web 上传可直接发送文件字节。无需额外上传依赖。
`GET /knowledge-bases/{base_id}/documents`
`GET/DELETE /knowledge-bases/{base_id}/documents/{document_id}`
`GET /knowledge-bases/{base_id}/documents/{document_id}/source`
`GET /knowledge-bases/{base_id}/documents/{document_id}/chunks`
列表支持 limit 和 next_cursor。404 统一用于不存在或无权限，401 用于未鉴权，
413 文件过大，415 类型不支持，422 内容非法，429 上传过载，503 功能未启用。

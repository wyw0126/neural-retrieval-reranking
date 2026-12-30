# M8.2a — 私有知识库向量化及精确检索

## 数据库和接口
在原 business database 上执行 `python -m alembic upgrade head`，迁移 0003 添加
`knowledge_documents.indexed_model`（模型哈希、维度、长度、编码合同）和
`knowledge_chunks.embedding`（little-endian float32、单位归一化）。原公共 FAISS 不变。

使用 JWT（不是旧 Agent API Key）：
- POST /knowledge-bases/{base_id}/documents/{document_id}/index：同步触发，成功 200/ready。
- POST /knowledge-bases/{base_id}/search：{"query":"apple","retrieve_top_k":10,"rerank_top_k":5,"use_reranker":true}。
  返回 chunk ID、文本、得分、文档 ID、文件名、原文字符偏移与知识库版本。
- 原始上传仍返回 parsed。无 ready 文档时检索返回空结果；模型不一致返回 409。
  无权访问返回 404，不回退公共语料。重建期间原 ready 文档仅在模型匹配时可检索。
- 编码前按真实 Bi-Encoder tokenizer 检查长度，过长递归拆分并保存偏移。
  Cross-Encoder 仍沿用原 pair 截断设置；未做 pair-aware 重切片。
- 先读取数据，释放事务，再计算；最终持有知识库行锁发布或校验版本。
  数据库向量是权威来源，无额外索引文件。每库最多 4096 ready chunks，独立计算槽位 2，
  共享现有模型/锁/引擎槽位。同步编码失败保留原状态；没有后台任务，客户端可重试。
  并发同模型索引可能重复计算，但只发布一次。单机 SQLite 用于功能测试，生产并发依赖 PostgreSQL 行锁。

## 验收
```bash
python -m compileall -q app migrations tests
python -m pytest -v tests/test_knowledge_chunking.py tests/test_knowledge_schemas.py \
  tests/test_knowledge_vectors.py tests/test_knowledge_search.py \
  tests/test_knowledge_api.py tests/test_conversation_api.py -rs
```
配置独立、可丢弃的 TEST_BUSINESS_DATABASE_URL 后再执行 PostgreSQL 测试。
API 测试使用 stub embedding，不能代替真实模型的效果与性能验证。
M8.2b 的私有 FAISS 快照代码见 knowledge_index_cache.md；Agent 会话绑定代码见 knowledge_agent.md，仍待集成验收。

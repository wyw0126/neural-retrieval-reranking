# M8.3e — 业务 API 限流与安全边界

现有 JWT（HS256、issuer/audience/过期校验）、Argon2id、用户/知识库所有权检查、幂等键、
Agent/索引并发槽位及 LLM 熔断继续保留。新增防护仅适用于业务会话、认证及私有知识库路由，
默认关闭；旧 /agent、/rag、检索实验和 /metrics 不受影响。无新增数据库表；默认内存模式无新增依赖。

## 配置（启用后生效）

| 配置 | 默认 | 说明 |
|---|---:|---|
| BUSINESS_SECURITY_ENABLED | false | 业务入口防护开关，要求 BUSINESS_ENABLED |
| BUSINESS_AUTH_RATE_PER_MINUTE | 10 | 单个来源每分钟补充令牌数 |
| BUSINESS_AUTH_BURST | 5 | 单来源桶容量 |
| BUSINESS_AUTH_GLOBAL_RATE_PER_MINUTE | 120 | 认证接口进程全局补充速率 |
| BUSINESS_AUTH_GLOBAL_BURST | 30 | 全局认证桶容量 |
| BUSINESS_USER_RATE_PER_MINUTE | 120 | 已验签 JWT 用户所有请求的补充速率 |
| BUSINESS_USER_BURST | 30 | 用户通用桶容量 |
| BUSINESS_COMPUTE_RATE_PER_MINUTE | 12 | 同一用户重操作补充速率 |
| BUSINESS_COMPUTE_BURST | 4 | 重操作桶容量 |
| BUSINESS_RATE_MAX_IDENTITIES | 10000 | 每种身份桶表的最大条目数 |
| BUSINESS_JSON_MAX_BYTES | 65536 | JSON 请求实际读取字节上限 |
| BUSINESS_JSON_TIMEOUT_SECONDS | 10 | JSON 请求体读取期限 |

这些只是可调整的初始值，不是实际生产负载测量或 SLA。

## 执行路径与边界

- 自定义 FastAPI APIRoute 在 JSON 解析前对注册/登录做认证限流；错误密码、无效 JSON
  和重复注册都是认证尝试。每个来源和进程全局桶必须同时有令牌才放行。
- 来源只采用 ASGI scope 的 client 地址，IPv4-mapped IPv6 与对应 IPv4 统一，原生 IPv6
  聚合为 /64；不自行读取 X-Forwarded-For。直接部署时关闭不必要的代理头信任；有反向代理时
  只信任明确控制的代理，由代理覆盖外部转发头。共享 NAT 的用户共享认证额度。
- 业务鉴权依赖先验证 JWT，再按其签名保护的 UUID sub 消耗用户额度，在查询用户表与业务
  数据库之前完成限流。用户存在性与各资源归属仍照常检查；无效 JWT 不建用户桶。
- POST 问答（同步/SSE）、上传、索引和知识库搜索额外共用重操作桶。所有合法身份请求，
  包含幂等重放及状态轮询，仍需通用额度；重放也占对应操作额度但不增加重复 LLM 调用。
  未获重操作额度时不会消耗通用额度。限流发生于幂等 claim 之前，不制造 pending 消息。
- Token Bucket 按单调时钟计算连续补充；原子检查并扣减（同一事件循环同步代码无 await）。
  不为请求排队、不 sleep 等待额度。拒绝返回 429 BUSINESS_RATE_LIMITED 和 Retry-After。
  每桶表有硬容量；只淘汰经过完整恢复时间的静默条目；满且都未恢复时拒绝新身份。
  重启清空状态，各进程独立，不能直接当成多 worker 的统一配额。
- JSON 路由在 FastAPI 解析前检查 Content-Length、实际流字节数、读取时间；16 个
  读体槽位限制同时读取；原始文档上传沿用现有 1MiB、30s 和独立上传槽位，
  不受 JSON 上限影响。压缩 JSON 拒绝；已读取 JSON 重新提供给框架，
  后续 receive 转发原 ASGI receive 以保留 SSE 断开信号。
- 成功业务响应附加 no-store/nosniff，拒绝限流响应 no-store；JWT 签名密钥启用防护时
  禁止与 LLM 密钥相同。原有参数和文件名安全校验仍生效。
- 指标 nrr_business_rate_limited_total{policy="auth_global|auth_source|user|compute"}
  与 nrr_business_security_enabled，不包含用户 ID、IP 或请求内容。

内存模式尚未覆盖：分布式配额、反向代理连接数/全局请求体防护、恶意 JWT 洪泛、DDoS、账户维度
密码猜测、WAF、全量安全审计与提示注入治理。应用内的限流不能替代这些基础设施。
读取槽位在 JSON 读取完成后释放，整体 HTTP 并发仍依赖服务端连接限制和既有计算槽位。

## 验收

```bash
python -m compileall -q app scripts tests
python -m unittest discover -s tests -p test_business_guard.py -v
python -m pytest -q tests/test_business_guard.py tests/test_llm_resilience.py \
    tests/test_conversation_api.py tests/test_conversation_sse.py \
    tests/test_knowledge_api.py tests/test_monitoring.py
```

离线 ASGI 测试使用模拟用户身份，验证桶时钟/并发、来源头伪造、JSON 超限、超时、旧路径兼容。
新增 SQLite + JWT + SSE 业务集成用例使用现有测试依赖与模拟模型，无需购买 LLM 请求。
真实 PostgreSQL 测试仍需显式配置可丢弃数据库；不以模拟测试宣称生产级可靠性。

## M8.3f — Redis 分布式限流（可选）

参考 [New API 的入口限流](https://github.com/QuantumNous/new-api) 中 Redis 计数与
过期时间、IP 与用户分别配额的思路，以及 [limits](https://github.com/alisaifee/limits)
提供的成熟异步固定窗口实现。直接复用其 Redis Lua 原子计数能力，不自行编写限流脚本。

安装 `python -m pip install -r requirements-rate-limit.txt` 后设置：

| 配置 | 默认 | 说明 |
|---|---|---|
| BUSINESS_RATE_BACKEND | memory | redis 启用共享固定窗口 |
| BUSINESS_RATE_REDIS_URL | 空 | redis:// 或 rediss://，不允许 URL 查询参数 |
| BUSINESS_RATE_REDIS_PREFIX | nrr:business:rate:v1 | 相同部署实例应使用相同前缀、DB 和限流配置 |
| BUSINESS_RATE_REDIS_TIMEOUT_SECONDS | 1 | 整次准入检查及 Redis 连接/读写超时 |
| BUSINESS_RATE_REDIS_POOL_SIZE | 16 | 每进程 Redis 连接池上限 |

需要 BUSINESS_ENABLED=true 与 BUSINESS_SECURITY_ENABLED=true。
四种 *_RATE_PER_MINUTE 为每个 60 秒窗口内的请求数；*_BURST 和 MAX_IDENTITIES
仅供内存模式使用。窗口从首次命中开始计时。固定窗口边界可能允许短时间两倍额度，
不能代替 Agent、检索、索引的进程内并发槽位。各限流策略独立按 key 原子计数；
先检查来源/重操作，再检查认证全局/用户通用额度；若第二项拒绝，第一项额度不回滚。
limits 的 hit() 在窗口内也计入被拒绝的尝试，但不会延长已有窗口。不同配置会产生不同
限流 key；变更配额须统一部署配置。Redis 键自动过期，不需要应用自身清理身份桶。

启动时检查 Redis 可达性（PING），失败则不进入就绪状态。运行中 Redis 错误、连接池
耗尽或准入超时返回 HTTP 503 BUSINESS_RATE_BACKEND_UNAVAILABLE，Retry-After: 1；
正常超额返回 429 + 窗口剩余时间。失败不回退到内存、不自动重试、不保证未扣额度。
旧检索、研究接口仍保持原路径；PostgreSQL 用户/会话/Checkpoint 不迁移到 Redis。
Redis 建议独立部署、限制网络访问、启用认证，使用 noeviction 防止错误清除活跃额度。
Redis 重启若未恢复计数会重置配额；不宣称高可用、集群模式或分布式并发限制。

新增 Prometheus 指标：nrr_business_rate_redis_enabled、
nrr_business_rate_backend_errors_total。沿用 nrr_business_rate_limited_total。
无用户 ID、IP、Redis URL 等标签。

### 验收

```bash
python -m unittest discover -s tests -p 'test_redis_guard.py' -v
# 显式指向可用测试 Redis（不要使用共享生产认证凭证）
# export TEST_RATE_LIMIT_REDIS_URL='redis://127.0.0.1:16379/0'
python -m unittest discover -s tests -p 'test_redis_guard.py' -v
```

真实测试使用随机前缀与独立连接池，检查 20 并发共享 4 个重操作额度、用户隔离、
关闭连接池后重新连接仍保留额度以及过期恢复。没有 FLUSHDB 或清除其他键的操作。
未配置 TEST_RATE_LIMIT_REDIS_URL 时真实测试跳过；故障、HTTP 接口与取消测试使用模拟后端。

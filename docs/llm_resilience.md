# M8.3d — LLM 上游故障治理

通过共享 LLMClient 在同一个服务进程内对 Agent、RAG、业务问答的上游请求统一治理。
不修改检索模型、索引、上下文预算、Checkpoint 或数据库 schema。不引入 Redis。
默认关闭，原有固定模型消融实验保持原配置。

## 配置

```dotenv
LLM_RESILIENCE_ENABLED=true
LLM_CIRCUIT_FAILURE_THRESHOLD=3
LLM_CIRCUIT_COOLDOWN_SECONDS=30
LLM_RETRY_BACKOFF_CAP_SECONDS=8
LLM_MAX_RETRIES=2
LLM_TIMEOUT=60
```

- 每次 HTTP attempt（不是每个用户问题）计数。408、429、500、502、503、504、
  网络异常及超时计为临时故障；有效 API 响应清零连续临时故障计数。
  400/401/403 等不可重试状态、响应解析错误及取消不计入该计数。
- Closed 达到阈值即 Open；Open 快速拒绝新上游调用；冷却后仅一个请求获得 Half-open
  探测权。成功回到 Closed；失败、取消或非临时错误重新进入 Open。
  epoch 防止进入 Open 之前发出的请求迟到后覆盖新状态。
- 全抖动指数退避，尊重有效 Retry-After（秒数/HTTP-date）。如果 Retry-After 超过本地
  单次退避上限，结束该调用的重试。该策略不实现跨请求供应商限流配额。
- 启用后，LLM_TIMEOUT 同时作为单次 HTTP attempt 的异步等待期限。
  HTTP 客户端取消不证明上游计算停止；已执行的尝试可能仍计费。
  Agent/RAG HTTP 等待超时与实际工作生命周期仍分开，保证后台任务占用槽位至完成。
- 熔断拒绝返回 HTTP 503、LLM_CIRCUIT_OPEN 和 Retry-After；SSE 使用现有错误事件协议。
  触发熔断的实际失败保留既有 502/503 分类。业务幂等请求沿用原有失败/重放语义。
  引用修复阶段的 LLM 请求异常在启用时向上抛出，避免将服务故障记录成证据不足。
  不自动切换模型、不跳过引用验证、不跨知识库检索。
- 此行为为单进程、单 LLMClient 状态，重启清空，不保证多 worker 全局一致。
  尚未实现每用户限流、跨进程熔断、备用模型或端到端硬执行预算。

## 离线验收

不需要模型权重、PostgreSQL 或真实 LLM API，不消耗额度：

```bash
python -m compileall -q app scripts tests
python -m unittest discover -s tests -p test_llm_resilience.py -v
python -m pytest -q tests/test_llm_client.py tests/test_llm_resilience.py \
    tests/test_agent_api.py tests/test_rag_api.py tests/test_conversation_api.py \
    tests/test_conversation_sse.py tests/test_monitoring.py tests/test_monitoring_agent.py
```

真实 PostgreSQL 可丢弃测试库需按既有文档配置；未经配置的集成测试会跳过。
MockTransport 测试不代表真实网关吞吐、生产压测或跨进程故障恢复。

## 监控

新增以下指标，原指标名称不变：

- `nrr_llm_circuit_enabled`：0/1（开关）
- `nrr_llm_circuit_state`：0 closed / 1 open / 2 half-open（最近一次实际状态转换）
- `nrr_llm_circuit_rejected_total`：被熔断器拒绝的上游尝试次数（未发 HTTP）
- 继续使用 `nrr_llm_attempt_duration_seconds`、`nrr_llm_retries_total`、
  `nrr_api_errors_total{code="LLM_CIRCUIT_OPEN"}` 区分真实尝试和主动拒绝。

Open 冷却结束不会主动向供应商发探测请求；下一次实际调用才进入 Half-open。
指标属于过程内状态，不应仅因无流量时 gauge 保持 Open 而推定供应商仍故障。

# M8.3c — Prometheus 指标和 Grafana 运维面板

默认关闭，无数据库迁移。保留既有接口、SSE、实验 trace、API Key/JWT 和模型加载机制。
一套应用实例一个 CollectorRegistry，使用 ContextVar 将监控实例传递给 Agent 图、异步任务及
to_thread；只在启用时导入 prometheus-client。适用于当前单 Uvicorn worker 的模型服务。
不支持同一 scrape 目标的多进程指标合并；如果部署多实例，需要独立 scrape 并按实例聚合，
数据库全局队列快照不可跨实例求和。

## 1. 指标与口径

| 指标（nrr_ 前缀） | 类型 | 固定标签/定义 |
|---|---|---|
| http_requests_total | Counter | HTTP method、路由模板、HTTP status；未发送响应头为 none |
| http_request_duration_seconds | Histogram | method、路由模板；整个 ASGI 请求，包括 SSE 发送 |
| http_inflight / ready | Gauge | 当前 HTTP 连接处理数、应用生命周期就绪 |
| api_errors_total | Counter | 固定 error code、status；包含 SSE 内的错误 |
| sse_streams_total / sse_duration_seconds | Counter / Histogram | done、error、incomplete；独立于 HTTP 200 |
| agent_node_duration_seconds | Histogram | node、outcome；每次节点调用，包含多轮迭代 |
| work_active / work_capacity | Gauge | agent、rag、retrieval、knowledge_compute |
| work_duration_seconds | Histogram | pool、outcome；实际槽位任务处理时间，不等于客户端等待 |
| work_rejected_total | Counter | pool；入口无槽位拒绝（非所有 429） |
| retrieval_queue_seconds | Histogram | 获取原生检索信号量等待时长，线程池尚未开始的排队不包含 |
| llm_attempt_duration_seconds | Histogram | outcome；每次真实上游 HTTP 请求，包括重试和 JSON 解析 |
| llm_retries_total / llm_json_repairs_total | Counter | 实际开始的 HTTP 重试、Schema 修复生成 |
| llm_tokens_total / llm_usage_missing_total | Counter | kind=prompt/completion/total；有效上游解析结果中的 usage、缺失 usage 的响应 |
| index_jobs | Gauge | status=queued/running/succeeded/failed，数据库状态快照 |
| index_job_snapshot_ok / index_job_snapshot_timestamp_seconds / index_queue_enabled | Gauge | 快照有效性、上次成功的 Unix 秒时间、队列启用状态 |
| index_job_transitions_total / index_worker_errors_total | Counter | 观测到的 worker 提交动作和循环/心跳错误 |

HTTP 200 对 SSE 仅表示传输开始，SSE terminal done 才是应用完成通知；即使 SSE 超时或断线，
被 shield 的实际任务仍可能完成。实际任务完成=执行未抛异常（包括有依据的拒答），不是答案正确率。
知识库 compute 槽包括 Worker 的领取和执行，空轮询只影响瞬时占用，不纳入 work 耗时；
索引是否成功由 job 状态、转移指标判断。后台动作计数是进程内观测，不是数据库审计日志。
领取前模型变更/租约耗尽导致的终态变化可由快照发现，不保证所有这种终态都计入动作计数。

每 15 秒用短查询采集 PostgreSQL job 数，超时 5 秒，与 scrape 分开，不读取内容或向量。
采样失败保留前一份快照并置 snapshot_ok=0；面板过滤无效快照。Token 不重复计算 chat_json
聚合值，缺失或失败请求的账单未知，因此 usage 仅为可观测用量下界，不等于完整账单。
Histogram 使用秒，P95 为桶内估计；低请求量时对分位数需谨慎解读。

保留现有 Request ID 日志，但不会将 request_id、user/session/job UUID、问句、私有文档、模型
原文、API URL 或密钥作为标签。不做 OpenTelemetry 分布式 tracing，不声称已部署外部告警通知。

## 2. 安装和测试（不消耗模型额度）

```bash
python -m pip install -r requirements-monitoring.txt
python -m compileall -q app migrations tests
python -m pytest -v tests/test_monitoring.py tests/test_monitoring_agent.py \
  tests/test_llm_client.py tests/test_api.py tests/test_agent_api.py \
  tests/test_conversation_sse.py tests/test_knowledge_jobs.py -rs
```

若 TEST_BUSINESS_DATABASE_URL 已指向独立可丢弃测试库，原有真实 PostgreSQL 测试也会执行。
测试用 fake retrieval/LLM 或 HTTPX MockTransport；不会调用付费接口。运行前关闭 shell 中
已有的 METRICS_ENABLED（或置 false），测试自行构造启用配置及独立测试 Token。

## 3. 实际服务启用（Linux 单 worker）

从仓库根目录运行一次，创建未跟踪的监控密钥文件；不要覆盖已经配置的 token：

```bash
umask 077
mkdir -p deploy/monitoring/runtime/prometheus
if [ ! -s deploy/monitoring/runtime/metrics-token ]; then
    python -c 'import secrets; print(secrets.token_hex(32))' > deploy/monitoring/runtime/metrics-token
fi
chmod 600 deploy/monitoring/runtime/metrics-token
export METRICS_ENABLED=true
export METRICS_TOKEN="$(cat deploy/monitoring/runtime/metrics-token)"
```

在上述 shell 中停止旧 FastAPI 服务并按原先模型、数据库、Agent 配置重新启动，
例如 `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1`。
已有 GPU/配置环境变量需保留；不要重启 PostgreSQL。不要把 token 写入仓库。
默认返回 404；启用后无有效 token 返回 401。验证：

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/metrics
curl -fsS -H "Authorization: Bearer $(cat deploy/monitoring/runtime/metrics-token)" \
  http://127.0.0.1:8000/metrics | grep '^nrr_ready '
curl -fsS http://127.0.0.1:8000/health
```

正常应为 401、nrr_ready 1.0、HTTP 200。scrape 本身不调用 LLM、模型或数据库，也不计入业务请求。

## 4. Prometheus + Grafana（可选，需要 Docker Compose 权限）

提供 Linux host-network Compose 配置。监控端口仅绑定服务器 loopback；
默认 FastAPI 地址为 127.0.0.1:8000，如果原服务端口不同，修改 prometheus.yml。
在共享服务器先检查端口及管理员允许的 Docker 使用方式；不开放公网端口。
从仓库根目录：

```bash
export MONITOR_UID="$(id -u)" MONITOR_GID="$(id -g)"
read -rsp 'Grafana admin password: ' GRAFANA_ADMIN_PASSWORD; echo
export GRAFANA_ADMIN_PASSWORD
cd deploy/monitoring
docker compose config -q
docker compose run --rm --no-deps --entrypoint /bin/promtool prometheus check config /etc/prometheus/prometheus.yml
docker compose up -d
docker compose ps
```

promtool 检查后，Prometheus Targets 应显示 UP（认证 token 需与 FastAPI 一致）。
Grafana 自动加载数据源与运维面板，管理员默认用户名 admin；
已有 Grafana 数据卷时环境变量不会重置原密码。
如需停止监控，`docker compose down`，不删除数据卷或索引。
没有 Docker 时可先使用 curl 作指标验收，Docker 配置独立于 FastAPI 启动。

在自己电脑开 SSH tunnel（使用现有实验服务器 SSH 别名）：

```bash
ssh -N -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 deepseek-server
```

访问本机 http://127.0.0.1:3000 和 http://127.0.0.1:9090。
Prometheus 自带 Alerts 页面展示本地规则状态；未集成 Alertmanager/邮件/企业微信。
规则初始阈值为工程演示的建议值，后续应依真实流量、SLO 和压测调整：
目标连续 1 分钟抓取失败、5 分钟 HTTP 5xx 比例超过 5% 且样本量 >=20 再持续 2 分钟、
槽位持续 2 分钟满载、后台队列采样失败/过期、排队超过 10 项持续 5 分钟。
Prometheus 保存 7 天且限制目标数据大小 1GB（不是硬磁盘配额）。

## 5. 验证 PromQL

- QPS：`sum(rate(nrr_http_requests_total[5m]))`
- 每路由 P95：`histogram_quantile(0.95, sum by(le,route)(rate(nrr_http_request_duration_seconds_bucket[5m])))`
- Agent 槽位：`nrr_work_active{pool="agent"}`
- 生成耗时：`histogram_quantile(0.95, sum by(le)(rate(nrr_agent_node_duration_seconds_bucket{node="generate"}[5m])))`
- SSE 失败与不完整：`sum by(outcome)(increase(nrr_sse_streams_total[5m]))`
- Token：`sum by(kind)(increase(nrr_llm_tokens_total[5m]))`

真实监控看板、告警触发和实际模型负载需部署验收。没有真实用户流量时不能据此宣称生产 SLO。

# M7 — Agent 效果、混合检索、可靠性验收

本分支默认保持旧接口、模型、索引和 C0/C1 策略。仅 `RAG_CONTEXT_STRATEGY=query_window` 启用新截断策略；
混合检索先在独立离线评估器验证，不改变线上 Agent 检索工具。不要覆盖既有实验目录。
固定 LLM、生成参数、索引、top-k、硬件和数据集；Qwen 与 DeepSeek 分开统计。
所有真实请求都需要在拥有模型、语料和索引的服务器执行。

## 1. Agent 端到端评估

优先复用已经冻结的 80 条 JSONL 数据和完整 `rows.jsonl`，先做独立盲评，节省 API 费用。
如果没有可复用的完整数据，以下指令生成新的 80 条数据（70 qrels 正例 + 10 合成负例；
原有多子问题样本需继续使用原冻结集才能评价复杂任务）。固定样本，禁止根据结果挑题。
先运行 5+2 条 pilot 检查服务，正式实验使用不同目录。

```bash
cd ~/workspace/neural-retrieval-reranking
source .venv/bin/activate
python -m compileall -q app scripts tests
python scripts/evaluation/prepare_rag_eval.py --count 70 --synthetic-count 10 --seed 20261227 --output data/processed/msmarco/agent_eval_m7_80.jsonl
DATA=data/processed/msmarco/agent_eval_m7_80.jsonl
# 原80条数据存在时可直接替换 DATA，不要重新抽样。
RUN=results/m7/agent_prefix
python scripts/evaluation/evaluate_agent.py --dataset "$DATA" --output "$RUN" --groups B1 C0 C1 --judge on --experiment-label m7-fixed-model-prefix --dry-run
```

在启动 FastAPI 的终端中配置 `AGENT_ENABLED=true`、`AGENT_EVALUATION_TRACE=true`、
`RAG_SEMANTIC_VALIDATION=true`、`RAG_CONTEXT_STRATEGY=prefix`；
保持原模型、内存后端及索引参数。若当前 DeepSeek 不可用，使用已连通并验证结构化输出的
Qwen，所有组采用同一模型。重启 FastAPI（不需要重启 PostgreSQL）。
在评估终端安全导出现有密钥（不显示密钥）：

```bash
export AGENT_API_KEY="$(python -c 'from app.config import load_settings; print(load_settings().agent_api_key.get_secret_value())')"
python scripts/evaluation/evaluate_agent.py --dataset "$DATA" --output "$RUN" --groups B1 C0 C1 --judge on --experiment-label m7-fixed-model-prefix
python scripts/evaluation/summarize_agent.py --run "$RUN" --output "${RUN}_summary"
```

B1：单轮检索生成的固定 Agent baseline；C0：多查询、证据评估与迭代；C1：C0 + 历史证据保护。
每个样本三组配对随机执行，各自独立线程；80 条合计 240 次 HTTP 请求，实际 LLM 调用次数更高。
若原先 prefix/C0/C1 正式实验完整且配置相同，可直接使用原始 run 目录做下一步，
不需要重新调用。原始 summary 不是人工答案正确率。

独立评审员在 `review.jsonl` 填值（保留 review_id；不知道则 null）：
- answer_correct: true/false；问题得到事实正确、完整回答，不能仅判断是否命中 qrels。
- faithful: true/false；所有实质声明可由提供的证据支持。
- citation_precision: 语义上正确的引用数/实际引用数。
- citation_recall: 有引用支持的需证实声明数/所有需证实声明数。
- abstention_correct: true/false；是否正确选择回答或拒答，依据问题及可用证据和独立答案依据。
- qrels 只标注部分相关段落，不能充当标准答案。需要独立核对事实；负例仅代表人工构造问题；
  无法判断的样本保持 null 并披露评审覆盖率。拒答的答案准确率和引用指标不计入有答案样本。
- 工作流 HTTP success 与人工任务成功分开；任务成功率只有全部请求结果可判断时才输出。
- 如无独立评审员，可先自行盲审并标明单评审员局限。不能把生成模型的自评作为准确率真值。

```bash
# 填写 review.jsonl 后：
python scripts/evaluation/score_agent_review.py --run "$RUN" --review "${RUN}_summary/review.jsonl" --output "${RUN}_summary/review_scores.json"
```

## 2. 混合检索与上下文优化

复用已有 BM25 FTS5 索引；只有不存在时才构建，不使用 --rebuild-index。
注意全量构建磁盘与 CPU 开销。已有索引元数据须与 collection 路径、文档数、tokenizer 一致。

```bash
BM25=data/indexes/bm25/msmarco_fts5.db
ls -lh "$BM25"
# 确认索引不存在时，才执行下面这条：
# python scripts/evaluation/evaluate_bm25.py --build-index --index-path "$BM25" --max-queries 1 --output results/m7_bm25_build_probe.json
python scripts/evaluation/evaluate_hybrid.py --dataset "$DATA" --bm25-index "$BM25" --k 100 --output results/m7/hybrid_paired
```

五组同一候选预算：BM25@100、Dense@100、Dense+BM25 RRF@100、Dense+CE@10、RRF+CE@10。
每条 query 分别召回 100，RRF 取前100后精排，避免额外 Cross-Encoder 候选预算。
分别记录候选 Recall、前10 NDCG/MRR/Recall、阶段顺序累加延迟，非线上并行吞吐。
对两种精排结果分别执行 prefix / query_window，使用相同证据数量、单条及总字节预算，
比较 gold PID recall、查询词覆盖率、上下文大小、截断数量和构建耗时。
查询词覆盖率只是启发式指标，PID 保留不证明答案所在句子保留。实际 Token 需要 LLM usage。
历史 BM25 元数据无法证明索引内容哈希一致；若来源不确定，请另建索引。
如混合检索在独立样本上有明确收益，再集成至在线 Agent；当前脚本不改变线上召回逻辑。

查询相关窗口是原文连续摘录，有边界约束，不生成摘要；无明显相关词时留原前缀。
如需观察真实 LLM 效果，在**相同模型**下把服务环境变量改为 `RAG_CONTEXT_STRATEGY=query_window`，
重启 FastAPI。用同一冻结数据、同一组 B1 或 C1 与 prefix 对照，例如：

```bash
python scripts/evaluation/evaluate_agent.py --dataset "$DATA" --output results/m7/agent_window --groups B1 --judge on --experiment-label m7-fixed-model-query-window
python scripts/evaluation/summarize_agent.py --run results/m7/agent_window --output results/m7/agent_window_summary
```

B1 固定查询可减少 LLM 检索策略随机性，更适合隔离截断策略；进一步 C1 仍有模型规划随机性。
两个 run 的 manifest.agent_health 可核对模型、配置与预算；同名模型不代表提供商版本永远固定。
不要从窗口词覆盖率直接声称答案准确率或 Token 节省。

## 3. 并发可靠性与异常恢复

以下不需要真实 LLM/FAISS；回归测试使用真实 API + 受控模拟模型、SQLite；
PostgreSQL 测试需要独立可丢弃的数据库：

```bash
python -m pytest -q tests/test_evaluation_hardening.py tests/test_rag_context.py tests/test_agent_eval.py tests/test_agent_api.py tests/test_conversation_api.py tests/test_llm_client.py tests/test_agent_graph.py tests/test_agent_iterative.py tests/test_rag_chain.py tests/test_rag_api.py tests/test_config.py
# 仅当 TEST_BUSINESS_DATABASE_URL 已指向专门测试库（不可使用业务数据库）：
python -m pytest -q tests/test_conversation_api.py -k postgres -rs
```

受控8请求/4槽位测试：4个请求进入模型，剩余4个立即429；释放模拟模型后4个成功，
后续新请求成功。另验证上游500之后槽位释放、504后台继续运行、幂等回放、跨用户隔离。
真实 PostgreSQL 测试验证并发幂等与服务重启后历史恢复。
当前异常中断遗留 pending 仍需人工对账，不能声称已实现自动崩溃恢复。

真实在线负载（付费），先 dry plan，再执行，使用新的测试线程且不自动重发失败请求：

```bash
python scripts/serving/benchmark_agent.py --dataset "$DATA" --output results/m7/agent_load --group B1 --concurrency 1 4 8 --count 8 --judge on
python scripts/serving/benchmark_agent.py --dataset "$DATA" --output results/m7/agent_load --group B1 --concurrency 1 4 8 --count 8 --judge on --execute
```

24 个 HTTP 请求用于连通性 / 过载 pilot，不用于稳定 P95 结论。服务端槽位须记录；
正式压测可提高 count（例如 80），负载期间避免其他请求。返回 429 是受控拒绝，
区别于意外 5xx；504/传输超时后停止后续组，先排查并等待后台任务完成。
可使用现有 benchmark_http.py 做不消耗 LLM 的检索压测。
所有运行输出含查询与证据，保存在本地，不提交 Git。

## 4. 加权 RRF 回放（探索性调参）

复用完整的 `hybrid_paired` 排名缓存，核对原数据 SHA256、case IDs、完成标记、
候选数量与原等权融合结果。不会再次执行 BM25 或 Dense 检索，不调用 LLM。
公式：Dense 权重 alpha，BM25 权重 1-alpha；固定 RRF 常数60、候选100。
alpha=1 为 Dense 基线，alpha=0 为 BM25 基线，alpha=0.5 与原等权融合排名一致。
每组统计 Recall、MRR、NDCG、相对于 Dense 的新增与丢失标注证据数量。

```bash
DATA=data/processed/msmarco/agent_eval_m7_80.jsonl
python scripts/evaluation/replay_weighted_rrf.py --run results/m7/hybrid_paired --dataset "$DATA" --output results/m7/weighted_rrf
# 根据第一轮结果选择少量权重（下面0.85、0.95仅为示例），保留两组基线，
# 用同一线上 Cross-Encoder 重排每组不超过100个候选：
python scripts/evaluation/replay_weighted_rrf.py --run results/m7/hybrid_paired --dataset "$DATA" --output results/m7/weighted_rrf_ce --weights 0.5 0.85 0.95 1 --rerank
```

加权回放只评价候选固定时的排序效果；降低 BM25 权重不会减少原 BM25 查询耗时。
精排模式不调用 LLM，核对服务模型/文档库元数据与原缓存的一致性。
精排耗时仅包含文档读取和精排 HTTP 阶段。70条原数据用于探索参数，
正式结论需要固定权重、在未参与选择的独立查询上复验。

### 4.1 理论临界点与候选配额

在双路各召回100、融合保留100、RRF常数60时，alpha > 160/221
意味着任何 BM25 独有候选分数都低于每个 Dense 候选，候选集合不变。
交集文档仍可能改变排序。alpha 在 0.65–0.70 附近适合进一步探索。
新统计 `bm25_only_count` 与 `dense_removed_count` 是每条查询的平均数量，
区别于 qrels 新增、丢失数；可用于直接验证临界点。

候选配额从 BM25 排名中选择不在完整 Dense 候选列表的文档，预留 Q 个槽位，
不足时由剩余 Dense 候选补足。固定候选预算，不追加额外精排计算。
配额候选池内部的顺序不代表相关性排名，因此不报告配额的精排前 Top10 指标。

```bash
python scripts/evaluation/replay_weighted_rrf.py --run results/m7/hybrid_paired --dataset "$DATA" --output results/m7/quota_probe --weights 0.65 0.68 0.7 0.725 1 --quotas 0 5 10 15 20 30 50
# 先看配额 recall 和 rescued/lost，以下 5、10 仅为示例：
python scripts/evaluation/replay_weighted_rrf.py --run results/m7/hybrid_paired --dataset "$DATA" --output results/m7/quota_and_rrf_ce --weights 0.5 0.65 0.68 0.7 1 --quotas 5 10 --rerank
```

先在70条探索数据上选方案；确认收益后才在未参与权重/配额选择的独立查询上验证。
加权和配额都不改变原 BM25 召回的时间开销。

"""Opt-in, process-local Prometheus registry. No user content or identifiers in labels."""
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

current = ContextVar("service_metrics", default=None)
BUCKETS = (.005, .01, .025, .05, .1, .25, .5, 1, 2, 5, 10, 20, 30, 60, 120, 180, 300, 600, 900)
METHODS = {"GET", "POST", "PATCH", "PUT", "DELETE", "HEAD", "OPTIONS"}
NODES = {"route", "direct", "unsupported", "rewrite", "retrieve", "context",
         "grade", "retry", "generate", "validate", "refuse", "resolve", "persist"}
JOB_STATES = ("queued", "running", "succeeded", "failed")
ERROR_CODES = frozenset("""BAD_REQUEST UNAUTHORIZED FORBIDDEN NOT_FOUND METHOD_NOT_ALLOWED
VALIDATION_ERROR TOO_MANY_REQUESTS SERVICE_UNAVAILABLE HTTP_ERROR INTERNAL_ERROR
AGENT_BUSY AGENT_TIMEOUT AGENT_PROMPT_BUDGET AGENT_CITATION_INVALID AGENT_UNAVAILABLE
LLM_UNAVAILABLE LLM_REQUEST_FAILED LLM_RESPONSE_INVALID LLM_CIRCUIT_OPEN
RAG_BUSY RAG_TIMEOUT RAG_PROMPT_BUDGET RAG_CITATION_INVALID RAG_UNAVAILABLE
BUSINESS_RATE_LIMITED BUSINESS_RATE_BACKEND_UNAVAILABLE BUSINESS_BODY_BUSY BODY_TOO_LARGE BODY_TIMEOUT UNSUPPORTED_ENCODING""".split())


class Metrics:
    def __init__(self, settings):
        # Import only when enabled; existing retrieval installations remain usable.
        from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
        self.registry = registry = CollectorRegistry()
        def counter(name, help, labels=()):
            return Counter("nrr_" + name, help, labels, registry=registry)
        def gauge(name, help, labels=()):
            return Gauge("nrr_" + name, help, labels, registry=registry)
        def histogram(name, help, labels=()):
            return Histogram("nrr_" + name, help, labels, buckets=BUCKETS, registry=registry)

        self.ready = gauge("ready", "Application readiness (local only)")
        self.http = counter("http_requests_total", "HTTP requests by route template and status", ("method","route","status"))
        self.errors = counter("api_errors_total", "Application error envelopes including SSE errors", ("code", "status"))
        self.http_seconds = histogram("http_request_duration_seconds", "HTTP lifetime including streaming", ("method","route"))
        self.http_inflight = gauge("http_inflight", "HTTP requests currently in progress")
        self.sse = counter("sse_streams_total", "SSE terminal delivery or incomplete stream", ("outcome",))
        self.sse_seconds = histogram("sse_duration_seconds", "SSE stream lifetime", ("outcome",))
        self.nodes = histogram("agent_node_duration_seconds", "Agent node execution duration", ("node","outcome"))
        self.active = gauge("work_active", "Occupied execution slots until actual task finishes", ("pool",))
        self.capacity = gauge("work_capacity", "Configured execution slots", ("pool",))
        self.work = histogram("work_duration_seconds", "Actual work lifetime (not HTTP wait)", ("pool","outcome"))
        self.rejected = counter("work_rejected_total", "Work refused before acquiring slot", ("pool",))
        self.queue = histogram("retrieval_queue_seconds", "Wait for native retrieval slot")
        self.retrieval_cache = counter("retrieval_cache_operations_total",
            "Public retrieval cache operations by outcome", ("outcome",))
        self.retrieval_cache_enabled = gauge("retrieval_cache_enabled", "Public Redis search cache configured")
        self.retrieval_cache_enabled.set(int(settings.retrieval_cache_enabled))
        self.business_rate_rejected = counter("business_rate_limited_total",
            "Business requests denied by admission policy", ("policy",))
        self.business_rate_backend_errors = counter("business_rate_backend_errors_total",
            "Business admission failures in the Redis backend")
        self.business_rate_redis_enabled = gauge("business_rate_redis_enabled", "Distributed Redis rate limiting selected")
        self.business_rate_redis_enabled.set(int(settings.business_security_enabled and
                                                settings.business_rate_backend == "redis"))
        self.business_security_enabled = gauge("business_security_enabled", "Business admission enabled")
        self.business_security_enabled.set(int(settings.business_security_enabled))
        self.llm = histogram("llm_attempt_duration_seconds", "One provider HTTP attempt, including response parsing", ("outcome",))
        self.llm_retries = counter("llm_retries_total", "Additional provider HTTP attempts actually started")
        self.llm_circuit_rejected = counter("llm_circuit_rejected_total", "Provider attempts blocked by circuit breaker")
        self.llm_circuit_state = gauge("llm_circuit_state", "0=closed, 1=open, 2=half-open")
        self.llm_circuit_enabled = gauge("llm_circuit_enabled", "Optional upstream circuit breaker enabled")
        self.llm_circuit_enabled.set(int(settings.llm_resilience_enabled))
        self.llm_circuit_state.set(0)
        self.llm_json_repairs = counter("llm_json_repairs_total", "Additional schema repair generations started")
        self.llm_tokens = counter("llm_tokens_total", "Provider-reported tokens on valid parsed responses", ("kind",))
        self.llm_usage_missing = counter("llm_usage_missing_total", "Valid parsed responses without usage")
        self.jobs = gauge("index_jobs", "Last sampled durable queue counts (all knowledge bases)", ("status",))
        self.job_queue_enabled = gauge("index_queue_enabled", "Durable indexing queue monitoring enabled")
        self.job_queue_enabled.set(int(settings.knowledge_async_indexing_enabled))
        self.job_snapshot_ok = gauge("index_job_snapshot_ok", "Last durable queue sample succeeded")
        self.job_sample_timestamp = gauge("index_job_snapshot_timestamp_seconds", "Unix time of last successful queue sample")
        self.job_transitions = counter("index_job_transitions_total", "Observed committed worker transitions", ("outcome",))
        self.job_failures = counter("index_worker_errors_total", "Worker loop or heartbeat errors", ("stage",))
        for pool, capacity in (("agent", settings.agent_max_concurrent_requests if settings.agent_enabled else 0),
                               ("rag", settings.rag_max_concurrent_requests if settings.rag_enabled else 0),
                               ("retrieval", settings.max_concurrent_searches),
                               ("knowledge_compute", 2 if settings.knowledge_enabled else 0)):
            self.active.labels(pool).set(0)
            self.capacity.labels(pool).set(capacity)
        for status in JOB_STATES:
            self.jobs.labels(status).set(0)
        self.ready.set(0)
        self.job_snapshot_ok.set(0)
        self.job_sample_timestamp.set(0)

    def begin(self, pool):
        self.active.labels(pool).inc()
        return perf_counter()

    def end(self, pool, started, outcome, *, observe=True):
        self.active.labels(pool).dec()
        if observe:
            self.work.labels(pool, outcome).observe(perf_counter()-started)

    def task_done(self, pool, started, task):
        outcome = "cancelled" if task.cancelled() else "error" if task.exception() is not None else "success"
        self.end(pool, started, outcome)

    def observe_node(self, node, state, elapsed_ms):
        if node in NODES and state in ("completed", "failed") and elapsed_ms is not None:
            self.nodes.labels(node, "success" if state == "completed" else "error").observe(elapsed_ms/1000)

    def observe_circuit(self, state):
        self.llm_circuit_state.set({"closed": 0, "open": 1, "half_open": 2}[state])

    def observe_usage(self, usage):
        if usage is None:
            self.llm_usage_missing.inc()
        else:
            for kind in ("prompt", "completion", "total"):
                self.llm_tokens.labels(kind).inc(getattr(usage, kind+"_tokens"))


@contextmanager
def retrieval_slot(slot):
    metrics = current.get()
    if metrics is None:
        with slot:
            yield
        return
    queued = perf_counter()
    with slot:
        metrics.queue.observe(perf_counter()-queued)
        started = metrics.begin("retrieval")
        outcome = "error"
        try:
            yield
            outcome = "success"
        finally:
            metrics.end("retrieval", started, outcome)


def job_transition(outcome):
    metrics = current.get()
    if metrics is not None:
        metrics.job_transitions.labels(outcome).inc()


def job_error(stage):
    metrics = current.get()
    if metrics is not None:
        metrics.job_failures.labels(stage).inc()

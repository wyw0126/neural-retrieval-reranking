"""Runtime configuration for the online retrieval service."""
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_biencoder: Path = Path("models/minilm-msmarco-e2-hn")
    model_reranker: Path = Path("checkpoints/e6_a_listwise/checkpoint-300")
    faiss_index: Path = Path("data/indexes/faiss/minilm_e2_flatip.faiss")
    collection_path: Path = Path("data/raw/msmarco/collection.tsv")
    document_store: Path = Path("data/processed/msmarco/documents.sqlite3")

    collection_sha256: str = Field(default="86e0c5820be6b22280337a67e54cbb626645453d9ac3c377bac45abb81c5653d", pattern=r"^[0-9a-fA-F]{64}$")

    model_device: Literal["cpu", "cuda"] = "cuda"
    faiss_device: Literal["cpu", "gpu"] = "cpu"
    faiss_index_type: Literal["flat", "ivf_flat"] = "flat"
    faiss_nprobe: int = Field(default=32, ge=1)
    faiss_parallel_mode: Literal[0, 1, 2, 3] = 0
    faiss_num_threads: int | None = Field(default=None, ge=1)
    faiss_gpu_id: int = Field(default=0, ge=0)
    embedding_dim: int = Field(default=384, gt=0)
    max_length: int = Field(default=256, gt=0)
    rerank_batch_size: int = Field(default=64, gt=0)
    retrieve_top_k: int = Field(default=100, ge=1, le=200)
    rerank_top_k: int = Field(default=10, ge=1, le=200)
    max_concurrent_searches: int = Field(default=1, ge=1)
    retrieval_cache_enabled: bool = False
    retrieval_cache_redis_url: SecretStr = SecretStr("")
    # Explicit deployment revision: change when any model/index/corpus changes.
    retrieval_cache_revision: str = Field(default="", max_length=128, pattern=r"^[a-zA-Z0-9_.:-]*$")
    retrieval_cache_ttl_seconds: int = Field(default=300, ge=1, le=86400)
    retrieval_cache_timeout_seconds: float = Field(default=0.1, gt=0, le=2)
    retrieval_cache_pool_size: int = Field(default=16, ge=1, le=128)
    retrieval_cache_max_bytes: int = Field(default=262144, ge=1024, le=1048576)
    metrics_enabled: bool = False
    metrics_token: SecretStr = SecretStr("")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    llm_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = ""
    llm_timeout: float = Field(default=60.0, gt=0, le=300)
    llm_temperature: float = Field(default=0.1, ge=0, le=2)
    llm_max_tokens: int = Field(default=2048, ge=1, le=32768)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    # Opt-in to preserve fixed-model evaluation behavior by default.
    llm_resilience_enabled: bool = False
    llm_circuit_failure_threshold: int = Field(default=3, ge=1, le=100)
    llm_circuit_cooldown_seconds: float = Field(default=30, ge=0.1, le=600)
    llm_retry_backoff_cap_seconds: float = Field(default=8, ge=0.1, le=60)
    llm_json_retries: int = Field(default=1, ge=0, le=3)

    agent_enabled: bool = False
    agent_evaluation_trace: bool = False
    agent_api_key: SecretStr = SecretStr("")
    agent_max_concurrent_requests: int = Field(default=4, ge=1, le=100)
    agent_request_timeout: float = Field(default=180.0, gt=0, le=900)
    agent_router_enabled: bool = False
    agent_rewrite_enabled: bool = False
    agent_grader_enabled: bool = False
    agent_iterative_enabled: bool = False
    agent_max_retries: int = Field(default=2, ge=0, le=2)
    agent_memory_backend: Literal["memory", "postgres"] = "memory"
    agent_postgres_dsn: SecretStr = SecretStr("")
    agent_memory_turns: int = Field(default=4, ge=1, le=20)
    agent_memory_budget_bytes: int = Field(default=6000, ge=256, le=100000)

    # Optional multi-user business API; independent from the old Agent API key.
    business_enabled: bool = False
    business_stream_enabled: bool = False
    business_security_enabled: bool = False
    business_rate_backend: Literal["memory", "redis"] = "memory"
    business_rate_redis_url: SecretStr = SecretStr("")
    business_rate_redis_prefix: str = Field(default="nrr:business:rate:v1", pattern=r"^[a-zA-Z0-9:_-]{1,100}$")
    business_rate_redis_timeout_seconds: float = Field(default=1.0, gt=0, le=10)
    business_rate_redis_pool_size: int = Field(default=16, ge=1, le=128)
    business_auth_rate_per_minute: int = Field(default=10, ge=1, le=10000)
    business_auth_burst: int = Field(default=5, ge=1, le=1000)
    business_auth_global_rate_per_minute: int = Field(default=120, ge=1, le=100000)
    business_auth_global_burst: int = Field(default=30, ge=1, le=10000)
    business_user_rate_per_minute: int = Field(default=120, ge=1, le=100000)
    business_user_burst: int = Field(default=30, ge=1, le=10000)
    business_compute_rate_per_minute: int = Field(default=12, ge=1, le=10000)
    business_compute_burst: int = Field(default=4, ge=1, le=1000)
    business_rate_max_identities: int = Field(default=10000, ge=1, le=100000)
    business_json_max_bytes: int = Field(default=65536, ge=1024, le=1048576)
    business_json_timeout_seconds: float = Field(default=10, gt=0, le=60)
    business_database_url: SecretStr = SecretStr("")
    business_jwt_secret: SecretStr = SecretStr("")
    business_token_minutes: int = Field(default=30, ge=1, le=1440)
    business_pool_size: int = Field(default=5, ge=1, le=50)
    knowledge_enabled: bool = False
    knowledge_async_indexing_enabled: bool = False
    knowledge_index_poll_seconds: float = Field(default=1.0, ge=0.05, le=60)
    knowledge_index_lease_seconds: float = Field(default=120.0, ge=3, le=3600)
    knowledge_index_max_attempts: int = Field(default=3, ge=1, le=5)
    knowledge_index_retry_base_seconds: float = Field(default=1.0, ge=0.05, le=30)
    knowledge_search_backend: Literal["exact", "faiss"] = "exact"
    knowledge_cache_max_entries: int = Field(default=8, ge=1, le=128)
    knowledge_cache_max_bytes: int = Field(default=64 * 1024 * 1024, ge=1024, le=1024 * 1024 * 1024)

    rag_enabled: bool = False
    rag_max_concurrent_requests: int = Field(default=4, ge=1, le=100)
    rag_request_timeout: float = Field(default=120.0, gt=0, le=900)
    rag_semantic_validation: bool = False
    rag_prompt_budget_bytes: int = Field(default=16000, ge=1024, le=1000000)
    rag_prompt_retry_reserve_bytes: int = Field(default=2048, ge=0, le=100000)
    rag_context_strategy: Literal["prefix", "query_window"] = "prefix"
    rag_context_budget: int = Field(default=6000, ge=64, le=100000)
    rag_document_budget: int = Field(default=1200, ge=16, le=100000)
    rag_min_document_budget: int = Field(default=64, ge=1)
    rag_max_evidence: int = Field(default=10, ge=1, le=200)
    rag_dedup_threshold: float = Field(default=0.90, gt=0, le=1)

    @field_validator(
        "model_biencoder", "model_reranker", "faiss_index",
        "collection_path", "document_store",
    )
    @classmethod
    def resolve_path(cls, value: Path) -> Path:
        value = value.expanduser()
        return (ROOT / value).resolve()

    @field_validator("faiss_parallel_mode", mode="before")
    @classmethod
    def parse_parallel_mode(cls, value):
        if isinstance(value, str) and value in ("0", "1", "2", "3"):
            return int(value)
        return value

    @model_validator(mode="after")
    def validate_top_k(self):
        if self.metrics_enabled:
            token = self.metrics_token.get_secret_value()
            if len(token.encode("utf-8")) < 32 or token in (self.agent_api_key.get_secret_value(),
                    self.business_jwt_secret.get_secret_value(), self.llm_api_key.get_secret_value()):
                raise ValueError("METRICS_TOKEN must be separate and at least 32 bytes")
        if self.faiss_index_type == "ivf_flat" and self.faiss_device != "cpu":
            raise ValueError("IVF-Flat serving currently requires CPU FAISS")
        if self.faiss_index_type == "flat" and self.faiss_parallel_mode != 0:
            raise ValueError("Nonzero FAISS parallel mode requires IVF-Flat")
        if self.faiss_device == "gpu" and self.faiss_num_threads is not None:
            raise ValueError("FAISS_NUM_THREADS requires CPU FAISS")
        if self.rerank_top_k > self.retrieve_top_k:
            raise ValueError("rerank_top_k must not exceed retrieve_top_k")
        if self.rag_min_document_budget > self.rag_document_budget:
            raise ValueError("rag_min_document_budget must not exceed rag_document_budget")
        if self.knowledge_async_indexing_enabled and not self.knowledge_enabled:
            raise ValueError("Async indexing requires Knowledge API")
        if self.business_security_enabled and not self.business_enabled:
            raise ValueError("Business security requires the business API")
        if self.business_rate_backend == "redis":
            if not self.business_security_enabled:
                raise ValueError("Redis rate limiting requires business security")
            try:
                parsed = urlsplit(self.business_rate_redis_url.get_secret_value())
                valid = (parsed.scheme in ("redis", "rediss") and parsed.hostname
                         and not parsed.query and not parsed.fragment
                         and (parsed.port is None or 0 < parsed.port <= 65535)
                         and (not parsed.path or parsed.path == "/" or
                              (parsed.path.startswith("/") and parsed.path[1:].isascii()
                               and parsed.path[1:].isdigit())))
            except ValueError:
                valid = False
            if not valid:
                raise ValueError("BUSINESS_RATE_REDIS_URL must be a Redis URL without query or fragment")
        if self.retrieval_cache_enabled:
            if not self.retrieval_cache_revision:
                raise ValueError("RETRIEVAL_CACHE_REVISION is required for immutable artifact versioning")
            try:
                cache_url = urlsplit(self.retrieval_cache_redis_url.get_secret_value())
                valid = (cache_url.scheme in ("redis", "rediss") and cache_url.hostname
                         and not cache_url.query and not cache_url.fragment
                         and (cache_url.port is None or 0 < cache_url.port <= 65535)
                         and (not cache_url.path or cache_url.path == "/" or
                              (cache_url.path.startswith("/") and cache_url.path[1:].isascii()
                               and cache_url.path[1:].isdigit())))
                if self.business_rate_backend == "redis":
                    rate_url = urlsplit(self.business_rate_redis_url.get_secret_value())
                    if (cache_url.hostname, cache_url.port or 6379) == (rate_url.hostname, rate_url.port or 6379):
                        raise ValueError("separate Redis instances required")
            except ValueError:
                valid = False
            if not valid:
                raise ValueError("RETRIEVAL_CACHE_REDIS_URL must be valid and use a separate Redis instance from rate limiting")
        if self.knowledge_enabled and not self.business_enabled:
            raise ValueError("Knowledge API requires the business API")
        if self.business_enabled:
            if not self.agent_enabled or self.agent_memory_backend != "postgres":
                raise ValueError("Business API requires Agent with PostgreSQL checkpoints")
            if not self.business_database_url.get_secret_value():
                raise ValueError("BUSINESS_DATABASE_URL is required")
            secret = self.business_jwt_secret.get_secret_value()
            if len(secret.encode("utf-8")) < 32 or secret == self.agent_api_key.get_secret_value():
                raise ValueError("BUSINESS_JWT_SECRET must be separate and at least 32 bytes")
            if self.business_security_enabled and secret == self.llm_api_key.get_secret_value():
                raise ValueError("Business JWT and LLM credentials must be separate")
            if self.agent_iterative_enabled and not self.agent_grader_enabled:
                raise ValueError("Business iterative retrieval requires grading")
        return self

    def validate_resources(self, *, require_document_store: bool = True) -> None:
        """Explicit startup check; importing this module never loads models."""
        directories = [self.model_biencoder, self.model_reranker]
        files = [self.faiss_index]
        if require_document_store:
            files.append(self.document_store)
        missing = [str(p) for p in directories if not p.is_dir()]
        missing += [str(p) for p in files if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing resources: " + ", ".join(missing))


def load_settings() -> Settings:
    return Settings()


if __name__ == "__main__":
    print(load_settings().model_dump_json(indent=2))

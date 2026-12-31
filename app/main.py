"""FastAPI application factory and retrieval engine lifecycle."""
import asyncio
import logging
from collections.abc import Callable
from contextlib import AsyncExitStack, asynccontextmanager
from time import perf_counter
from importlib.util import find_spec

from fastapi import FastAPI
from app.api.dependencies import EngineDep

from app.config import Settings, load_settings
from app.schemas import HealthResponse, ModelInfoResponse, ErrorResponse
from app.api.routes import router
from app.api.errors import install_error_handling
from app.api.rag import router as rag_router
from app.api.agent import router as agent_router
from app.llm.client import LLMClient
from app.rag.chain import RAGEngine
from app.observability.metrics import Metrics, current

logger = logging.getLogger(__name__)


def build_engine(settings: Settings):
    # Lazy import: importing the ASGI app does not load model dependencies.
    from app.retrieval.engine import RetrievalEngine
    return RetrievalEngine(settings)


def create_app(
    settings: Settings | None = None,
    *,
    engine_factory: Callable | None = None,
    llm_factory: Callable | None = None,
) -> FastAPI:
    """Create an independent ASGI application; initialize on lifespan startup."""
    factory = engine_factory if engine_factory is not None else build_engine
    make_llm = llm_factory if llm_factory is not None else LLMClient
    business_available = all(find_spec(name) is not None for name in ("sqlalchemy", "argon2", "jwt", "psycopg"))

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.ready = False
        application.state.business_db = None
        application.state.business_guard = None
        application.state.engine = None
        application.state.rag_engine = None
        application.state.rag_slots = None
        application.state.rag_tasks = set()
        application.state.conversation = None
        application.state.agent_slots = None
        application.state.agent_tasks = set()
        application.state.knowledge_tasks = set()
        application.state.knowledge_cache = None
        worker = worker_task = None
        queue_stop = queue_task = None
        application.state.metrics = None
        config = settings if settings is not None else load_settings()
        application.state.settings = config
        if config.metrics_enabled:
            if find_spec("prometheus_client") is None:
                raise RuntimeError("Install requirements-monitoring.txt to enable metrics")
            application.state.metrics = Metrics(config)
        metrics = application.state.metrics
        if config.business_enabled and not business_available:
            raise RuntimeError("Install requirements-conversation.txt to enable the business API")
        logger.setLevel(config.log_level)
        logging.getLogger("app.api").setLevel(config.log_level)
        started = perf_counter()
        logger.info("Initializing retrieval engine")
        engine = factory(config)
        async with AsyncExitStack() as resources:
            try:
                if config.retrieval_cache_enabled:
                    from app.retrieval.search_cache import open_search_cache
                    engine.search_cache = resources.enter_context(open_search_cache(config, engine.model_info()))
                if config.rag_enabled or config.agent_enabled:
                    llm = await resources.enter_async_context(make_llm(config))
                if config.rag_enabled:
                    application.state.rag_engine = RAGEngine(config, engine, llm)
                    application.state.rag_slots = asyncio.Semaphore(config.rag_max_concurrent_requests)
                if config.agent_enabled:
                    if len(config.agent_api_key.get_secret_value())<32:
                        raise ValueError("AGENT_API_KEY must be at least 32 characters")
                    from app.agent.graph import AgentEngine
                    from app.agent.memory import ConversationEngine, open_checkpointer
                    saver = await resources.enter_async_context(open_checkpointer(config))
                    application.state.conversation = ConversationEngine(config, AgentEngine(config, engine, llm), llm, saver)
                    application.state.agent_slots = asyncio.Semaphore(config.agent_max_concurrent_requests)
                if config.business_enabled:
                    if config.business_security_enabled:
                        if config.business_rate_backend == "redis":
                            from app.conversation.redis_guard import open_redis_guard
                            application.state.business_guard = await resources.enter_async_context(
                                open_redis_guard(config))
                        else:
                            from app.conversation.guard import BusinessGuard
                            application.state.business_guard = BusinessGuard(config)
                    from app.conversation.database import open_database
                    application.state.business_db = await resources.enter_async_context(open_database(config))
                    application.state.business_auth_slots = asyncio.Semaphore(4)
                    if config.knowledge_enabled:
                        application.state.knowledge_upload_slots = asyncio.Semaphore(4)
                        application.state.knowledge_compute_slots = asyncio.Semaphore(2)
                        if config.knowledge_search_backend == "faiss":
                            if find_spec("faiss") is None:
                                raise RuntimeError("FAISS runtime required for knowledge FAISS backend")
                            from app.knowledge.index_cache import SnapshotCache
                            application.state.knowledge_cache = SnapshotCache(
                                config.knowledge_cache_max_entries, config.knowledge_cache_max_bytes)
                application.state.engine = engine
                application.state.ready = True
                if config.knowledge_async_indexing_enabled:
                    if not all(hasattr(engine, name) for name in ("knowledge_fingerprint", "encode_knowledge_document")):
                        raise RuntimeError("Knowledge encoder unavailable")
                    from app.knowledge.worker import IndexWorker
                    worker = IndexWorker(application.state.business_db, engine, config,
                                         application.state.knowledge_compute_slots,
                                         application.state.knowledge_cache)
                    token = current.set(metrics)
                    try:
                        worker_task = asyncio.create_task(worker.run())
                    finally:
                        current.reset(token)
                    if metrics is not None:
                        from app.observability.queue import sample_loop
                        queue_stop = asyncio.Event()
                        queue_task = asyncio.create_task(sample_loop(application.state.business_db, metrics, queue_stop))
                if metrics is not None:
                    metrics.ready.set(1)
                logger.info("Retrieval engine ready in %.3f seconds", perf_counter() - started)
                yield
            finally:
                application.state.ready = False
                if metrics is not None:
                    metrics.ready.set(0)
                if worker is not None:
                    worker.stop.set()
                if queue_stop is not None:
                    queue_stop.set()
                    await queue_task
                if worker_task is not None:
                    await worker_task
                if application.state.rag_tasks:
                    await asyncio.gather(*tuple(application.state.rag_tasks), return_exceptions=True)
                if application.state.agent_tasks:
                    await asyncio.gather(*tuple(application.state.agent_tasks), return_exceptions=True)
                if application.state.knowledge_tasks:
                    await asyncio.gather(*tuple(application.state.knowledge_tasks), return_exceptions=True)
                application.state.knowledge_cache = None
                application.state.business_db = None
                application.state.business_guard = None
                application.state.conversation = None
                application.state.agent_slots = None
                application.state.rag_engine = None
                application.state.rag_slots = None
                application.state.engine = None
                logger.info("Retrieval service stopped")

    application = FastAPI(
        title="Neural Retrieval Service",
        description="E2 dense retrieval, Cross-Encoder reranking and optional grounded RAG",
        version="0.3.0",
        lifespan=lifespan,
        responses={500: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    )
    application.state.ready = False
    application.state.engine = None
    application.state.rag_engine = None
    application.state.rag_slots = None
    application.state.rag_tasks = set()
    application.state.conversation = None
    application.state.agent_slots = None
    application.state.agent_tasks = set()

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health(engine: EngineDep):
        return HealthResponse(status="ok", ready=True)

    @application.get("/models", response_model=ModelInfoResponse, tags=["system"])
    def models(engine: EngineDep):
        return ModelInfoResponse.model_validate(engine.model_info())

    from app.observability.api import router as metrics_router
    application.include_router(metrics_router)
    install_error_handling(application)
    application.include_router(router, responses={422: {"model": ErrorResponse}})
    application.include_router(rag_router)
    application.include_router(agent_router)
    # Keep the original retrieval-only installation usable without business dependencies.
    if business_available:
        from app.conversation.api import router as conversation_router
        application.include_router(conversation_router)
        from app.knowledge.api import router as knowledge_router
        application.include_router(knowledge_router)
    return application


app = create_app()

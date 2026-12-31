"""Redis admission using limits' async FixedWindowRateLimiter.

No custom Redis scripts. Each quota is atomic independently, not a transaction
across quotas. Fail closed on uncertain decisions, with no retry or local fallback.
"""
import asyncio
from contextlib import asynccontextmanager
from math import ceil
from time import time

from app.conversation.guard import BusinessRateBackendUnavailable
from app.observability.metrics import current


class RedisBusinessGuard:
    def __init__(self, limiter, rules, timeout, backend_errors, *, clock=time):
        self.limiter = limiter
        self.rules = rules
        self.timeout = timeout
        self.backend_errors = (asyncio.TimeoutError,) + backend_errors
        self.clock = clock
        self.body_slots = asyncio.Semaphore(16)

    async def _take(self, policies):
        async def check():
            for policy, identity in policies:
                rule = self.rules[policy]
                # hit() is the atomic decision; test() followed by hit() races.
                if not await self.limiter.hit(rule, policy, str(identity)):
                    stats = await self.limiter.get_window_stats(rule, policy, str(identity))
                    metrics = current.get()
                    if metrics is not None:
                        metrics.business_rate_rejected.labels(policy).inc()
                    return max(1, min(60, ceil(stats.reset_time - self.clock())))
            return 0
        try:
            return await asyncio.wait_for(check(), self.timeout)
        except self.backend_errors:
            metrics = current.get()
            if metrics is not None:
                metrics.business_rate_backend_errors.inc()
            raise BusinessRateBackendUnavailable() from None

    async def check_auth(self, source):
        return await self._take((("auth_source", source), ("auth_global", "global")))

    async def check_user(self, user_id, expensive=False):
        # Specific first: traffic already rejected by the specific policy does
        # not spend the general quota. No rollback if the general policy denies.
        policies = [("compute", user_id)] if expensive else []
        policies.append(("user", user_id))
        return await self._take(policies)


@asynccontextmanager
async def open_redis_guard(settings):
    try:
        from limits import RateLimitItemPerMinute
        from limits.aio.storage import RedisStorage
        from limits.aio.strategies import FixedWindowRateLimiter
        from limits.errors import StorageError
        from redis.asyncio import ConnectionPool
        from redis.asyncio.retry import Retry
        from redis.backoff import NoBackoff
        from redis.exceptions import RedisError
    except ImportError:
        raise RuntimeError("Redis rate limiting requires requirements-rate-limit.txt") from None

    timeout = settings.business_rate_redis_timeout_seconds
    url = settings.business_rate_redis_url.get_secret_value()
    pool = None
    try:
        pool = ConnectionPool.from_url(
            url, socket_connect_timeout=timeout, socket_timeout=timeout,
            max_connections=settings.business_rate_redis_pool_size,
            retry=Retry(NoBackoff(), 0), retry_on_timeout=False,
        )
        storage = RedisStorage("async+" + url, implementation="redispy",
                               connection_pool=pool, wrap_exceptions=True,
                               key_prefix=settings.business_rate_redis_prefix)
        if not await asyncio.wait_for(storage.check(), timeout):
            raise RuntimeError("Redis health check failed")
        rules = {
            "auth_source": RateLimitItemPerMinute(settings.business_auth_rate_per_minute),
            "auth_global": RateLimitItemPerMinute(settings.business_auth_global_rate_per_minute),
            "user": RateLimitItemPerMinute(settings.business_user_rate_per_minute),
            "compute": RateLimitItemPerMinute(settings.business_compute_rate_per_minute),
        }
    except Exception:
        if pool is not None:
            await pool.disconnect()
        raise RuntimeError("Redis rate-limit startup check failed") from None

    try:
        yield RedisBusinessGuard(FixedWindowRateLimiter(storage), rules, timeout,
                                (StorageError, RedisError))
    finally:
        await pool.disconnect()

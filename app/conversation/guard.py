"""Opt-in business admission and bounded request-body handling.

The local token bucket is the default. Legacy research APIs bypass this route.
"""
import asyncio
from collections import OrderedDict
from dataclasses import dataclass
import ipaddress
from math import ceil
from time import monotonic

from fastapi import Request
from fastapi.routing import APIRoute
from starlette.requests import ClientDisconnect

from app.api.errors import error_response
from app.observability.metrics import current


@dataclass
class Bucket:
    tokens: float
    updated: float


class TokenBuckets:
    def __init__(self, per_minute: int, burst: int, max_keys: int):
        self.rate = per_minute / 60
        self.burst = burst
        self.max_keys = max_keys
        self.items = OrderedDict()

    def inspect(self, key, now):
        """Return bucket and retry delay; only forget buckets guaranteed full."""
        if key not in self.items:
            refill_seconds = self.burst / self.rate
            while self.items:
                oldest = next(iter(self.items.values()))
                if now - oldest.updated < refill_seconds:
                    break
                self.items.popitem(last=False)
            if len(self.items) >= self.max_keys:
                # Never evict a partially depleted identity to make room.
                retry = refill_seconds - (now - next(iter(self.items.values())).updated)
                return None, max(1, ceil(retry))
            self.items[key] = Bucket(float(self.burst), now)
        bucket = self.items[key]
        bucket.tokens = min(self.burst, bucket.tokens + max(0, now - bucket.updated) * self.rate)
        bucket.updated = now
        self.items.move_to_end(key)
        wait = 0 if bucket.tokens >= 1 else max(1, ceil((1-bucket.tokens)/self.rate))
        return bucket, wait


class BusinessGuard:
    def __init__(self, settings, *, clock=monotonic):
        self.clock = clock
        n = settings.business_rate_max_identities
        self.auth_source = TokenBuckets(settings.business_auth_rate_per_minute,
                                        settings.business_auth_burst, n)
        self.auth_global = TokenBuckets(settings.business_auth_global_rate_per_minute,
                                        settings.business_auth_global_burst, 1)
        self.user = TokenBuckets(settings.business_user_rate_per_minute,
                                 settings.business_user_burst, n)
        self.expensive = TokenBuckets(settings.business_compute_rate_per_minute,
                                      settings.business_compute_burst, n)
        self.body_slots = asyncio.Semaphore(16)

    def _take(self, policies):
        now = self.clock()
        approved = []
        for name, table, key in policies:
            bucket, wait = table.inspect(key, now)
            if wait:
                metrics = current.get()
                if metrics is not None:
                    metrics.business_rate_rejected.labels(name).inc()
                return wait
            approved.append(bucket)
        # Atomic combined admission: a rejected expensive request does not debit
        # the general budget; rejected source requests do not debit global auth.
        for bucket in approved:
            bucket.tokens -= 1
        return 0

    def admit_auth(self, source):
        return self._take((("auth_global", self.auth_global, "global"),
                           ("auth_source", self.auth_source, source)))

    def admit_user(self, user_id, expensive=False):
        policies = [("user", self.user, user_id)]
        if expensive:
            policies.append(("compute", self.expensive, user_id))
        return self._take(policies)

    async def check_auth(self, source):
        return self.admit_auth(source)

    async def check_user(self, user_id, expensive=False):
        return self.admit_user(user_id, expensive)


def source_identity(request: Request):
    """Use the ASGI server's client address only, not caller-supplied headers."""
    host = request.client.host if request.client else None
    try:
        addr = ipaddress.ip_address(host)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
            return str(addr.ipv4_mapped)
        if isinstance(addr, ipaddress.IPv6Address):
            return str(ipaddress.ip_network((addr, 64), strict=False))
        return str(addr)
    except ValueError:
        # Fail into a shared bucket rather than allow arbitrary identity strings.
        return "unknown"


COMPUTE_ROUTES = frozenset({
    "/sessions/{session_id}/messages",
    "/sessions/{session_id}/messages/stream",
    "/knowledge-bases/{base_id}/documents",
    "/knowledge-bases/{base_id}/documents/{document_id}/index",
    "/knowledge-bases/{base_id}/search",
})


def is_compute(request: Request):
    return (request.method == "POST" and
            getattr(request.scope.get("route"), "path", None) in COMPUTE_ROUTES)


def rate_response(request, wait):
    return error_response(request, 429, "BUSINESS_RATE_LIMITED",
                          "Request rate limit reached", headers={"Retry-After": str(wait),
                                                                 "Cache-Control": "no-store"})


class BusinessRateBackendUnavailable(Exception):
    """Admission failed without a trustworthy decision."""


def backend_unavailable_response(request):
    return error_response(request, 503, "BUSINESS_RATE_BACKEND_UNAVAILABLE",
                          "Request admission unavailable",
                          headers={"Retry-After": "1", "Cache-Control": "no-store"})


async def read_bounded(request, limit):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            return None
        data.extend(chunk)
    return bytes(data)


class BusinessRateLimited(Exception):
    def __init__(self, wait):
        self.wait = wait


class GuardedBusinessRoute(APIRoute):
    """Run auth admission and bounded JSON reading before FastAPI parses input."""
    def get_route_handler(self):
        handler = super().get_route_handler()
        is_auth = self.path in {"/auth/register", "/auth/login"}
        reads_json = self.body_field is not None

        async def guarded(request):
            state = request.app.state
            guard = getattr(state, "business_guard", None)
            if guard is None:
                return await handler(request)
            if is_auth:
                try:
                    wait = await guard.check_auth(source_identity(request))
                except BusinessRateBackendUnavailable:
                    return backend_unavailable_response(request)
                if wait:
                    return rate_response(request, wait)
            if reads_json:
                limit = state.settings.business_json_max_bytes
                declared = request.headers.getlist("content-length")
                if declared and (len(declared) != 1 or not declared[0].isascii()
                                 or not declared[0].isdigit() or len(declared[0]) > 20):
                    return error_response(request, 400, "BAD_REQUEST", "Invalid Content-Length")
                if declared and int(declared[0]) > limit:
                    return error_response(request, 413, "BODY_TOO_LARGE", "JSON body exceeds byte limit")
                encoding = request.headers.get("content-encoding", "identity").strip().lower()
                if encoding != "identity":
                    return error_response(request, 415, "UNSUPPORTED_ENCODING", "Compressed JSON is unsupported")
                if guard.body_slots.locked():
                    return error_response(request, 429, "BUSINESS_BODY_BUSY", "Request body reader busy",
                                          headers={"Retry-After": "1"})
                await guard.body_slots.acquire()
                try:
                    data = await asyncio.wait_for(read_bounded(request, limit),
                                                  timeout=state.settings.business_json_timeout_seconds)
                except asyncio.TimeoutError:
                    return error_response(request, 408, "BODY_TIMEOUT", "Request body deadline exceeded")
                except ClientDisconnect:
                    return error_response(request, 400, "BAD_REQUEST", "Incomplete request body")
                finally:
                    guard.body_slots.release()
                if data is None:
                    return error_response(request, 413, "BODY_TOO_LARGE", "JSON body exceeds byte limit")
                original_receive = request.receive
                sent = False

                async def replay():
                    nonlocal sent
                    if not sent:
                        sent = True
                        return {"type": "http.request", "body": data, "more_body": False}
                    # Preserve client disconnect handling for SSE.
                    return await original_receive()

                request = Request(request.scope, receive=replay)
            try:
                response = await handler(request)
            except BusinessRateLimited as exc:
                return rate_response(request, exc.wait)
            except BusinessRateBackendUnavailable:
                return backend_unavailable_response(request)
            response.headers["Cache-Control"] = "no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
            return response
        return guarded

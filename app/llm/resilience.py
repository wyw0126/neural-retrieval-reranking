"""Process-local circuit breaker for one shared upstream LLM client.

All transitions are synchronous and occur on the client's event loop. Epochs
fence late completions from requests admitted before a state transition.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from math import ceil, isfinite
from random import uniform
from time import monotonic
from typing import Callable

from app.llm.exceptions import LLMCircuitOpen


@dataclass(frozen=True)
class Permit:
    epoch: int
    probe: bool


class CircuitBreaker:
    def __init__(self, threshold: int, cooldown: float, *, clock: Callable[[], float] = monotonic):
        self.threshold = threshold
        self.cooldown = cooldown
        self.clock = clock
        self.state = "closed"
        self.failures = 0
        self.epoch = 0
        self.until = 0.0

    def admit(self) -> Permit:
        if self.state == "open":
            remaining = self.until - self.clock()
            if remaining > 0:
                raise LLMCircuitOpen(max(1, ceil(remaining)))
            self.state = "half_open"
            self.epoch += 1
            return Permit(self.epoch, True)
        if self.state == "half_open":
            raise LLMCircuitOpen(1)
        return Permit(self.epoch, False)

    def finish(self, permit: Permit, outcome: str) -> None:
        if permit.epoch != self.epoch:
            return
        if outcome == "success":
            self.failures = 0
            if permit.probe:
                self.state = "closed"
                self.epoch += 1
        elif outcome == "failure":
            self.failures += 1
            if permit.probe or self.failures >= self.threshold:
                self._open()
        elif permit.probe:
            # A cancelled probe or non-transient error must not strand half-open.
            self._open()

    def _open(self):
        self.state = "open"
        self.until = self.clock() + self.cooldown
        self.epoch += 1


def retry_delay(attempt: int, cap: float, retry_after: str | None = None) -> float | None:
    """Full jitter plus valid provider Retry-After (delta seconds or HTTP date).

    When a provider asks for longer than our budget, decline the retry rather
    than retry too early. Invalid header values fall back to local backoff.
    """
    delay = uniform(0, min(cap, 0.5 * 2 ** (attempt - 1)))
    if retry_after:
        try:
            seconds = float(retry_after)
        except ValueError:
            try:
                target = parsedate_to_datetime(retry_after)
                if target.tzinfo is None:
                    target = target.replace(tzinfo=timezone.utc)
                seconds = (target - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                return delay
        if isfinite(seconds) and seconds >= 0:
            if seconds > cap:
                return None
            return max(delay, seconds)
    return delay

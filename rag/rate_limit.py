"""Small thread-safe sliding-window limiter for interactive query requests."""
from __future__ import annotations

from collections import deque
from threading import Lock
from time import monotonic


class RateLimitExceeded(Exception):
    """Raised when a session exceeds its query budget."""

    def __init__(self, retry_after: float, reason: str):
        self.retry_after = max(0.0, float(retry_after))
        self.reason = reason
        super().__init__(reason)


class SlidingWindowRateLimiter:
    """Limit requests per session without relying on wall-clock time."""

    def __init__(self, max_requests: int = 10, window_seconds: float = 60.0,
                 min_interval_seconds: float = 2.0, clock=monotonic):
        if max_requests < 1 or window_seconds <= 0 or min_interval_seconds < 0:
            raise ValueError("Invalid rate-limit configuration.")
        self.max_requests = max_requests
        self.window_seconds = float(window_seconds)
        self.min_interval_seconds = float(min_interval_seconds)
        self._clock = clock
        self._requests: deque[float] = deque()
        self._last_request: float | None = None
        self._lock = Lock()

    def check(self) -> None:
        """Consume one request slot or raise RateLimitExceeded."""
        now = self._clock()
        with self._lock:
            cutoff = now - self.window_seconds
            while self._requests and self._requests[0] <= cutoff:
                self._requests.popleft()

            if self._last_request is not None:
                elapsed = now - self._last_request
                if elapsed < self.min_interval_seconds:
                    wait = self.min_interval_seconds - elapsed
                    raise RateLimitExceeded(wait, "Please wait before sending another question.")

            if len(self._requests) >= self.max_requests:
                wait = self.window_seconds - (now - self._requests[0])
                raise RateLimitExceeded(wait, "You've reached the question limit for this time window.")

            self._requests.append(now)
            self._last_request = now

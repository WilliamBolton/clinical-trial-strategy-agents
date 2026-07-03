"""Rate limiting utilities."""

import asyncio
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class RateLimit:
    """Rate limit configuration."""

    requests_per_second: float = 1.0
    requests_per_minute: int = 50
    burst_size: int = 5

    @classmethod
    def clinicaltrials(cls) -> "RateLimit":
        """CT.gov: ~50 requests/minute recommended."""
        return cls(requests_per_second=0.8, requests_per_minute=50, burst_size=3)

    @classmethod
    def sec_edgar(cls) -> "RateLimit":
        """SEC: 10 requests/second max, but be conservative."""
        return cls(requests_per_second=2.0, requests_per_minute=100, burst_size=5)

    @classmethod
    def openalex(cls) -> "RateLimit":
        """OpenAlex: 100k/day polite pool, ~70/minute."""
        return cls(requests_per_second=1.0, requests_per_minute=60, burst_size=5)

    @classmethod
    def gdelt(cls) -> "RateLimit":
        """GDELT: Be conservative."""
        return cls(requests_per_second=0.5, requests_per_minute=30, burst_size=2)

    @classmethod
    def openfda(cls) -> "RateLimit":
        """OpenFDA: 240 requests/minute without API key."""
        return cls(requests_per_second=3.0, requests_per_minute=240, burst_size=5)

    @classmethod
    def pubmed(cls) -> "RateLimit":
        """PubMed: 3 req/sec without API key, 10 with key."""
        return cls(requests_per_second=3.0, requests_per_minute=180, burst_size=3)

    @classmethod
    def dailymed(cls) -> "RateLimit":
        """DailyMed: conservative, rate limits not documented."""
        return cls(requests_per_second=1.0, requests_per_minute=30, burst_size=2)

    @classmethod
    def ema(cls) -> "RateLimit":
        """EMA: conservative, rate limits not documented."""
        return cls(requests_per_second=1.0, requests_per_minute=30, burst_size=2)

    @classmethod
    def patentsview(cls) -> "RateLimit":
        """PatentsView v1: no documented rate limit, be polite."""
        return cls(requests_per_second=2.0, requests_per_minute=100, burst_size=5)

    @classmethod
    def pubchem(cls) -> "RateLimit":
        """PubChem: max 5 requests/second."""
        return cls(requests_per_second=5.0, requests_per_minute=200, burst_size=5)

    @classmethod
    def fda_pdf(cls) -> "RateLimit":
        """FDA PDF downloads: generous but polite."""
        return cls(requests_per_second=1.0, requests_per_minute=30, burst_size=2)

    @classmethod
    def tavily(cls) -> "RateLimit":
        """Tavily: conservative for API usage."""
        return cls(requests_per_second=1.0, requests_per_minute=30, burst_size=2)

    @classmethod
    def fda_designations(cls) -> "RateLimit":
        """FDA orphan/designation APIs: reuse OpenFDA limits."""
        return cls(requests_per_second=3.0, requests_per_minute=240, burst_size=5)

    @classmethod
    def esmo(cls) -> "RateLimit":
        """ESMO Open journal / PubMed: conservative scraping."""
        return cls(requests_per_second=0.5, requests_per_minute=20, burst_size=2)

    @classmethod
    def default(cls) -> "RateLimit":
        """Conservative default for unknown sources."""
        return cls(requests_per_second=0.5, requests_per_minute=30, burst_size=2)


class TokenBucketLimiter:
    """
    Token bucket rate limiter with sliding window.

    Thread-safe for asyncio.
    """

    def __init__(self, rate_limit: RateLimit):
        self.rate_limit = rate_limit
        self.tokens = float(rate_limit.burst_size)
        self.last_update = time.monotonic()
        self.request_times: deque[float] = deque(maxlen=rate_limit.requests_per_minute)
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until a request can be made."""
        async with self._lock:
            now = time.monotonic()

            # Refill tokens based on time elapsed
            elapsed = now - self.last_update
            self.tokens = min(
                self.rate_limit.burst_size,
                self.tokens + elapsed * self.rate_limit.requests_per_second,
            )
            self.last_update = now

            # Check per-minute limit
            minute_ago = now - 60
            while self.request_times and self.request_times[0] < minute_ago:
                self.request_times.popleft()

            if len(self.request_times) >= self.rate_limit.requests_per_minute:
                # Wait until oldest request expires
                sleep_time = self.request_times[0] - minute_ago + 0.1
                await asyncio.sleep(sleep_time)

            # Wait for token
            if self.tokens < 1:
                sleep_time = (1 - self.tokens) / self.rate_limit.requests_per_second
                await asyncio.sleep(sleep_time)
                self.tokens = 0
            else:
                self.tokens -= 1

            self.request_times.append(time.monotonic())

    def acquire_sync(self) -> None:
        """Synchronous version of acquire for non-async contexts."""
        now = time.monotonic()

        # Refill tokens based on time elapsed
        elapsed = now - self.last_update
        self.tokens = min(
            self.rate_limit.burst_size,
            self.tokens + elapsed * self.rate_limit.requests_per_second,
        )
        self.last_update = now

        # Check per-minute limit
        minute_ago = now - 60
        while self.request_times and self.request_times[0] < minute_ago:
            self.request_times.popleft()

        if len(self.request_times) >= self.rate_limit.requests_per_minute:
            # Wait until oldest request expires
            sleep_time = self.request_times[0] - minute_ago + 0.1
            time.sleep(sleep_time)

        # Wait for token
        if self.tokens < 1:
            sleep_time = (1 - self.tokens) / self.rate_limit.requests_per_second
            time.sleep(sleep_time)
            self.tokens = 0
        else:
            self.tokens -= 1

        self.request_times.append(time.monotonic())

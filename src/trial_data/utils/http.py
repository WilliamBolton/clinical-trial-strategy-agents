"""HTTP client with rate limiting and compliance."""

from datetime import datetime
from typing import Any

import httpx

from trial_data.models.provenance import ContentHash, Provenance
from trial_data.utils.rate_limiter import RateLimit, TokenBucketLimiter

DEFAULT_USER_AGENT = "TrialTimelinesBot/1.0 (research; github.com/trial-timelines)"


class HttpClient:
    """
    HTTP client with built-in rate limiting.

    Uses httpx for sync and async requests.
    """

    def __init__(
        self,
        rate_limit: RateLimit | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = 30.0,
    ):
        self.rate_limit = rate_limit or RateLimit.default()
        self.rate_limiter = TokenBucketLimiter(self.rate_limit)
        self.user_agent = user_agent
        self.timeout = timeout
        self._client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        """Get or create httpx client."""
        if self._client is None:
            self._client = httpx.Client(
                headers={"User-Agent": self.user_agent},
                timeout=self.timeout,
                follow_redirects=True,
            )
        return self._client

    def close(self) -> None:
        """Close the client."""
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> "HttpClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def fetch(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[bytes, Provenance]:
        """
        Fetch URL with rate limiting.

        Returns (content, provenance).
        """
        # Rate limit
        self.rate_limiter.acquire_sync()

        # Prepare headers
        req_headers = {}
        if headers:
            req_headers.update(headers)

        # Fetch
        client = self._get_client()
        response = client.get(url, params=params, headers=req_headers)
        content = response.content

        provenance = Provenance(
            url=str(response.url),
            fetched_at=datetime.utcnow(),
            content_hash=ContentHash.from_bytes(content),
            http_status=response.status_code,
            etag=response.headers.get("ETag"),
            last_modified=response.headers.get("Last-Modified"),
            content_type=response.headers.get("Content-Type"),
        )

        return content, provenance

    def fetch_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[Any, Provenance]:
        """
        Fetch URL and parse JSON response.

        Returns (json_data, provenance).
        """
        content, provenance = self.fetch(url, params, headers)
        import json

        return json.loads(content), provenance

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        """
        Simple GET with rate limiting.

        Returns the response object.
        """
        self.rate_limiter.acquire_sync()
        client = self._get_client()
        return client.get(url, params=params, headers=headers)


class AsyncHttpClient:
    """
    Async HTTP client with built-in rate limiting.

    Uses httpx for async requests.
    """

    def __init__(
        self,
        rate_limit: RateLimit | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = 30.0,
    ):
        self.rate_limit = rate_limit or RateLimit.default()
        self.rate_limiter = TokenBucketLimiter(self.rate_limit)
        self.user_agent = user_agent
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create httpx client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                headers={"User-Agent": self.user_agent},
                timeout=self.timeout,
                follow_redirects=True,
            )
        return self._client

    async def close(self) -> None:
        """Close the client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> "AsyncHttpClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def fetch(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[bytes, Provenance]:
        """
        Fetch URL with rate limiting.

        Returns (content, provenance).
        """
        # Rate limit
        await self.rate_limiter.acquire()

        # Prepare headers
        req_headers = {}
        if headers:
            req_headers.update(headers)

        # Fetch
        client = await self._get_client()
        response = await client.get(url, params=params, headers=req_headers)
        content = response.content

        provenance = Provenance(
            url=str(response.url),
            fetched_at=datetime.utcnow(),
            content_hash=ContentHash.from_bytes(content),
            http_status=response.status_code,
            etag=response.headers.get("ETag"),
            last_modified=response.headers.get("Last-Modified"),
            content_type=response.headers.get("Content-Type"),
        )

        return content, provenance

    async def fetch_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[Any, Provenance]:
        """
        Fetch URL and parse JSON response.

        Returns (json_data, provenance).
        """
        content, provenance = await self.fetch(url, params, headers)
        import json

        return json.loads(content), provenance

"""Pluggable web search backends for the research collector."""

import os
from abc import ABC, abstractmethod
from typing import Any
from urllib.parse import urlparse

from rich.console import Console

from trial_data.models.research import SearchResult
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

console = Console()


class SearchBackend(ABC):
    """Abstract base for web search backends."""

    @abstractmethod
    def search(self, query: str, max_results: int = 10) -> list[SearchResult]:
        """Execute a search query and return results."""
        ...

    @abstractmethod
    def name(self) -> str:
        """Return the backend name for provenance tracking."""
        ...

    def close(self) -> None:
        """Clean up resources."""


class TavilySearchBackend(SearchBackend):
    """
    Tavily Search API backend.

    Returns structured search results with URLs, titles, and content snippets.
    Requires TAVILY_API_KEY environment variable.
    Free tier: 1000 searches/month.
    """

    def __init__(self, api_key: str | None = None, client: HttpClient | None = None):
        self.api_key = api_key or os.environ.get("TAVILY_API_KEY", "")
        self.client = client or HttpClient(
            rate_limit=RateLimit.tavily(),
            user_agent="TrialTimelinesBot/1.0 (research)",
        )
        self._owns_client = client is None

    def name(self) -> str:
        return "tavily"

    def search(self, query: str, max_results: int = 10) -> list[SearchResult]:
        if not self.api_key:
            console.print("[yellow]Warning: TAVILY_API_KEY not set, skipping search[/yellow]")
            return []

        url = "https://api.tavily.com/search"
        payload = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": "advanced",
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
        }

        try:
            self.client.rate_limiter.acquire_sync()
            response = self.client._get_client().post(
                url,
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            data = response.json()
        except Exception as e:
            console.print(f"[yellow]Tavily search failed: {e}[/yellow]")
            return []

        results = []
        for item in data.get("results", []):
            item_url = item.get("url", "")
            domain = urlparse(item_url).netloc if item_url else ""
            results.append(SearchResult(
                url=item_url,
                title=item.get("title", ""),
                snippet=item.get("content", ""),
                source_domain=domain,
                published_date=item.get("published_date"),
                search_query=query,
                search_backend="tavily",
                relevance_score=item.get("score"),
            ))
        return results

    def close(self) -> None:
        if self._owns_client:
            self.client.close()


class OpenAISearchBackend(SearchBackend):
    """
    OpenAI Responses API with web_search tool.

    Uses OpenAI's built-in web search to find results, then extracts
    URLs from response annotations. Requires OPENAI_API_KEY.
    """

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o"):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model

    def name(self) -> str:
        return "openai"

    def search(self, query: str, max_results: int = 10) -> list[SearchResult]:
        if not self.api_key:
            console.print("[yellow]Warning: OPENAI_API_KEY not set, skipping search[/yellow]")
            return []

        try:
            import openai
        except ImportError:
            console.print("[yellow]openai package not installed, skipping search[/yellow]")
            return []

        try:
            client = openai.OpenAI(api_key=self.api_key)
            response = client.responses.create(
                model=self.model,
                tools=[{"type": "web_search_preview"}],
                input=(
                    f"Search the web for: {query}\n\n"
                    f"Return up to {max_results} relevant results."
                ),
            )
        except Exception as e:
            console.print(f"[yellow]OpenAI web search failed: {e}[/yellow]")
            return []

        return self._extract_results_from_response(response, query)

    def _extract_results_from_response(
        self, response: Any, query: str
    ) -> list[SearchResult]:
        """Extract SearchResult objects from OpenAI response annotations."""
        results = []
        seen_urls: set[str] = set()

        for item in response.output:
            if not hasattr(item, "content"):
                continue
            for content_block in item.content:
                if not hasattr(content_block, "annotations"):
                    continue
                for annotation in content_block.annotations:
                    if not hasattr(annotation, "url"):
                        continue
                    url = annotation.url
                    if url in seen_urls:
                        continue
                    seen_urls.add(url)

                    title = getattr(annotation, "title", "") or ""
                    domain = urlparse(url).netloc if url else ""
                    results.append(SearchResult(
                        url=url,
                        title=title,
                        snippet=self._get_surrounding_text(content_block, annotation),
                        source_domain=domain,
                        search_query=query,
                        search_backend="openai",
                    ))
        return results

    def _get_surrounding_text(self, content_block: Any, annotation: Any) -> str:
        """Extract snippet text near the annotation."""
        text = getattr(content_block, "text", "")
        if not text:
            return ""
        # Return up to 500 chars as snippet
        return text[:500]

    def close(self) -> None:
        pass


def create_search_backend(
    backend_name: str = "openai",
    api_key: str | None = None,
    **kwargs: Any,
) -> SearchBackend:
    """Factory function to create a search backend by name."""
    if backend_name == "tavily":
        return TavilySearchBackend(api_key=api_key, **kwargs)
    elif backend_name == "openai":
        return OpenAISearchBackend(api_key=api_key, **kwargs)
    else:
        raise ValueError(f"Unknown search backend: {backend_name}")

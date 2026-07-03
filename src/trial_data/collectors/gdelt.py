"""GDELT collector for news and press releases."""

from __future__ import annotations

import time
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.evidence import (
    EvidenceItem,
    EvidenceType,
    NewsMetadata,
)
from trial_data.models.provenance import Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

# GDELT DOC 2.0 API
GDELT_DOC_API = "https://api.gdeltproject.org/api/v2/doc/doc"

# Cap extracted article text at 100KB to keep storage reasonable
_MAX_TEXT_BYTES = 100_000

console = Console()


def _extract_article_text(html: str) -> str | None:
    """Extract clean article text from HTML using trafilatura.

    Returns ``None`` when extraction fails or trafilatura is unavailable.
    """
    try:
        import trafilatura
    except ImportError:
        return None

    try:
        text = trafilatura.extract(html)
        if text and len(text.encode("utf-8")) > _MAX_TEXT_BYTES:
            # Truncate to stay within the cap (decode-safe boundary)
            encoded = text.encode("utf-8")[:_MAX_TEXT_BYTES]
            text = encoded.decode("utf-8", errors="ignore")
        return text or None
    except Exception:
        return None


class GDELTCollector:
    """
    Collector for GDELT DOC 2.0 API.

    GDELT monitors news worldwide and provides free access.
    API docs: https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/

    Rate limit: Be conservative (~30/minute)
    """

    def __init__(self, client: HttpClient | None = None):
        self.client = client or HttpClient(
            rate_limit=RateLimit.gdelt(),
            user_agent="TrialTimelinesBot/1.0 (research)",
        )
        self._owns_client = client is None

    def close(self) -> None:
        """Close the HTTP client if we own it."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> GDELTCollector:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def search_articles(
        self,
        query: str,
        mode: str = "artlist",
        max_results: int = 100,
        source_lang: str = "english",
        timespan: str = "1y",  # Look back 1 year by default
    ) -> Iterator[tuple[dict[str, Any], Provenance]]:
        """
        Search for articles matching query.

        Modes:
        - artlist: Returns list of articles
        - timelinevol: Timeline of volume
        - timelinetone: Timeline of tone

        Yields (article_data, provenance) tuples.
        """
        params = {
            "query": query,
            "mode": mode,
            "format": "json",
            "maxrecords": str(min(max_results, 250)),  # GDELT max is 250
            "sourcelang": source_lang,
            "timespan": timespan,
        }

        # Build URL with query params
        url = GDELT_DOC_API

        try:
            data, provenance = self.client.fetch_json(url, params=params)
        except Exception as e:
            console.print(f"[yellow]Warning: GDELT search failed: {e}[/yellow]")
            return

        articles = data.get("articles", [])
        if not articles:
            return

        for article in articles[:max_results]:
            yield article, provenance

    def _fetch_article_text(self, article_url: str) -> str | None:
        """Download an article page and extract its text.

        Returns extracted text, or ``None`` on failure.
        Adds a 1-second delay between downloads to be polite.
        """
        if not article_url:
            return None

        try:
            html_bytes, _provenance = self.client.fetch(article_url)
        except Exception as e:
            console.print(
                f"[dim]Could not fetch article {article_url}: {e}[/dim]"
            )
            return None
        finally:
            # Polite delay between article downloads
            time.sleep(1)

        try:
            html = html_bytes.decode("utf-8", errors="replace")
        except Exception:
            return None

        return _extract_article_text(html)

    def collect_for_asset(
        self,
        asset: Asset,
        max_per_query: int = 50,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """
        Collect news articles for an asset.

        After getting article metadata from the GDELT API, fetches the actual
        article URL and uses trafilatura to extract clean text.  The extracted
        text is stored as ``extracted_text`` in the same JSON record.

        Yields RawFetch objects.

        **kwargs accepts ``known_urls`` dict mapping URL to content hash for
        skipping previously downloaded content.
        """
        import json

        known_urls: dict[str, str] = kwargs.get("known_urls", {})
        seen_urls: set[str] = set()

        def _process_article(
            article: dict[str, Any],
            provenance: Provenance,
        ) -> RawFetch | None:
            url = article.get("url", "")
            if url in seen_urls:
                return None
            seen_urls.add(url)

            if url in known_urls:
                return None

            # Fetch the actual article text
            extracted = self._fetch_article_text(url)
            if extracted:
                article["extracted_text"] = extracted

            content = json.dumps(article).encode("utf-8")
            return RawFetch(
                provenance=provenance,
                content=content,
                source_type="gdelt",
            )

        # Search by asset queries
        queries = asset.get_queries_for_source("gdelt")
        for seed_query in queries:
            console.print(f"[dim]Searching GDELT: {seed_query.query}[/dim]")

            for article, provenance in self.search_articles(
                query=seed_query.query,
                max_results=max_per_query,
            ):
                fetch = _process_article(article, provenance)
                if fetch is not None:
                    yield fetch

        # Search for press releases specifically
        for name in asset.get_all_names():
            # Search for press releases
            pr_query = (
                f'"{name}" (press release OR announcement) '
                f"(FDA OR clinical trial OR approval)"
            )
            console.print(f"[dim]Searching GDELT press releases: {name}[/dim]")

            for article, provenance in self.search_articles(
                query=pr_query,
                max_results=max_per_query,
            ):
                fetch = _process_article(article, provenance)
                if fetch is not None:
                    yield fetch

            # Also search for general clinical news
            news_query = (
                f'"{name}" (phase 1 OR phase 2 OR phase 3 '
                f"OR efficacy OR safety OR results)"
            )
            console.print(f"[dim]Searching GDELT clinical news: {name}[/dim]")

            for article, provenance in self.search_articles(
                query=news_query,
                max_results=max_per_query,
            ):
                fetch = _process_article(article, provenance)
                if fetch is not None:
                    yield fetch

    def raw_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert raw GDELT article data to EvidenceItem."""
        # Parse seendate
        seendate = None
        seendate_str = raw_data.get("seendate", "")
        if seendate_str:
            try:
                # GDELT format: YYYYMMDDTHHmmssZ
                seendate = datetime.strptime(seendate_str, "%Y%m%dT%H%M%SZ")
            except (ValueError, TypeError):
                pass

        metadata = NewsMetadata(
            source_name=raw_data.get("sourcecountry"),
            source_domain=raw_data.get("domain"),
            gdelt_url=raw_data.get("url"),
            language=raw_data.get("language"),
            tone=raw_data.get("tone"),
            themes=(
                raw_data.get("themes", "").split(";") if raw_data.get("themes") else []
            ),
            seendate=seendate,
        )

        # Determine evidence type based on source
        url = raw_data.get("url", "")
        domain = raw_data.get("domain", "").lower()

        evidence_type = EvidenceType.NEWS_ARTICLE
        if any(
            pr_domain in domain
            for pr_domain in [
                "prnewswire",
                "businesswire",
                "globenewswire",
                "pr.com",
            ]
        ):
            evidence_type = EvidenceType.PRESS_RELEASE

        # Use extracted article text as content_text when available
        content_text = raw_data.get("extracted_text")

        return EvidenceItem.create(
            evidence_type=evidence_type,
            title=raw_data.get("title", "Untitled"),
            url=url,
            asset_slug=asset_slug,
            provenance=provenance,
            content_text=content_text,
            abstract=raw_data.get("socialimage"),  # Sometimes has description
            metadata=metadata,
        )

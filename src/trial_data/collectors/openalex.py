"""OpenAlex collector for publications.

Fetches publication metadata from the OpenAlex API and, when a work has
an open-access URL, downloads the full text via trafilatura (for HTML)
or pdfplumber (for PDFs).
"""

import io
import time
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.evidence import (
    EvidenceItem,
    EvidenceType,
    PublicationMetadata,
)
from trial_data.models.provenance import Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

OPENALEX_API_BASE = "https://api.openalex.org"

# Cap full text at 200KB to keep storage manageable
_MAX_FULL_TEXT_BYTES = 200_000

console = Console()


def _extract_text_from_html(html_bytes: bytes) -> str | None:
    """Extract clean text from HTML using trafilatura.

    Returns ``None`` when trafilatura is not installed or extraction fails.
    """
    try:
        import trafilatura
    except ImportError:
        return None

    try:
        text = trafilatura.extract(html_bytes.decode("utf-8", errors="replace"))
        return text
    except Exception:
        return None


def _extract_text_from_pdf(pdf_bytes: bytes) -> str | None:
    """Extract text from PDF bytes using pdfplumber.

    Returns ``None`` when pdfplumber is not installed or extraction fails.
    """
    try:
        import pdfplumber
    except ImportError:
        return None

    try:
        pages_text: list[str] = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)
        return "\n\n".join(pages_text) if pages_text else None
    except Exception:
        return None


def _cap_text(text: str) -> str:
    """Truncate text to _MAX_FULL_TEXT_BYTES (UTF-8 safe)."""
    encoded = text.encode("utf-8")
    if len(encoded) <= _MAX_FULL_TEXT_BYTES:
        return text
    return encoded[:_MAX_FULL_TEXT_BYTES].decode("utf-8", errors="ignore")


class OpenAlexCollector:
    """
    Collector for OpenAlex publications API.

    OpenAlex is a free, open catalog of scholarly works.
    API docs: https://docs.openalex.org/

    When a work has an open-access URL, the collector fetches the full
    text from that URL and stores it alongside the metadata.

    Rate limit: 100k/day in polite pool (with mailto param)
    """

    def __init__(
        self,
        client: HttpClient | None = None,
        contact_email: str = "",
    ):
        self.client = client or HttpClient(
            rate_limit=RateLimit.openalex(),
            user_agent="TrialTimelinesBot/1.0 (research)",
        )
        self._owns_client = client is None
        # Adding email to get into polite pool
        self.contact_email = contact_email

    def close(self) -> None:
        """Close the HTTP client if we own it."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "OpenAlexCollector":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def search_works(
        self,
        query: str,
        filters: dict[str, str] | None = None,
        max_results: int = 100,
    ) -> Iterator[tuple[dict[str, Any], Provenance]]:
        """
        Search for works matching query.

        Yields (work_data, provenance) tuples.
        """
        url = f"{OPENALEX_API_BASE}/works"
        page = 1
        per_page = min(max_results, 100)
        total_fetched = 0

        while total_fetched < max_results:
            params: dict[str, Any] = {
                "search": query,
                "page": page,
                "per_page": per_page,
            }

            # Add mailto for polite pool
            if self.contact_email:
                params["mailto"] = self.contact_email

            # Add filters
            if filters:
                filter_parts = []
                for key, value in filters.items():
                    filter_parts.append(f"{key}:{value}")
                if filter_parts:
                    params["filter"] = ",".join(filter_parts)

            try:
                data, provenance = self.client.fetch_json(url, params=params)
            except Exception as e:
                console.print(f"[yellow]Warning: OpenAlex search failed: {e}[/yellow]")
                break

            results = data.get("results", [])
            if not results:
                break

            for work in results:
                if total_fetched >= max_results:
                    break
                if work is None:
                    continue
                yield work, provenance
                total_fetched += 1

            page += 1
            if total_fetched >= data.get("meta", {}).get("count", 0):
                break

    def get_work(self, openalex_id: str) -> tuple[dict[str, Any], Provenance]:
        """
        Get a specific work by OpenAlex ID.

        Returns (work_data, provenance).
        """
        # Handle various ID formats
        if openalex_id.startswith("https://"):
            url = openalex_id
        elif openalex_id.startswith("W"):
            url = f"{OPENALEX_API_BASE}/works/{openalex_id}"
        else:
            url = f"{OPENALEX_API_BASE}/works/{openalex_id}"

        params = {}
        if self.contact_email:
            params["mailto"] = self.contact_email

        return self.client.fetch_json(url, params=params)

    def _fetch_full_text(self, oa_url: str) -> str | None:
        """Fetch full text from an open-access URL.

        Tries trafilatura for HTML, pdfplumber for PDFs.
        Includes a 1s delay between fetches to be polite.
        Returns plain text or ``None`` on failure.
        """
        # Polite delay between full-text fetches
        time.sleep(1.0)

        try:
            content_bytes, prov = self.client.fetch(oa_url)
        except Exception as e:
            console.print(f"[yellow]Warning: Full text fetch failed for {oa_url}: {e}[/yellow]")
            return None

        content_type = (prov.content_type or "").lower()

        # Try PDF extraction first if content looks like a PDF
        if "pdf" in content_type or oa_url.lower().endswith(".pdf"):
            text = _extract_text_from_pdf(content_bytes)
            if text:
                return _cap_text(text)

        # Try HTML extraction via trafilatura
        text = _extract_text_from_html(content_bytes)
        if text:
            return _cap_text(text)

        # If content-type was not PDF but trafilatura failed,
        # try PDF extraction as a last resort (some servers lie)
        if "pdf" not in content_type:
            text = _extract_text_from_pdf(content_bytes)
            if text:
                return _cap_text(text)

        return None

    def collect_for_asset(
        self,
        asset: Asset,
        max_per_query: int = 50,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """
        Collect publications for an asset.

        When a work has an open-access URL, fetches full text and
        includes it in the work record under the ``full_text`` key.

        Yields RawFetch objects.

        **kwargs accepts ``known_urls`` dict mapping URL to content hash for
        skipping previously downloaded content.
        """
        import json

        known_urls: dict[str, str] = kwargs.get("known_urls", {})
        seen_ids: set[str] = set()

        # Build set of known OA full-text URLs.
        # The URL index has API search URLs as keys, but we need to
        # check OA full-text URLs. Scan stored evidence for DOIs to
        # skip already-processed works.
        _known_oa_urls = set(known_urls.keys())
        # Also skip works we already yielded in a previous run by
        # tracking DOIs from the evidence store
        from pathlib import Path as _Path

        _skip_file = _Path("data/cache") / "openalex_seen_ids" / f"{asset.slug}.json"
        _previously_seen: set[str] = set()
        if _skip_file.exists():
            try:
                _previously_seen = set(json.loads(_skip_file.read_text()))
            except Exception:
                pass

        def _process_work(
            work: dict[str, Any],
            provenance: Provenance,
        ) -> RawFetch | None:
            """Enrich a work with full text and yield as RawFetch."""
            work_id = work.get("id", "")
            if work_id in seen_ids or work_id in _previously_seen:
                return None
            seen_ids.add(work_id)

            # Check for open-access full text URL
            oa_info = work.get("open_access", {})
            oa_url = oa_info.get("oa_url") if oa_info else None

            if oa_url and oa_url not in _known_oa_urls:
                console.print(f"[dim]Fetching full text from {oa_url}[/dim]")
                full_text = self._fetch_full_text(oa_url)
                if full_text:
                    work["full_text"] = full_text
                    console.print(f"[dim]Got full text ({len(full_text):,} chars)[/dim]")

            content = json.dumps(work).encode("utf-8")
            return RawFetch(
                provenance=provenance,
                content=content,
                source_type="openalex",
            )

        # Search by asset queries
        queries = asset.get_queries_for_source("openalex")
        for seed_query in queries:
            console.print(f"[dim]Searching OpenAlex: {seed_query.query}[/dim]")

            for work, provenance in self.search_works(
                query=seed_query.query,
                filters=seed_query.filters,
                max_results=max_per_query,
            ):
                raw = _process_work(work, provenance)
                if raw is not None:
                    yield raw

        # Also search by name and synonyms with clinical trial filter
        for name in asset.get_all_names():
            query = f'"{name}" clinical trial'
            console.print(f"[dim]Searching OpenAlex: {query}[/dim]")

            for work, provenance in self.search_works(
                query=query,
                max_results=max_per_query,
            ):
                raw = _process_work(work, provenance)
                if raw is not None:
                    yield raw

        # Save seen IDs for future runs
        _skip_file.parent.mkdir(parents=True, exist_ok=True)
        all_seen = _previously_seen | seen_ids
        _skip_file.write_text(json.dumps(sorted(all_seen)))

    def raw_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert raw OpenAlex work data to EvidenceItem."""
        # Extract publication date
        pub_date = None
        pub_date_str = raw_data.get("publication_date")
        if pub_date_str:
            try:
                pub_date = datetime.strptime(pub_date_str, "%Y-%m-%d")
            except (ValueError, TypeError):
                pass

        # Fallback: use publication_year if no exact date
        if pub_date is None:
            pub_year = raw_data.get("publication_year")
            if pub_year:
                try:
                    pub_date = datetime(int(pub_year), 1, 1)
                except (ValueError, TypeError):
                    pass

        # Extract authors
        authors = []
        for authorship in raw_data.get("authorships", [])[:10]:
            author = authorship.get("author", {})
            if name := author.get("display_name"):
                authors.append(name)

        # Extract IDs
        ids = raw_data.get("ids", {})

        primary_loc = raw_data.get("primary_location") or {}
        source_info = primary_loc.get("source") or {}

        metadata = PublicationMetadata(
            doi=ids.get("doi"),
            pmid=ids.get("pmid"),
            pmcid=ids.get("pmcid"),
            openalex_id=raw_data.get("id"),
            journal=source_info.get("display_name"),
            publication_date=pub_date,
            authors=authors,
            cited_by_count=raw_data.get("cited_by_count"),
            is_open_access=raw_data.get("open_access", {}).get("is_oa"),
        )

        # Get title and abstract
        title = raw_data.get("title", "Untitled")
        abstract = None
        full_text = raw_data.get("full_text")

        # OpenAlex provides abstract as inverted index, reconstruct
        abstract_inverted = raw_data.get("abstract_inverted_index")
        if abstract_inverted:
            # Reconstruct abstract from inverted index
            words: dict[int, str] = {}
            for word, positions in abstract_inverted.items():
                for pos in positions:
                    words[pos] = word
            if words:
                abstract = " ".join(words[i] for i in sorted(words.keys()))

        return EvidenceItem.create(
            evidence_type=EvidenceType.PUBLICATION,
            title=title,
            url=raw_data.get("id", ""),
            asset_slug=asset_slug,
            provenance=provenance,
            content_text=full_text,
            abstract=abstract,
            metadata=metadata,
        )

"""PatentsView API collector for patent data.

Fetches patent metadata from the PatentsView API and full patent text
from Google Patents via trafilatura.  Each patent produces up to two
RawFetch objects: the original metadata JSON and the full text record.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.evidence import (
    EvidenceItem,
    EvidenceType,
    PatentMetadata,
)
from trial_data.models.provenance import ContentHash, Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

PATENTSVIEW_API_BASE = "https://api.patentsview.org/patents/query"
GOOGLE_PATENTS_BASE = "https://patents.google.com/patent"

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


def _cap_text(text: str) -> str:
    """Truncate text to _MAX_FULL_TEXT_BYTES (UTF-8 safe)."""
    encoded = text.encode("utf-8")
    if len(encoded) <= _MAX_FULL_TEXT_BYTES:
        return text
    return encoded[:_MAX_FULL_TEXT_BYTES].decode("utf-8", errors="ignore")


def _split_claims_and_description(text: str) -> tuple[str | None, str | None]:
    """Attempt to split full patent text into claims and description.

    Google Patents pages typically have a "Claims" section followed by
    a "Description" section.  We try to locate these by keyword.

    Returns (claims_text, full_text_without_claims) but if we cannot
    split, returns (None, full_text).
    """
    text_lower = text.lower()

    # Look for "claims" section marker
    claims_start = None
    for marker in ("claims\n", "claims (", "what is claimed"):
        idx = text_lower.find(marker)
        if idx != -1:
            claims_start = idx
            break

    if claims_start is None:
        return None, text

    # Look for "description" section after claims, or just use
    # everything after claims header as claims text
    desc_start = None
    for marker in ("description\n", "detailed description"):
        idx = text_lower.find(marker, claims_start + 10)
        if idx != -1:
            desc_start = idx
            break

    if desc_start is not None and desc_start > claims_start:
        claims_text = text[claims_start:desc_start].strip()
        # Return the whole text as full_text (it has everything)
        return claims_text, text
    else:
        # Claims are at the end; everything from claims_start is claims
        claims_text = text[claims_start:].strip()
        return claims_text, text


class PatentsViewCollector:
    """
    Collector for PatentsView API v1.

    Searches US patent data by drug name and assignee organization.
    After fetching metadata, downloads the full patent text from
    Google Patents and extracts it with trafilatura.

    API docs: https://patentsview.org/apis/api-endpoints/patents

    Rate limit: No documented limit; we use a polite 2 req/sec.
    """

    def __init__(self, client: HttpClient | None = None):
        self.client = client or HttpClient(
            rate_limit=RateLimit.patentsview(),
            user_agent="TrialTimelinesBot/1.0 (research; clinical-trial-timeline-builder)",
        )
        self._owns_client = client is None

    def close(self) -> None:
        """Close the HTTP client if we own it."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> PatentsViewCollector:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def search_patents(
        self,
        drug_name: str,
        assignee: str | None = None,
        max_results: int = 25,
    ) -> Iterator[tuple[dict[str, Any], Provenance]]:
        """
        Search for patents matching a drug name, optionally filtered
        by assignee.

        Yields (patent_data, provenance) tuples.
        """
        # Build the query JSON
        name_clause: dict[str, Any] = {
            "_or": [
                {"_text_any": {"patent_title": drug_name}},
                {"_text_any": {"patent_abstract": drug_name}},
            ]
        }

        if assignee:
            query_obj: dict[str, Any] = {
                "_and": [
                    name_clause,
                    {"assignee_organization": assignee},
                ]
            }
        else:
            query_obj = name_clause

        fields = [
            "patent_number",
            "patent_title",
            "patent_date",
            "patent_abstract",
            "assignees",
        ]

        options = {"per_page": min(max_results, 100)}

        # PatentsView v1 uses GET with JSON-encoded query params
        params: dict[str, str] = {
            "q": json.dumps(query_obj),
            "f": json.dumps(fields),
            "o": json.dumps(options),
        }

        try:
            data, provenance = self.client.fetch_json(PATENTSVIEW_API_BASE, params=params)
        except Exception as e:
            console.print(f"[yellow]Warning: PatentsView search failed: {e}[/yellow]")
            return

        patents = data.get("patents")
        if not patents:
            return

        for patent in patents[:max_results]:
            yield patent, provenance

    def _fetch_google_patents_text(
        self, patent_number: str
    ) -> tuple[str | None, str | None, bytes | None]:
        """Fetch full text from Google Patents for a US patent.

        Returns (full_text, claims_text, raw_html_bytes).
        All may be ``None`` on failure.  Includes a 1s polite delay.
        """
        # Polite delay between Google Patents fetches
        time.sleep(1.0)

        url = f"{GOOGLE_PATENTS_BASE}/US{patent_number}/en"

        try:
            html_bytes, _prov = self.client.fetch(url)
        except Exception as e:
            console.print(
                f"[yellow]Warning: Google Patents fetch failed for US{patent_number}: {e}[/yellow]"
            )
            return None, None, None

        text = _extract_text_from_html(html_bytes)
        if not text:
            return None, None, html_bytes

        text = _cap_text(text)
        claims_text, full_text = _split_claims_and_description(text)
        if claims_text:
            claims_text = _cap_text(claims_text)
        if full_text:
            full_text = _cap_text(full_text)

        return full_text, claims_text, html_bytes

    def collect_for_asset(
        self,
        asset: Asset,
        max_per_query: int = 25,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """
        Collect patents for an asset.

        Searches by each drug name and synonym, optionally filtered by
        sponsor organization.  Deduplicates by patent_number.

        For each patent, yields:
        1. Metadata JSON with ``source_type="patentsview"``
        2. (If available) raw HTML with
           ``source_type="patentsview_html"``

        The metadata JSON is enriched with ``full_text`` and
        ``claims_text`` when Google Patents fetch succeeds.

        Yields RawFetch objects.

        **kwargs accepts ``known_urls`` dict mapping URL to content hash for
        skipping previously downloaded content.
        """
        known_urls: dict[str, str] = kwargs.get("known_urls", {})
        seen_patent_numbers: set[str] = set()

        sponsor_name = asset.sponsor.name

        def _process_patent(
            patent: dict[str, Any],
            provenance: Provenance,
        ) -> Iterator[RawFetch]:
            """Process a single patent: fetch full text, yield fetches."""
            patent_number = patent.get("patent_number", "")
            if not patent_number or patent_number in seen_patent_numbers:
                return
            seen_patent_numbers.add(patent_number)

            # Check if Google Patents HTML is already cached
            gp_url = f"{GOOGLE_PATENTS_BASE}/US{patent_number}/en"
            if gp_url in known_urls:
                # Still yield metadata without full text
                content = json.dumps(patent).encode("utf-8")
                yield RawFetch(
                    provenance=provenance,
                    content=content,
                    source_type="patentsview",
                )
                return

            # Fetch full text from Google Patents
            full_text, claims_text, html_bytes = self._fetch_google_patents_text(patent_number)

            if full_text:
                patent["full_text"] = full_text
                console.print(
                    f"[dim]Got full text for US{patent_number} ({len(full_text):,} chars)[/dim]"
                )
            if claims_text:
                patent["claims_text"] = claims_text

            # 1. Yield metadata JSON (enriched with full text)
            content = json.dumps(patent).encode("utf-8")
            yield RawFetch(
                provenance=provenance,
                content=content,
                source_type="patentsview",
            )

            # 2. Yield raw HTML if we fetched it
            if html_bytes:
                html_url = f"{GOOGLE_PATENTS_BASE}/US{patent_number}/en"
                html_provenance = Provenance(
                    url=html_url,
                    fetched_at=provenance.fetched_at,
                    content_hash=ContentHash.from_bytes(html_bytes),
                    http_status=200,
                    content_type="text/html",
                )
                yield RawFetch(
                    provenance=html_provenance,
                    content=html_bytes,
                    source_type="patentsview_html",
                )

        for name in asset.get_all_names():
            # Search with sponsor filter
            console.print(f"[dim]Searching PatentsView: {name} (assignee={sponsor_name})[/dim]")

            for patent, provenance in self.search_patents(
                drug_name=name,
                assignee=sponsor_name,
                max_results=max_per_query,
            ):
                yield from _process_patent(patent, provenance)

            # Search without sponsor filter for broader coverage
            console.print(f"[dim]Searching PatentsView: {name} (no assignee filter)[/dim]")

            for patent, provenance in self.search_patents(
                drug_name=name,
                assignee=None,
                max_results=max_per_query,
            ):
                yield from _process_patent(patent, provenance)

    def raw_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert raw PatentsView patent data to EvidenceItem."""
        patent_number = raw_data.get("patent_number", "")
        patent_title = raw_data.get("patent_title", "Untitled Patent")
        patent_date = raw_data.get("patent_date")  # grant date

        # Extract assignee and inventor info from nested structures
        assignees_list = raw_data.get("assignees", [])
        assignee_name: str | None = None
        if assignees_list and isinstance(assignees_list, list):
            first_assignee = assignees_list[0]
            if isinstance(first_assignee, dict):
                assignee_name = first_assignee.get("assignee_organization")

        inventors: list[str] = []
        inventors_list = raw_data.get("inventors", [])
        if isinstance(inventors_list, list):
            for inv in inventors_list:
                if isinstance(inv, dict):
                    first = inv.get("inventor_first_name", "")
                    last = inv.get("inventor_last_name", "")
                    full = f"{first} {last}".strip()
                    if full:
                        inventors.append(full)

        # Extract CPC codes if present
        cpc_codes: list[str] = []
        cpcs = raw_data.get("cpcs", [])
        if isinstance(cpcs, list):
            for cpc in cpcs:
                if isinstance(cpc, dict):
                    group_id = cpc.get("cpc_group_id")
                    if group_id:
                        cpc_codes.append(group_id)

        # Extract application (filing) date if present
        applications = raw_data.get("applications", [])
        filing_date: str | None = None
        if isinstance(applications, list) and applications:
            first_app = applications[0]
            if isinstance(first_app, dict):
                filing_date = first_app.get("app_date")

        metadata = PatentMetadata(
            patent_number=patent_number,
            filing_date=filing_date,
            grant_date=patent_date,
            assignee=assignee_name,
            inventors=inventors,
            cpc_codes=cpc_codes,
        )

        url = f"https://patents.google.com/patent/US{patent_number}" if patent_number else ""

        # Build content_text from full_text or claims
        full_text = raw_data.get("full_text")
        claims_text = raw_data.get("claims_text")
        content_text = full_text or claims_text

        return EvidenceItem.create(
            evidence_type=EvidenceType.PATENT,
            title=f"US{patent_number}: {patent_title}",
            url=url,
            asset_slug=asset_slug,
            provenance=provenance,
            content_text=content_text,
            abstract=raw_data.get("patent_abstract"),
            metadata=metadata,
        )

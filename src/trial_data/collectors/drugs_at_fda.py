"""Drugs@FDA collector for regulatory history and clinical review documents.

Fetches structured approval/submission history and downloadable review PDFs
from the FDA's Drugs@FDA database via the OpenFDA drugsfda endpoint.  Unlike
the OpenFDACollector (which stores the same JSON as generic evidence), this
collector focuses on:

1. Detailed submission-level parsing (every supplement, amendment, approval)
2. Downloading the actual review PDF documents linked in ``application_docs``
3. Extracting NCT IDs from review PDFs for cross-referencing with trial data
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.evidence import (
    EvidenceItem,
    EvidenceType,
    FDAMetadata,
)
from trial_data.models.provenance import ContentHash, Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

DRUGSFDA_API_URL = "https://api.fda.gov/drug/drugsfda.json"

# Document types we care about — review docs and approval letters
_REVIEW_DOC_TYPES = {"Review", "Letter", "Clinical Review", "Medical Review"}

# Pattern for extracting NCT IDs from text
_NCT_RE = re.compile(r"NCT\d{8}")

console = Console()


def _extract_text_from_pdf(pdf_bytes: bytes) -> str | None:
    """Extract text from PDF bytes using pdfplumber.

    Returns ``None`` when pdfplumber is not installed or extraction fails.
    """
    try:
        import io

        import pdfplumber  # type: ignore[import-untyped]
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


def _is_review_doc(doc: dict[str, Any]) -> bool:
    """Return True if *doc* looks like a review or approval letter."""
    doc_type = doc.get("type", "")
    return any(keyword in doc_type for keyword in _REVIEW_DOC_TYPES)


class DrugsAtFDACollector:
    """Collector for FDA Drugs@FDA regulatory history and review documents.

    Uses the OpenFDA ``drugsfda.json`` endpoint to retrieve the full
    submission history for an NDA/BLA application, then optionally downloads
    the linked review PDFs.

    Parameters
    ----------
    client:
        Pre-configured ``HttpClient``.  If *None*, two clients are created
        internally — one for the OpenFDA JSON API and a second with a more
        generous rate limit for downloading PDFs from the FDA website.
    download_pdfs:
        When *True* (the default), review/letter PDFs listed in
        ``application_docs`` are fetched and yielded as separate
        ``RawFetch`` objects.
    """

    def __init__(
        self,
        client: HttpClient | None = None,
        pdf_client: HttpClient | None = None,
        download_pdfs: bool = True,
    ):
        self.client = client or HttpClient(
            rate_limit=RateLimit.openfda(),
            user_agent="TrialTimelinesBot/1.0 (research)",
        )
        self.pdf_client = pdf_client or HttpClient(
            rate_limit=RateLimit.fda_pdf(),
            user_agent="TrialTimelinesBot/1.0 (research)",
            timeout=120.0,
        )
        self._owns_client = client is None
        self._owns_pdf_client = pdf_client is None
        self.download_pdfs = download_pdfs

    # -- context manager ---------------------------------------------------

    def close(self) -> None:
        """Close HTTP clients that we own."""
        if self._owns_client:
            self.client.close()
        if self._owns_pdf_client:
            self.pdf_client.close()

    def __enter__(self) -> DrugsAtFDACollector:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # -- public API --------------------------------------------------------

    def collect_for_asset(
        self,
        asset: Asset,
        application_number: str | None = None,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """Collect Drugs@FDA data for an asset.

        Parameters
        ----------
        asset:
            The asset configuration.
        application_number:
            FDA application number (e.g. ``"NDA208065"``).  When not
            supplied the method looks for a ``drugs_at_fda`` seed query in
            the asset config whose *query* field holds the application
            number.  If neither is available the collector returns without
            yielding.
        **kwargs:
            Accepts ``known_urls`` dict mapping URL to content hash for
            skipping previously downloaded content.
        """
        known_urls: dict[str, str] = kwargs.get("known_urls", {})

        app_no = application_number or self._find_application_number(asset)
        if not app_no:
            console.print(
                "[yellow]Warning: No FDA application number found for "
                f"'{asset.name}'; skipping Drugs@FDA collection.[/yellow]"
            )
            return

        # Normalise — strip leading "NDA"/"BLA" prefix if the user included
        # it in the search param, because the API expects the raw format
        # like "NDA208065".
        app_no = app_no.strip().upper()

        console.print(
            f"[dim]Fetching Drugs@FDA submissions for {app_no}[/dim]"
        )

        # 1. Fetch the drugsfda JSON for this application
        yield from self._fetch_application_json(app_no, asset)

        # 2. Optionally download review PDFs
        if self.download_pdfs:
            yield from self._fetch_review_pdfs(app_no, asset, known_urls)

    def collect_by_application_number(
        self,
        application_number: str,
    ) -> Iterator[RawFetch]:
        """Collect Drugs@FDA data by application number only (no asset).

        Useful when you know the NDA/BLA number but don't have a full
        ``Asset`` config.  Yields the same ``RawFetch`` objects.
        """
        app_no = application_number.strip().upper()

        console.print(
            f"[dim]Fetching Drugs@FDA submissions for {app_no}[/dim]"
        )

        yield from self._fetch_application_json(app_no, asset=None)

        if self.download_pdfs:
            yield from self._fetch_review_pdfs(app_no, asset=None)

    def raw_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert raw Drugs@FDA data to an ``EvidenceItem``."""
        doc_kind = raw_data.get("_drugs_at_fda_kind", "approval_history")

        if doc_kind == "review_pdf":
            return self._pdf_to_evidence(raw_data, asset_slug, provenance)
        return self._history_to_evidence(raw_data, asset_slug, provenance)

    # -- private: fetching -------------------------------------------------

    def _find_application_number(self, asset: Asset) -> str | None:
        """Find the FDA application number for this asset.

        Resolution order:
        1. ``asset.fda_application_number`` field
        2. Seed query with ``source="drugs_at_fda"``
        3. Auto-discover via OpenFDA brand/generic name search
        """
        # 1. Dedicated field
        app_no = getattr(asset, "fda_application_number", None)
        if app_no:
            return app_no
        # 2. Seed queries
        for sq in asset.get_queries_for_source("drugs_at_fda"):
            if sq.query:
                return sq.query
        # 3. Auto-discover from OpenFDA by drug name
        return self._discover_application_number(asset)

    def _discover_application_number(self, asset: Asset) -> str | None:
        """Query OpenFDA drugsfda endpoint by brand/generic name."""
        for name in asset.get_all_names():
            search = (
                f'openfda.brand_name:"{name}"'
                f'+openfda.generic_name:"{name}"'
            )
            url = "https://api.fda.gov/drug/drugsfda.json"
            try:
                data, prov = self.client.fetch_json(
                    url, params={"search": search, "limit": 1},
                )
                if prov.http_status != 200:
                    continue
                results = data.get("results", [])
                if results:
                    app_no = results[0].get("application_number")
                    if app_no:
                        console.print(
                            f"[dim]Auto-discovered FDA application: "
                            f"{app_no}[/dim]"
                        )
                        return app_no
            except Exception:
                continue
        return None

    def _fetch_application_json(
        self,
        app_no: str,
        asset: Asset | None,
    ) -> Iterator[RawFetch]:
        """Fetch the Drugs@FDA JSON for *app_no*."""
        params = {
            "search": f"application_number:{app_no}",
            "limit": 100,
        }

        try:
            data, provenance = self.client.fetch_json(
                DRUGSFDA_API_URL, params=params
            )
        except Exception as e:
            console.print(
                f"[yellow]Warning: Drugs@FDA API request failed for "
                f"'{app_no}': {e}[/yellow]"
            )
            return

        results = data.get("results", [])
        if not results:
            console.print(
                f"[dim]No Drugs@FDA results for {app_no}[/dim]"
            )
            return

        # Tag the payload so raw_to_evidence can distinguish it
        wrapped: dict[str, Any] = {
            "_drugs_at_fda_kind": "approval_history",
            "application_number": app_no,
            "results": results,
            "meta": data.get("meta", {}),
        }
        content = json.dumps(wrapped).encode("utf-8")

        n_submissions = sum(
            len(r.get("submissions", [])) for r in results
        )
        console.print(
            f"[green]Found {len(results)} application(s) with "
            f"{n_submissions} submission(s) for {app_no}[/green]"
        )

        yield RawFetch(
            provenance=provenance,
            content=content,
            source_type="drugs_at_fda",
        )

    def _fetch_review_pdfs(
        self,
        app_no: str,
        asset: Asset | None,
        known_urls: dict[str, str] | None = None,
    ) -> Iterator[RawFetch]:
        """Download review/letter PDFs for *app_no*.

        First fetches the JSON (cached if we already have it), then walks
        ``application_docs`` for each submission, filtering to review types.
        """
        if known_urls is None:
            known_urls = {}

        # Re-fetch the JSON to walk submissions (lightweight, hits cache
        # on the API side).
        params = {
            "search": f"application_number:{app_no}",
            "limit": 100,
        }
        try:
            data, _prov = self.client.fetch_json(
                DRUGSFDA_API_URL, params=params
            )
        except Exception:
            return

        results = data.get("results", [])
        seen_urls: set[str] = set()

        for result in results:
            for submission in result.get("submissions", []):
                for doc in submission.get("application_docs", []):
                    if not _is_review_doc(doc):
                        continue

                    doc_url = doc.get("url", "")
                    if not doc_url or doc_url in seen_urls:
                        continue
                    seen_urls.add(doc_url)

                    if doc_url in known_urls:
                        continue

                    yield from self._download_pdf(
                        doc_url,
                        doc,
                        submission,
                        app_no,
                    )

    def _download_pdf(
        self,
        url: str,
        doc: dict[str, Any],
        submission: dict[str, Any],
        app_no: str,
    ) -> Iterator[RawFetch]:
        """Download a single PDF and yield it as a ``RawFetch``."""
        doc_type = doc.get("type", "Unknown")
        doc_date = doc.get("date", submission.get("submission_status_date", ""))
        console.print(
            f"[dim]Downloading FDA {doc_type}: {url}[/dim]"
        )

        try:
            pdf_bytes, provenance = self.pdf_client.fetch(url)
        except Exception as e:
            console.print(
                f"[yellow]Warning: Failed to download FDA PDF "
                f"{url}: {e}[/yellow]"
            )
            return

        # Skip non-PDF responses (e.g. HTML error pages)
        content_type = provenance.content_type or ""
        if "pdf" not in content_type.lower() and len(pdf_bytes) < 1024:
            console.print(
                f"[yellow]Skipping non-PDF response from {url}[/yellow]"
            )
            return

        # Attempt text extraction
        pdf_text = _extract_text_from_pdf(pdf_bytes)
        nct_ids: list[str] = []
        if pdf_text:
            nct_ids = sorted(set(_NCT_RE.findall(pdf_text)))

        # 1. Store raw PDF bytes (immutable, content-addressed)
        pdf_provenance = Provenance(
            url=url,
            fetched_at=provenance.fetched_at,
            content_hash=ContentHash.from_bytes(pdf_bytes),
            http_status=provenance.http_status,
            content_type="application/pdf",
        )
        yield RawFetch(
            provenance=pdf_provenance,
            content=pdf_bytes,
            source_type="drugs_at_fda_pdf",
        )

        # 2. Store processed JSON with extracted text + metadata
        wrapped: dict[str, Any] = {
            "_drugs_at_fda_kind": "review_pdf",
            "application_number": app_no,
            "doc_type": doc_type,
            "doc_url": url,
            "doc_date": doc_date,
            "submission_type": submission.get("submission_type", ""),
            "submission_number": submission.get("submission_number", ""),
            "submission_status": submission.get("submission_status", ""),
            "review_priority": submission.get("review_priority", ""),
            "extracted_text": pdf_text,
            "extracted_nct_ids": nct_ids,
            "raw_pdf_hash": str(pdf_provenance.content_hash),
        }
        json_content = json.dumps(wrapped).encode("utf-8")

        if nct_ids:
            console.print(
                f"[green]Extracted {len(nct_ids)} NCT ID(s) from "
                f"{doc_type}: {', '.join(nct_ids[:5])}"
                f"{'...' if len(nct_ids) > 5 else ''}[/green]"
            )

        yield RawFetch(
            provenance=provenance,
            content=json_content,
            source_type="drugs_at_fda",
        )

    # -- private: evidence conversion -------------------------------------

    def _history_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert approval-history JSON to an ``EvidenceItem``."""
        app_no = raw_data.get("application_number", "")
        results = raw_data.get("results", [])
        first = results[0] if results else {}

        # Collect brand names
        products = first.get("products", [])
        brand_names = {
            p.get("brand_name", "")
            for p in products
            if p.get("brand_name")
        }
        title = (
            f"Drugs@FDA Regulatory History: {', '.join(sorted(brand_names))}"
            if brand_names
            else f"Drugs@FDA Regulatory History: {app_no}"
        )

        # Build detailed submission timeline as content text
        lines: list[str] = [f"Application: {app_no}", ""]
        all_submissions: list[dict[str, Any]] = []
        for result in results:
            all_submissions.extend(result.get("submissions", []))

        # Sort by date descending
        all_submissions.sort(
            key=lambda s: s.get("submission_status_date", ""),
            reverse=True,
        )

        latest_sub = all_submissions[0] if all_submissions else {}
        approval_date = latest_sub.get("submission_status_date")
        submission_type = latest_sub.get("submission_type")
        review_priority = latest_sub.get("review_priority")

        for sub in all_submissions:
            sub_type = sub.get("submission_type", "")
            sub_num = sub.get("submission_number", "")
            sub_date = sub.get("submission_status_date", "")
            sub_status = sub.get("submission_status", "")
            priority = sub.get("review_priority", "")
            line = f"{sub_type}{sub_num}: {sub_status} ({sub_date})"
            if priority:
                line += f" [{priority}]"
            lines.append(line)

            # List associated review documents
            for doc in sub.get("application_docs", []):
                doc_type = doc.get("type", "")
                doc_url = doc.get("url", "")
                if doc_type and doc_url:
                    lines.append(f"  - {doc_type}: {doc_url}")

        content_text = "\n".join(lines)

        metadata = FDAMetadata(
            application_number=app_no or None,
            submission_type=submission_type or None,
            approval_date=approval_date or None,
            review_priority=review_priority or None,
            fda_endpoint="drugsfda.json",
        )

        return EvidenceItem.create(
            evidence_type=EvidenceType.FDA_APPROVAL,
            title=title,
            url=provenance.url,
            asset_slug=asset_slug,
            provenance=provenance,
            content_text=content_text,
            metadata=metadata,
        )

    def _pdf_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert a review-PDF wrapper to an ``EvidenceItem``."""
        app_no = raw_data.get("application_number", "")
        doc_type = raw_data.get("doc_type", "Review")
        doc_url = raw_data.get("doc_url", provenance.url)
        doc_date = raw_data.get("doc_date", "")
        sub_type = raw_data.get("submission_type", "")
        sub_num = raw_data.get("submission_number", "")
        review_priority = raw_data.get("review_priority", "")
        extracted_text = raw_data.get("extracted_text")
        nct_ids: list[str] = raw_data.get("extracted_nct_ids", [])

        title = f"FDA {doc_type}: {app_no} {sub_type}{sub_num}"
        if doc_date:
            title += f" ({doc_date})"

        # Build content text with extracted NCT IDs at the top
        content_parts: list[str] = []
        if nct_ids:
            content_parts.append(
                f"Referenced Clinical Trials: {', '.join(nct_ids)}"
            )
            content_parts.append("")
        if extracted_text:
            # Truncate very long PDFs to keep evidence manageable
            max_chars = 100_000
            if len(extracted_text) > max_chars:
                content_parts.append(extracted_text[:max_chars])
                content_parts.append(
                    f"\n[... truncated at {max_chars:,} characters]"
                )
            else:
                content_parts.append(extracted_text)

        content_text = "\n".join(content_parts) if content_parts else None

        metadata = FDAMetadata(
            application_number=app_no or None,
            submission_type=sub_type or None,
            approval_date=doc_date or None,
            review_priority=review_priority or None,
            fda_endpoint="drugsfda.json",
        )

        return EvidenceItem.create(
            evidence_type=EvidenceType.FDA_DOCUMENT,
            title=title,
            url=doc_url,
            asset_slug=asset_slug,
            provenance=provenance,
            content_text=content_text,
            metadata=metadata,
        )

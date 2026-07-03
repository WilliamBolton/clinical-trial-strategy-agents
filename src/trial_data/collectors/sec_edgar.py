"""SEC EDGAR collector for company filings.

Fetches filing metadata from the SEC EDGAR submissions API, downloads the
actual filing documents (10-K, 10-Q, 8-K), extracts clean text with
trafilatura, and stores both raw HTML and processed JSON with extracted NCT
IDs.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.evidence import (
    EvidenceItem,
    EvidenceType,
    SECFilingType,
    SECMetadata,
)
from trial_data.models.provenance import ContentHash, Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

SEC_API_BASE = "https://data.sec.gov"
SEC_EFTS_BASE = "https://efts.sec.gov/LATEST/search-index"

# Form types that contain clinical pipeline information
_PIPELINE_FORM_TYPES = {"10-K", "10-Q", "8-K", "20-F", "6-K"}

# Pattern for extracting NCT IDs from text
_NCT_RE = re.compile(r"NCT\d{8}")

# Maximum size for extracted text (500 KB)
_MAX_TEXT_BYTES = 500_000

console = Console()


def _strip_sec_envelope(html: str) -> str:
    """Strip SEC SGML <DOCUMENT> envelope to get the inner HTML."""
    # SEC filings wrap HTML in <DOCUMENT><TYPE>...<TEXT>..html..</TEXT>
    text_start = html.find("<TEXT>")
    if text_start != -1:
        html = html[text_start + len("<TEXT>"):]
    text_end = html.rfind("</TEXT>")
    if text_end != -1:
        html = html[:text_end]
    # Also strip <DOCUMENT> tags if still present
    html = re.sub(r"</?DOCUMENT>", "", html)
    html = re.sub(r"<TYPE>[^\n]*\n", "", html)
    html = re.sub(r"<SEQUENCE>[^\n]*\n", "", html)
    html = re.sub(r"<FILENAME>[^\n]*\n", "", html)
    html = re.sub(r"<DESCRIPTION>[^\n]*\n", "", html)
    return html.strip()


def _extract_text_from_html(html_bytes: bytes) -> str | None:
    """Extract clean text from HTML using trafilatura.

    Handles SEC SGML envelope format (``<DOCUMENT>...<TEXT>``).
    Returns ``None`` when trafilatura is not installed or extraction fails.
    """
    try:
        import trafilatura
    except ImportError:
        return None

    try:
        html = html_bytes.decode("utf-8", errors="replace")
        # Strip SEC SGML envelope if present
        if "<DOCUMENT>" in html or "<TEXT>" in html:
            html = _strip_sec_envelope(html)
        text = trafilatura.extract(html)
        return text
    except Exception:
        return None


def parse_filing_type(form_type: str) -> SECFilingType:
    """Parse SEC form type to enum."""
    form_map = {
        "10-K": SECFilingType.FORM_10K,
        "10-Q": SECFilingType.FORM_10Q,
        "8-K": SECFilingType.FORM_8K,
        "S-1": SECFilingType.FORM_S1,
        "20-F": SECFilingType.FORM_20F,
    }
    # Handle variations like "10-K/A"
    base_form = form_type.split("/")[0].strip()
    return form_map.get(base_form, SECFilingType.OTHER)


class SECEdgarCollector:
    """
    Collector for SEC EDGAR filings.

    Uses the free SEC data APIs:
    - Company search: data.sec.gov/submissions/
    - Full-text search: efts.sec.gov

    Rate limit: 10 requests/second max (we use 2/sec to be polite)

    Important: Must include a contact email in User-Agent per SEC guidelines.
    """

    def __init__(self, client: HttpClient | None = None, contact_email: str = ""):
        # SEC requires contact info in user agent
        user_agent = f"TrialTimelinesBot/1.0 ({contact_email or 'research'})"

        self.client = client or HttpClient(
            rate_limit=RateLimit.sec_edgar(),
            user_agent=user_agent,
        )
        self._owns_client = client is None

    def close(self) -> None:
        """Close the HTTP client if we own it."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> SECEdgarCollector:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def lookup_cik(self, ticker: str) -> str | None:
        """
        Look up CIK from ticker symbol using SEC's company tickers file.

        Returns 10-digit zero-padded CIK or None.
        """
        url = "https://www.sec.gov/files/company_tickers.json"

        try:
            data, _ = self.client.fetch_json(url)
            ticker_upper = ticker.upper()
            for entry in data.values():
                if str(entry.get("ticker", "")).upper() == ticker_upper:
                    return str(entry["cik_str"]).zfill(10)
        except Exception as e:
            console.print(f"[yellow]Warning: Failed to lookup CIK for {ticker}: {e}[/yellow]")

        return None

    def lookup_by_company_name(self, company_name: str) -> dict[str, Any] | None:
        """
        Search SEC company_tickers.json by company name.

        Case-insensitive substring match, preferring exact matches.
        Returns {"ticker": str, "cik": str, "title": str} or None.
        """
        url = "https://www.sec.gov/files/company_tickers.json"

        try:
            data, _ = self.client.fetch_json(url)
            name_lower = company_name.lower()

            exact_matches = []
            substring_matches = []

            for entry in data.values():
                title = str(entry.get("title", ""))
                title_lower = title.lower()
                if title_lower == name_lower:
                    exact_matches.append(entry)
                elif name_lower in title_lower:
                    substring_matches.append(entry)

            best = None
            if exact_matches:
                best = exact_matches[0]
            elif substring_matches:
                best = substring_matches[0]

            if best:
                return {
                    "ticker": str(best.get("ticker", "")),
                    "cik": str(best["cik_str"]).zfill(10),
                    "title": str(best.get("title", "")),
                }
        except Exception as e:
            console.print(
                f"[yellow]Warning: Failed to lookup company '{company_name}': {e}[/yellow]"
            )

        return None

    def get_company_filings(
        self,
        cik: str,
        form_types: list[str] | None = None,
        max_results: int = 50,
    ) -> Iterator[tuple[dict[str, Any], Provenance]]:
        """
        Get recent filings for a company.

        Yields (filing_data, provenance) tuples.
        """
        # Normalize CIK
        cik = cik.lstrip("0").zfill(10)

        url = f"{SEC_API_BASE}/submissions/CIK{cik}.json"

        try:
            data, provenance = self.client.fetch_json(url)
        except Exception as e:
            console.print(f"[yellow]Warning: Failed to fetch filings for CIK {cik}: {e}[/yellow]")
            return

        company_name = data.get("name", "")
        filings = data.get("filings", {}).get("recent", {})

        form_types_set = set(form_types) if form_types else {"10-K", "10-Q", "8-K"}

        # Iterate through filings
        accession_numbers = filings.get("accessionNumber", [])
        forms = filings.get("form", [])
        filing_dates = filings.get("filingDate", [])
        primary_docs = filings.get("primaryDocument", [])

        count = 0
        for accession, form, filed_date, primary_doc in zip(
            accession_numbers, forms, filing_dates, primary_docs
        ):
            if count >= max_results:
                break

            if form not in form_types_set:
                continue

            filing_data = {
                "cik": cik,
                "company_name": company_name,
                "accession_number": accession,
                "form_type": form,
                "filing_date": filed_date,
                "primary_document": primary_doc,
                "filing_url": (
                    f"https://www.sec.gov/Archives/edgar/data/"
                    f"{cik.lstrip('0')}/{accession.replace('-', '')}"
                    f"/{primary_doc}"
                ),
            }

            yield filing_data, provenance
            count += 1

    def search_filings(
        self,
        query: str,
        form_types: list[str] | None = None,
        max_results: int = 50,
    ) -> Iterator[tuple[dict[str, Any], Provenance]]:
        """
        Full-text search across SEC filings.

        Uses the EFTS (Electronic Filing Text Search) API.
        """
        url = f"{SEC_EFTS_BASE}"

        forms = form_types or ["10-K", "10-Q", "8-K"]
        " OR ".join(f'formType:"{f}"' for f in forms)

        params = {
            "q": query,
            "dateRange": "custom",
            "startdt": "2010-01-01",
            "enddt": datetime.now().strftime("%Y-%m-%d"),
            "forms": ",".join(forms),
        }

        try:
            data, provenance = self.client.fetch_json(url, params=params)
        except Exception as e:
            console.print(f"[yellow]Warning: SEC search failed: {e}[/yellow]")
            return

        hits = data.get("hits", {}).get("hits", [])

        for hit in hits[:max_results]:
            source = hit.get("_source", {})
            hit_cik = (
                source.get("ciks", [""])[0]
                if source.get("ciks") else ""
            )
            adsh = source.get("adsh", "")
            file_desc = source.get("file_description", "")

            # Construct filing URL from accession + document ID
            doc_id = hit.get("_id", "")
            # _id format: "adsh:filename.htm"
            filename = doc_id.split(":")[-1] if ":" in doc_id else ""
            if hit_cik and adsh and filename:
                filing_url = (
                    f"https://www.sec.gov/Archives/edgar/data/"
                    f"{hit_cik.lstrip('0')}/"
                    f"{adsh.replace('-', '')}/{filename}"
                )
            else:
                filing_url = ""

            filing_data = {
                "cik": hit_cik,
                "company_name": (
                    source.get("display_names", [""])[0]
                    if source.get("display_names") else ""
                ),
                "accession_number": adsh,
                "form_type": source.get("form", ""),
                "filing_date": source.get("file_date", ""),
                "primary_document": filename,
                "filing_url": filing_url,
                "file_description": file_desc,
            }
            yield filing_data, provenance

    def collect_for_asset(
        self,
        asset: Asset,
        max_per_company: int = 50,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """
        Collect SEC filings for an asset.

        Downloads filing metadata AND the actual filing documents for 10-K,
        10-Q, and 8-K filings.  For each qualifying filing, yields up to
        three ``RawFetch`` objects:

        1. ``source_type="sec_edgar"`` — filing metadata JSON (always)
        2. ``source_type="sec_edgar_filing"`` — raw HTML of the filing document
        3. ``source_type="sec_edgar"`` — enriched metadata with extracted text
           and NCT IDs from the filing

        Parameters
        ----------
        asset:
            The asset configuration.
        max_per_company:
            Legacy parameter; prefer ``max_per_query``.
        **kwargs:
            Accepts ``max_per_query`` to cap the number of filings downloaded.
            Accepts ``known_urls`` dict mapping URL to content hash for
            skipping previously downloaded content.
        """
        max_per_query: int | None = kwargs.get("max_per_query")
        known_urls: dict[str, str] = kwargs.get("known_urls", {})

        # Get CIK from asset or look up from ticker
        cik = asset.sponsor.cik
        if not cik and asset.sponsor.ticker:
            console.print(f"[dim]Looking up CIK for {asset.sponsor.ticker}...[/dim]")
            cik = self.lookup_cik(asset.sponsor.ticker)

        if not cik:
            console.print(
                f"[yellow]Warning: No CIK found for {asset.sponsor.name}. "
                "Skipping SEC filings.[/yellow]"
            )
            return

        # Use full-text search to find only filings mentioning the drug
        # This avoids downloading hundreds of irrelevant filings
        console.print(
            f"[dim]Searching SEC filings mentioning "
            f"{asset.name}...[/dim]"
        )

        seen_accessions: set[str] = set()
        limit = max_per_query if max_per_query is not None else 200

        download_count = 0

        # Search for each drug name to get relevant filings only
        all_filing_data: list[tuple[dict, Provenance]] = []
        for name in asset.get_all_names():
            for filing_data, provenance in self.search_filings(
                query=f'"{name}"',
                form_types=["10-K", "10-Q", "8-K", "20-F", "6-K"],
                max_results=limit,
            ):
                # Filter to our company's CIK
                filing_cik = filing_data.get("cik", "").lstrip("0")
                our_cik = cik.lstrip("0")
                if filing_cik != our_cik:
                    continue
                acc = filing_data.get("accession_number", "")
                if acc not in seen_accessions:
                    seen_accessions.add(acc)
                    all_filing_data.append((filing_data, provenance))

        console.print(
            f"[dim]  Found {len(all_filing_data)} relevant filings[/dim]"
        )

        downloaded_accessions: set[str] = set()
        for filing_data, provenance in all_filing_data:
            accession = filing_data.get("accession_number", "")
            if accession in downloaded_accessions:
                continue
            downloaded_accessions.add(accession)

            # 1. Always yield the metadata JSON
            content = json.dumps(filing_data).encode("utf-8")
            yield RawFetch(
                provenance=provenance,
                content=content,
                source_type="sec_edgar",
            )

            # 2. Download actual filing document for pipeline-relevant forms
            form_type = filing_data.get("form_type", "")
            base_form = form_type.split("/")[0].strip()
            filing_url = filing_data.get("filing_url", "")

            if base_form in _PIPELINE_FORM_TYPES and filing_url:
                if filing_url not in known_urls:
                    yield from self._download_filing(
                        filing_data, filing_url,
                    )
                download_count += 1

    def _download_filing(
        self,
        filing_data: dict[str, Any],
        filing_url: str,
    ) -> Iterator[RawFetch]:
        """Download a single filing document and yield raw + processed fetches.

        Yields up to two ``RawFetch`` objects:
        1. ``sec_edgar_filing`` — raw HTML bytes
        2. ``sec_edgar`` — enriched metadata JSON with extracted text + NCT IDs
        """
        accession = filing_data.get("accession_number", "")
        form_type = filing_data.get("form_type", "")

        console.print(f"[dim]Downloading {form_type} filing {accession}: {filing_url}[/dim]")

        # Polite delay — SEC rate-limits aggressively
        time.sleep(5)

        html_bytes: bytes | None = None
        html_provenance = None

        for attempt in range(5):
            try:
                html_bytes, html_provenance = self.client.fetch(filing_url)
            except Exception as e:
                console.print(
                    f"[yellow]Warning: Failed to download "
                    f"filing {accession}: {e}[/yellow]"
                )
                return

            if html_provenance.http_status == 503:
                wait = 10 * (attempt + 1)
                console.print(
                    f"[yellow]SEC rate limited (503), "
                    f"waiting {wait}s...[/yellow]"
                )
                time.sleep(wait)
                continue
            break

        if (
            html_bytes is None
            or html_provenance is None
            or html_provenance.http_status != 200
            or len(html_bytes) < 512
        ):
            status = html_provenance.http_status if html_provenance else "?"
            size = len(html_bytes) if html_bytes else 0
            console.print(
                f"[yellow]Skipping filing {accession}: "
                f"HTTP {status}, {size} bytes[/yellow]"
            )
            return

        # 1. Yield raw HTML (content-addressed)
        html_content_hash = ContentHash.from_bytes(html_bytes)
        html_prov = Provenance(
            url=filing_url,
            fetched_at=html_provenance.fetched_at,
            content_hash=html_content_hash,
            http_status=html_provenance.http_status,
            content_type=html_provenance.content_type,
        )
        yield RawFetch(
            provenance=html_prov,
            content=html_bytes,
            source_type="sec_edgar_filing",
        )

        # 2. Extract text and build enriched metadata
        extracted_text = _extract_text_from_html(html_bytes)

        # Find NCT IDs in extracted text
        nct_ids: list[str] = []
        if extracted_text:
            nct_ids = sorted(set(_NCT_RE.findall(extracted_text)))
            # Cap extracted text at 500 KB
            if len(extracted_text.encode("utf-8")) > _MAX_TEXT_BYTES:
                # Truncate to approximate byte limit (cut at char boundary)
                extracted_text = extracted_text[:_MAX_TEXT_BYTES]

        enriched = {
            **filing_data,
            "_sec_edgar_kind": "filing_with_text",
            "extracted_text": extracted_text,
            "extracted_nct_ids": nct_ids,
            "raw_filing_hash": str(html_content_hash),
        }
        enriched_content = json.dumps(enriched).encode("utf-8")

        if nct_ids:
            console.print(
                f"[green]Found {len(nct_ids)} NCT ID(s) in "
                f"{form_type} {accession}: "
                f"{', '.join(nct_ids[:5])}"
                f"{'...' if len(nct_ids) > 5 else ''}[/green]"
            )

        yield RawFetch(
            provenance=html_provenance,
            content=enriched_content,
            source_type="sec_edgar",
        )

    def raw_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert raw filing data to EvidenceItem.

        Handles both plain metadata and enriched filing-with-text payloads.
        When ``extracted_text`` is present the text is included as
        ``content_text`` so downstream extractors can find trial references.
        """
        filing_type = parse_filing_type(raw_data.get("form_type", ""))
        filing_date_str = raw_data.get("filing_date", "")

        try:
            filed_date = datetime.strptime(filing_date_str, "%Y-%m-%d")
        except (ValueError, TypeError):
            filed_date = datetime.utcnow()

        metadata = SECMetadata(
            filing_type=filing_type,
            accession_number=raw_data.get("accession_number", ""),
            filed_date=filed_date,
            cik=raw_data.get("cik", ""),
            company_name=raw_data.get("company_name", ""),
        )

        # Build content_text from extracted filing text when available
        content_text: str | None = None
        extracted_text = raw_data.get("extracted_text")
        nct_ids: list[str] = raw_data.get("extracted_nct_ids", [])

        if extracted_text or nct_ids:
            parts: list[str] = []
            if nct_ids:
                parts.append(f"Referenced Clinical Trials: {', '.join(nct_ids)}")
                parts.append("")
            if extracted_text:
                # Truncate for evidence storage
                max_chars = 200_000
                if len(extracted_text) > max_chars:
                    parts.append(extracted_text[:max_chars])
                    parts.append(f"\n[... truncated at {max_chars:,} characters]")
                else:
                    parts.append(extracted_text)
            content_text = "\n".join(parts)

        return EvidenceItem.create(
            evidence_type=EvidenceType.SEC_FILING,
            title=(
                f"{raw_data.get('company_name', '')} "
                f"{raw_data.get('form_type', '')} ({filing_date_str})"
            ),
            url=raw_data.get("filing_url", ""),
            asset_slug=asset_slug,
            provenance=provenance,
            content_text=content_text,
            metadata=metadata,
        )

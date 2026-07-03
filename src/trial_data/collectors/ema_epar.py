"""EMA EPAR (European Public Assessment Report) collector for assessment reports."""

import io
import json
import re
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.evidence import (
    EMAMetadata,
    EvidenceItem,
    EvidenceType,
)
from trial_data.models.provenance import ContentHash, Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

# EMA product page base URL
EMA_EPAR_BASE = "https://www.ema.europa.eu/en/medicines/human/EPAR"

# Regex for NCT IDs in text
NCT_ID_PATTERN = re.compile(r"NCT\d{8}")

console = Console()


def _extract_text_from_pdf(pdf_bytes: bytes) -> str | None:
    """
    Extract text from PDF bytes using pdfplumber.

    Returns None if pdfplumber is not installed or extraction fails.
    """
    try:
        import pdfplumber  # noqa: F811
    except ImportError:
        console.print(
            "[yellow]Warning: pdfplumber not installed — "
            "skipping PDF text extraction. Install with: "
            "uv pip install pdfplumber[/yellow]"
        )
        return None

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            pages_text = []
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)
            return "\n\n".join(pages_text) if pages_text else None
    except Exception as e:
        console.print(f"[yellow]Warning: PDF text extraction failed: {e}[/yellow]")
        return None


def _extract_nct_ids(text: str) -> list[str]:
    """Extract unique NCT IDs from text."""
    return sorted(set(NCT_ID_PATTERN.findall(text)))


# Date patterns for EMA EPAR documents
_DATE_DD_MONTH_YYYY = re.compile(
    r"\b(\d{1,2})\s+"
    r"(January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+"
    r"(20\d{2})\b",
    re.IGNORECASE,
)
_DATE_MONTH_YYYY = re.compile(
    r"\b(January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+"
    r"(20\d{2})\b",
    re.IGNORECASE,
)
_DATE_ISO = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")

# Procedure type keywords found in EPAR text
_PROCEDURE_TYPE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"extension of indication", re.IGNORECASE), "extension_of_indication"),
    (re.compile(r"initial (marketing )?authoris", re.IGNORECASE), "initial_assessment"),
    (re.compile(r"type II variation", re.IGNORECASE), "type_ii_variation"),
    (re.compile(r"type I[BbAa]? variation", re.IGNORECASE), "type_i_variation"),
    (re.compile(r"renewal", re.IGNORECASE), "renewal"),
    (re.compile(r"referral", re.IGNORECASE), "referral"),
    (re.compile(r"variation", re.IGNORECASE), "variation"),
]


def _extract_date_from_text(text: str) -> str | None:
    """Extract the most relevant date from EMA EPAR text.

    Searches the first ~3000 characters for date patterns commonly found
    in EPAR assessment reports (CHMP opinion date, procedure dates, etc.).
    Returns an ISO date string (YYYY-MM-DD) or None.
    """
    # Only search the first ~3000 chars (header area)
    header = text[:3000]

    # 1. Look for "Date of CHMP opinion: dd Month yyyy" style
    chmp_match = re.search(
        r"(?:date of|CHMP|opinion|adopted)[:\s]*?"
        r"(\d{1,2})\s+"
        r"(January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+"
        r"(20\d{2})",
        header,
        re.IGNORECASE,
    )
    if chmp_match:
        try:
            dt = datetime.strptime(
                f"{chmp_match.group(1)} {chmp_match.group(2)} {chmp_match.group(3)}",
                "%d %B %Y",
            )
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    # 2. ISO date
    iso_match = _DATE_ISO.search(header)
    if iso_match:
        return iso_match.group(1)

    # 3. dd Month yyyy anywhere in header
    dd_match = _DATE_DD_MONTH_YYYY.search(header)
    if dd_match:
        try:
            dt = datetime.strptime(
                f"{dd_match.group(1)} {dd_match.group(2)} {dd_match.group(3)}",
                "%d %B %Y",
            )
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    # 4. Month yyyy (less precise, use 1st of month)
    month_match = _DATE_MONTH_YYYY.search(header)
    if month_match:
        try:
            dt = datetime.strptime(
                f"1 {month_match.group(1)} {month_match.group(2)}",
                "%d %B %Y",
            )
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    return None


def _extract_procedure_type(text: str) -> str | None:
    """Extract the procedure type from EPAR text."""
    header = text[:5000]
    for pattern, label in _PROCEDURE_TYPE_PATTERNS:
        if pattern.search(header):
            return label
    return None


def _extract_title_from_url(pdf_url: str, product_slug: str) -> str | None:
    """Extract a descriptive title from the EMA PDF URL.

    EMA URLs often contain descriptive filenames like:
    ``tagrisso-h-c-4124-ii-0019-epar-assessment-report-variation_en.pdf``
    """
    # Get the filename from the URL
    filename = pdf_url.rsplit("/", 1)[-1] if "/" in pdf_url else ""
    if not filename:
        return None

    # Remove file extension and language suffix
    name = re.sub(r"_en\.pdf$", "", filename, flags=re.IGNORECASE)
    name = re.sub(r"\.pdf$", "", name, flags=re.IGNORECASE)

    # Remove product slug prefix (e.g. "tagrisso-")
    if product_slug:
        slug_prefix = product_slug.lower().replace(" ", "-") + "-"
        if name.lower().startswith(slug_prefix):
            name = name[len(slug_prefix) :]

    # Extract procedure number if present (e.g. "ii-0019")
    proc_match = re.search(
        r"(ii|x|r|ws|p|t)-(\d{4})",
        name,
        re.IGNORECASE,
    )
    proc_label = ""
    if proc_match:
        proc_label = f" ({proc_match.group(1).upper()}/{proc_match.group(2)})"

    # Clean up the descriptive part
    # Remove h-c-NNNN pattern
    name = re.sub(r"h-c-\d+[-]?", "", name, flags=re.IGNORECASE)
    # Remove procedure number from name (we use it in the suffix)
    name = re.sub(
        r"(ii|x|r|ws|p|t)-\d{4}[-]?",
        "",
        name,
        flags=re.IGNORECASE,
    )
    # Convert hyphens to spaces and title-case
    name = name.replace("-", " ").strip()
    # Collapse multiple spaces
    name = re.sub(r"\s+", " ", name).strip()

    if not name:
        return None

    title = f"EPAR {name.title()}{proc_label}"
    return title


def _extract_title_from_text(text: str) -> str | None:
    """Extract a title from the first lines of extracted EPAR text.

    Looks for patterns like "Assessment report", "Variation report",
    "Public assessment report", "CHMP opinion" etc.
    """
    # Scan the first ~2000 characters
    header = text[:2000]
    lines = header.split("\n")

    title_patterns = [
        re.compile(r"(Assessment\s+report)", re.IGNORECASE),
        re.compile(r"(Public\s+assessment\s+report)", re.IGNORECASE),
        re.compile(r"(Variation\s+report)", re.IGNORECASE),
        re.compile(r"(Summary\s+of\s+opinion)", re.IGNORECASE),
        re.compile(r"(CHMP\s+opinion)", re.IGNORECASE),
        re.compile(r"(Scientific\s+discussion)", re.IGNORECASE),
        re.compile(r"(Procedural\s+steps\s+taken)", re.IGNORECASE),
        re.compile(r"(Withdrawal\s+assessment\s+report)", re.IGNORECASE),
    ]

    for line in lines[:30]:
        line_stripped = line.strip()
        if not line_stripped or len(line_stripped) < 5:
            continue
        for pattern in title_patterns:
            m = pattern.search(line_stripped)
            if m:
                return m.group(1).strip()

    return None


class EMAEPARCollector:
    """
    Collector for EMA EPAR (European Public Assessment Report) assessment documents.

    Uses the existing EMA static catalogue to locate the product, then fetches
    the EPAR product page to find links to assessment report PDFs.  Falls back
    to the predictable EPAR URL pattern when catalogue data is unavailable.

    Rate limit: conservative — EMA does not document rate limits.
    """

    def __init__(self, client: HttpClient | None = None):
        self.client = client or HttpClient(
            rate_limit=RateLimit.ema(),
            user_agent="TrialTimelinesBot/1.0 (research; clinical-trial-timeline-builder)",
            timeout=60.0,  # PDFs can be large
        )
        self._owns_client = client is None

    def close(self) -> None:
        """Close the HTTP client if we own it."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "EMAEPARCollector":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _build_product_slug(self, name: str) -> str:
        """Build an EMA product slug from a medicine name."""
        return name.lower().strip().replace(" ", "-")

    def _find_pdf_links(self, html: str, base_url: str) -> list[dict[str, str]]:
        """
        Extract English assessment report PDF links from an EMA product page.

        Filters to English-only documents and assessment-related content
        (not product info translations, authorized presentations, etc.)
        """
        pdf_pattern = re.compile(
            r'href="([^"]*\.pdf[^"]*)"[^>]*>([^<]*)',
            re.IGNORECASE,
        )
        # Keywords that indicate assessment/scientific documents
        include_keywords = {
            "assessment-report",
            "scientific-discussion",
            "procedural-steps",
            "summary-opinion",
            "public-assessment-report",
            "variation-report",
            "extension-of-indication",
        }
        # Keywords to exclude (translations, product info, etc.)
        exclude_keywords = {
            "product-information",
            "authorised-presentations",
            "medicine-overview",
            "annex",
            "anx",
        }

        links: list[dict[str, str]] = []
        seen_urls: set[str] = set()

        for match in pdf_pattern.finditer(html):
            url = match.group(1)
            label = match.group(2).strip()

            # Resolve relative URLs
            if url.startswith("/"):
                url = f"https://www.ema.europa.eu{url}"
            elif not url.startswith("http"):
                url = f"{base_url}/{url}"

            if url in seen_urls:
                continue

            url_lower = url.lower()

            # Only English documents
            if "/en/" not in url_lower and "_en." not in url_lower:
                continue

            # Exclude non-assessment documents
            if any(kw in url_lower for kw in exclude_keywords):
                continue

            # Must match an assessment keyword
            combined = f"{url_lower} {label.lower()}"
            if any(kw in combined for kw in include_keywords):
                seen_urls.add(url)
                links.append({"url": url, "label": label or "Assessment Report"})

        return links

    def _fetch_epar_page(self, product_slug: str) -> tuple[str, Provenance] | None:
        """Fetch the EMA EPAR product page HTML."""
        url = f"{EMA_EPAR_BASE}/{product_slug}"
        try:
            content, provenance = self.client.fetch(url)
            if provenance.http_status != 200:
                console.print(
                    f"[yellow]EPAR page returned {provenance.http_status} "
                    f"for {product_slug}[/yellow]"
                )
                return None
            return content.decode("utf-8", errors="replace"), provenance
        except Exception as e:
            console.print(
                f"[yellow]Warning: EPAR page fetch failed for {product_slug}: {e}[/yellow]"
            )
            return None

    def _fetch_pdf(self, url: str) -> tuple[bytes, Provenance] | None:
        """Fetch a PDF document with retry on 429."""
        import time

        for attempt in range(3):
            try:
                content, provenance = self.client.fetch(url)
                if provenance.http_status == 429:
                    wait = 5 * (attempt + 1)
                    console.print(f"[yellow]Rate limited by EMA, waiting {wait}s...[/yellow]")
                    time.sleep(wait)
                    continue
                if provenance.http_status != 200:
                    console.print(f"[yellow]PDF returned {provenance.http_status}: {url}[/yellow]")
                    return None
                # Be polite — pause between downloads
                time.sleep(2)
                return content, provenance
            except Exception as e:
                console.print(f"[yellow]Warning: PDF download failed: {e}[/yellow]")
                return None
        console.print(f"[yellow]Gave up on {url} after 3 retries[/yellow]")
        return None

    def collect_for_asset(
        self,
        asset: Asset,
        max_documents: int = 10,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """
        Collect EMA EPAR assessment reports for an asset.

        Strategy:
        1. Build candidate product slugs from asset names/synonyms.
        2. For each slug, fetch the EPAR page and extract PDF links.
        3. Download assessment report PDFs.
        4. Extract text if pdfplumber is available, otherwise store raw PDF.
        5. Find NCT IDs in extracted text.

        Yields RawFetch objects — one per downloaded document.

        **kwargs accepts ``known_urls`` dict mapping URL to content hash for
        skipping previously downloaded content.
        """
        known_urls: dict[str, str] = kwargs.get("known_urls", {})
        seen_urls: set[str] = set()
        doc_count = 0

        # Try each name as a product slug
        candidate_slugs = []
        for name in asset.get_all_names():
            slug = self._build_product_slug(name)
            if slug not in candidate_slugs:
                candidate_slugs.append(slug)

        for slug in candidate_slugs:
            console.print(f"[dim]Checking EMA EPAR page: {slug}[/dim]")

            result = self._fetch_epar_page(slug)
            if result is None:
                continue

            html, page_provenance = result

            # Extract PDF links from the EPAR page
            pdf_links = self._find_pdf_links(html, f"{EMA_EPAR_BASE}/{slug}")
            if not pdf_links:
                console.print(f"[dim]No assessment report PDFs found on EPAR page for {slug}[/dim]")
                continue

            console.print(f"[dim]Found {len(pdf_links)} PDF link(s) on EPAR page for {slug}[/dim]")

            for link in pdf_links:
                if doc_count >= max_documents:
                    break
                pdf_url = link["url"]
                if pdf_url in seen_urls:
                    continue
                seen_urls.add(pdf_url)

                if pdf_url in known_urls:
                    doc_count += 1
                    continue

                console.print(f"[dim]Downloading: {link['label']}[/dim]")
                pdf_result = self._fetch_pdf(pdf_url)
                if pdf_result is None:
                    continue

                pdf_bytes, pdf_prov = pdf_result

                # 1. Store raw PDF bytes (immutable)
                raw_pdf_prov = Provenance(
                    url=pdf_url,
                    fetched_at=pdf_prov.fetched_at,
                    content_hash=ContentHash.from_bytes(pdf_bytes),
                    http_status=pdf_prov.http_status,
                    content_type="application/pdf",
                )
                yield RawFetch(
                    provenance=raw_pdf_prov,
                    content=pdf_bytes,
                    source_type="ema_epar_pdf",
                )

                # 2. Store processed JSON with extracted text
                extracted_text = _extract_text_from_pdf(pdf_bytes)
                nct_ids = _extract_nct_ids(extracted_text) if extracted_text else []

                # Extract date and title from PDF text
                doc_date = None
                doc_title_from_text = None
                procedure_type = None
                if extracted_text:
                    doc_date = _extract_date_from_text(extracted_text)
                    doc_title_from_text = _extract_title_from_text(
                        extracted_text,
                    )
                    procedure_type = _extract_procedure_type(extracted_text)

                # Also try URL-based title
                doc_title_from_url = _extract_title_from_url(
                    pdf_url,
                    slug,
                )

                record = {
                    "document_type": "epar_assessment_report",
                    "product_slug": slug,
                    "pdf_url": pdf_url,
                    "label": link["label"],
                    "text_extracted": extracted_text is not None,
                    "nct_ids_found": nct_ids,
                    "text_length": len(extracted_text) if extracted_text else 0,
                    "raw_pdf_hash": str(raw_pdf_prov.content_hash),
                    "doc_date": doc_date,
                    "doc_title_from_text": doc_title_from_text,
                    "doc_title_from_url": doc_title_from_url,
                    "procedure_type": procedure_type,
                }

                if extracted_text:
                    record["extracted_text"] = extracted_text[:500_000]

                content = json.dumps(record).encode("utf-8")

                doc_provenance = Provenance(
                    url=pdf_url,
                    fetched_at=pdf_prov.fetched_at,
                    content_hash=ContentHash.from_bytes(content),
                    http_status=pdf_prov.http_status,
                    content_type="application/json",
                )

                yield RawFetch(
                    provenance=doc_provenance,
                    content=content,
                    source_type="ema_epar",
                )
                doc_count += 1

            if doc_count >= max_documents:
                break

    def raw_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert raw EPAR data to EvidenceItem."""
        label = raw_data.get("label", "EMA Assessment Report")
        product_slug = raw_data.get("product_slug", "")
        pdf_url = raw_data.get("pdf_url", provenance.url)
        nct_ids = raw_data.get("nct_ids_found", [])
        extracted_text = raw_data.get("extracted_text")
        doc_date = raw_data.get("doc_date")
        doc_title_from_text = raw_data.get("doc_title_from_text")
        doc_title_from_url = raw_data.get("doc_title_from_url")
        procedure_type = raw_data.get("procedure_type")

        # Build the best possible title:
        # 1. Prefer text-extracted title (most descriptive)
        # 2. Fall back to URL-derived title
        # 3. Last resort: use the link label (often just "View")
        if doc_title_from_text and doc_title_from_text.lower() != "view":
            base_title = doc_title_from_text
        elif doc_title_from_url:
            base_title = doc_title_from_url
        elif label and label.lower() != "view":
            base_title = label
        else:
            base_title = "Assessment Report"

        if product_slug:
            title = f"EMA EPAR ({product_slug}): {base_title}"
        else:
            title = f"EMA EPAR: {base_title}"

        # If we extracted a date from text, try to also extract from
        # existing record if not already present
        if not doc_date and extracted_text:
            doc_date = _extract_date_from_text(extracted_text)

        # Build abstract from first ~1000 chars of extracted text
        abstract = None
        if extracted_text:
            abstract = extracted_text[:1000]

        # Include NCT IDs in content text for downstream matching
        content_parts = []
        if nct_ids:
            content_parts.append(f"Referenced NCT IDs: {', '.join(nct_ids)}")
        if extracted_text:
            content_parts.append(extracted_text)
        content_text = "\n\n".join(content_parts) if content_parts else None

        metadata = EMAMetadata(
            product_number=None,
            active_substance=None,
            authorization_date=doc_date,
            condition=None,
            therapeutic_area=procedure_type,
        )

        return EvidenceItem.create(
            evidence_type=EvidenceType.EMA_DOCUMENT,
            title=title,
            url=pdf_url,
            asset_slug=asset_slug,
            provenance=provenance,
            content_text=content_text,
            abstract=abstract,
            metadata=metadata,
        )

"""DailyMed collector for drug label (SPL) data."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any
from xml.etree import ElementTree

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.evidence import (
    DrugLabelMetadata,
    EvidenceItem,
    EvidenceType,
)
from trial_data.models.provenance import ContentHash, Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

DAILYMED_API_BASE = "https://dailymed.nlm.nih.gov/dailymed/services/v2"

# SPL XML sections we want to extract (by title keyword, case-insensitive)
_KEY_SECTION_TITLES = [
    "indications and usage",
    "clinical studies",
    "dosage and administration",
    "clinical pharmacology",
    "warnings and precautions",
    "adverse reactions",
]

console = Console()


def _extract_spl_sections(xml_bytes: bytes) -> dict[str, str]:
    """Extract narrative text from key sections of an SPL XML document.

    Returns a dict mapping section title -> extracted text.
    """
    sections: dict[str, str] = {}

    try:
        root = ElementTree.fromstring(xml_bytes)  # noqa: S314
    except ElementTree.ParseError:
        return sections

    # SPL uses the HL7 namespace
    ns = {"hl7": "urn:hl7-org:v3"}

    # Walk all <component>/<section> elements looking for matching titles
    for section in root.iter("{urn:hl7-org:v3}section"):
        # Try <title> element first
        title_el = section.find("hl7:title", ns)
        if title_el is None:
            continue

        title_text = _get_element_text(title_el).strip()
        if not title_text:
            continue

        title_lower = title_text.lower()
        matched = any(key in title_lower for key in _KEY_SECTION_TITLES)
        if not matched:
            continue

        # Collect all text from <text> sub-element (narrative block)
        text_el = section.find("hl7:text", ns)
        if text_el is None:
            continue

        narrative = _get_element_text(text_el).strip()
        if narrative:
            sections[title_text] = narrative

    return sections


def _get_element_text(element: ElementTree.Element) -> str:
    """Recursively extract all text from an XML element, stripping tags."""
    parts: list[str] = []
    if element.text:
        parts.append(element.text)
    for child in element:
        parts.append(_get_element_text(child))
        if child.tail:
            parts.append(child.tail)
    return " ".join(parts)


def _collapse_whitespace(text: str) -> str:
    """Collapse runs of whitespace into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


class DailyMedCollector:
    """
    Collector for DailyMed SPL (Structured Product Labeling) data.

    DailyMed provides drug labeling information from the FDA.
    API docs: https://dailymed.nlm.nih.gov/dailymed/app-support-web-services.cfm

    Rate limit: Conservative (~30/minute), not officially documented.
    """

    def __init__(self, client: HttpClient | None = None):
        self.client = client or HttpClient(
            rate_limit=RateLimit.dailymed(),
            user_agent=(
                "TrialTimelinesBot/1.0 (research; clinical-trial-timeline-builder)"
            ),
        )
        self._owns_client = client is None

    def close(self) -> None:
        """Close the HTTP client if we own it."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> DailyMedCollector:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def search_spls(
        self,
        drug_name: str,
        page_size: int = 100,
    ) -> Iterator[tuple[dict[str, Any], Provenance]]:
        """
        Search DailyMed SPLs by drug name.

        The /spls.json endpoint returns a list of SPL entries with fields:
        - setid: unique identifier for the label set
        - spl_version: version number
        - title: label title (typically includes drug name and dosage form)
        - published_date: when the label was published

        Yields (spl_data, provenance) tuples.
        """
        url = f"{DAILYMED_API_BASE}/spls.json"
        params: dict[str, Any] = {
            "drug_name": drug_name,
            "pagesize": page_size,
        }

        try:
            data, provenance = self.client.fetch_json(url, params=params)
        except Exception as e:
            console.print(
                f"[yellow]Warning: DailyMed search failed for "
                f"'{drug_name}': {e}[/yellow]"
            )
            return

        # Response structure: {"data": [...], "metadata": {"total_elements": N}}
        results = data.get("data", [])
        if not results:
            return

        for spl in results:
            yield spl, provenance

    def _fetch_spl_xml(
        self,
        set_id: str,
    ) -> tuple[bytes, Provenance] | None:
        """Download the full SPL XML document for a given set ID.

        Returns ``(xml_bytes, provenance)`` or ``None`` on failure.
        """
        url = f"{DAILYMED_API_BASE}/spls/{set_id}.xml"
        try:
            xml_bytes, provenance = self.client.fetch(url)
            return xml_bytes, provenance
        except Exception as e:
            console.print(
                f"[yellow]Warning: Failed to fetch SPL XML for "
                f"{set_id}: {e}[/yellow]"
            )
            return None

    def collect_for_asset(
        self,
        asset: Asset,
        max_per_query: int = 100,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """
        Collect DailyMed SPL entries for an asset.

        For each SPL entry found via the search API, this method also fetches
        the full SPL XML document and extracts text from key sections
        (INDICATIONS AND USAGE, CLINICAL STUDIES, DOSAGE AND ADMINISTRATION).

        Yields two RawFetch objects per SPL:
        1. Raw XML with source_type="dailymed_xml" (full document preservation)
        2. Processed JSON with source_type="dailymed" including metadata +
           extracted_text from key sections

        **kwargs accepts ``known_urls`` dict mapping URL to content hash for
        skipping previously downloaded content.
        """
        known_urls: dict[str, str] = kwargs.get("known_urls", {})
        seen_set_ids: set[str] = set()

        for name in asset.get_all_names():
            console.print(f"[dim]Searching DailyMed: {name}[/dim]")

            for spl, provenance in self.search_spls(
                drug_name=name,
                page_size=min(max_per_query, 100),
            ):
                set_id = spl.get("setid", "")
                if not set_id or set_id in seen_set_ids:
                    continue
                seen_set_ids.add(set_id)

                # Check if we already have the SPL XML
                spl_xml_url = f"{DAILYMED_API_BASE}/spls/{set_id}.xml"
                if spl_xml_url in known_urls:
                    continue

                # 1. Fetch full SPL XML
                xml_result = self._fetch_spl_xml(set_id)
                extracted_text: str | None = None

                if xml_result is not None:
                    xml_bytes, xml_provenance = xml_result

                    # Yield raw XML (immutable, full document)
                    xml_prov = Provenance(
                        url=xml_provenance.url,
                        fetched_at=xml_provenance.fetched_at,
                        content_hash=ContentHash.from_bytes(xml_bytes),
                        http_status=xml_provenance.http_status,
                        content_type="application/xml",
                    )
                    yield RawFetch(
                        provenance=xml_prov,
                        content=xml_bytes,
                        source_type="dailymed_xml",
                    )

                    # Extract text from key sections
                    sections = _extract_spl_sections(xml_bytes)
                    if sections:
                        parts: list[str] = []
                        for title, text in sections.items():
                            cleaned = _collapse_whitespace(text)
                            parts.append(f"## {title}\n\n{cleaned}")
                        extracted_text = "\n\n".join(parts)

                        console.print(
                            f"[green]Extracted {len(sections)} section(s) "
                            f"from SPL {set_id}[/green]"
                        )

                # 2. Yield processed JSON with metadata + extracted text
                spl_with_text = dict(spl)
                if extracted_text:
                    spl_with_text["extracted_text"] = extracted_text

                content = json.dumps(spl_with_text).encode("utf-8")
                yield RawFetch(
                    provenance=provenance,
                    content=content,
                    source_type="dailymed",
                )

    def raw_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert raw DailyMed SPL data to EvidenceItem."""
        set_id = raw_data.get("setid", "")
        title = raw_data.get("title", "Untitled Drug Label")
        published_date = raw_data.get("published_date")
        spl_version = raw_data.get("spl_version")

        # Parse version as int if present
        version = None
        if spl_version is not None:
            try:
                version = int(spl_version)
            except (ValueError, TypeError):
                pass

        # Extract product information from nested products list.
        # SPL response may include a "products" list, each with:
        #   - active_ingredients: [{"name": ..., "strength": ...}, ...]
        #   - route: administration route
        #   - dosage_form: e.g. "TABLET", "CAPSULE"
        #   - product_type: e.g. "HUMAN PRESCRIPTION DRUG"
        #   - labeler: manufacturer/labeler name
        active_ingredients: list[str] = []
        route = None
        dosage_form = None
        product_type = None
        labeler = None

        products = raw_data.get("products", [])
        if products:
            first_product = products[0]
            route = first_product.get("route")
            dosage_form = first_product.get("dosage_form")
            product_type = first_product.get("product_type")
            labeler = first_product.get("labeler")

            # Collect active ingredients across all products (deduplicated)
            seen_ingredients: set[str] = set()
            for product in products:
                for ingredient in product.get("active_ingredients", []):
                    ingredient_name = ingredient.get("name", "")
                    if ingredient_name and ingredient_name not in seen_ingredients:
                        seen_ingredients.add(ingredient_name)
                        active_ingredients.append(ingredient_name)

        metadata = DrugLabelMetadata(
            set_id=set_id,
            version=version,
            effective_date=published_date,
            labeler=labeler,
            product_type=product_type,
            active_ingredients=active_ingredients,
            route=route,
            dosage_form=dosage_form,
        )

        # Build URL to the DailyMed page for this SPL
        label_url = (
            f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}"
            if set_id
            else ""
        )

        # Use extracted text as content_text when available
        content_text = raw_data.get("extracted_text")

        return EvidenceItem.create(
            evidence_type=EvidenceType.DRUG_LABEL,
            title=title,
            url=label_url,
            asset_slug=asset_slug,
            provenance=provenance,
            content_text=content_text,
            metadata=metadata,
        )

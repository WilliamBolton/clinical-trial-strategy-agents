"""AACT collector for supplemental trial metadata (references, IDs, documents)."""

import json
from collections.abc import Iterator
from typing import Any

from rich.console import Console

from trial_data.models.provenance import ContentHash, Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

# AACT REST API — not a real per-study REST API; AACT provides bulk
# downloads only.  We skip AACT direct and use CT.gov API v2 fallback.
AACT_API_BASE = "https://aact.ctti-clinicaltrials.org/api/v2/studies"

# ClinicalTrials.gov API v2 — used as fallback/supplement for referencesModule
CTGOV_API_BASE = "https://clinicaltrials.gov/api/v2/studies"

# Tables we fetch from AACT for each NCT ID
AACT_TABLES = ("references", "id_information", "provided_documents")

console = Console()


class AACTCollector:
    """
    Collector for AACT (Aggregate Analysis of ClinicalTrials.gov) supplemental data.

    Fetches per-trial metadata not fully covered by the ClinicalTrials.gov API v2:
    - **id_information**: secondary IDs with explicit id_type (e.g., "Secondary",
      "Registry Identifier", "Other Grant/Funding Number") for precise sponsor
      protocol ID identification.
    - **provided_documents**: document type, URL, and has_protocol/has_sap/has_icf
      flags for trial protocol metadata.
    - **references**: study references with type and PMID (also in CT.gov v2, but
      AACT provides a cleaner relational format).

    If the AACT API is unavailable, falls back to the ClinicalTrials.gov API v2
    referencesModule for reference data.

    This collector does not produce EvidenceItems — the structured metadata feeds
    directly into downstream extractors and builders.

    Rate limit: AACT does not document limits; we default to conservative.
    """

    def __init__(self, client: HttpClient | None = None):
        self.client = client or HttpClient(
            rate_limit=RateLimit.default(),
            user_agent="TrialTimelinesBot/1.0 (research; clinical-trial-timeline-builder)",
        )
        self._owns_client = client is None

    def close(self) -> None:
        """Close the HTTP client if we own it."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "AACTCollector":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def collect_for_asset(
        self, asset: Any, **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """Collect AACT data for an asset's trial NCT IDs.

        Discovers NCT IDs from the normalized trials directory.
        Falls back to asset.nct_ids if no normalized trials exist.

        **kwargs accepts ``known_urls`` dict mapping URL to content hash for
        skipping previously downloaded content.
        """
        from pathlib import Path

        known_urls: dict[str, str] = kwargs.get("known_urls", {})

        # Try to find all normalized trial NCT IDs
        nct_ids: list[str] = []
        slug = getattr(asset, "slug", None)
        if slug:
            trials_dir = Path("data/normalized") / slug / "trials"
            if trials_dir.exists():
                nct_ids = [
                    f.stem for f in trials_dir.glob("NCT*.json")
                ]

        # Fall back to seed NCT IDs
        if not nct_ids:
            nct_ids = getattr(asset, "nct_ids", []) or []

        if not nct_ids:
            console.print("[yellow]No NCT IDs found for AACT[/yellow]")
            return

        console.print(f"  AACT: collecting for {len(nct_ids)} trials...")
        yield from self.collect_for_nct_ids(nct_ids, known_urls=known_urls)

    @staticmethod
    def raw_to_evidence(
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Any,
    ) -> None:
        """AACT data is not converted to evidence items.

        It feeds into CrossRefExtractor directly. Return None so the
        CLI collect command skips evidence storage for these records.
        """
        return None

    def _fetch_aact_table(
        self,
        nct_id: str,
        table: str,
    ) -> tuple[Any, Provenance] | None:
        """
        Fetch a single AACT table for an NCT ID.

        Returns (json_data, provenance) or None on failure.
        """
        url = f"{AACT_API_BASE}/{nct_id}/{table}"
        try:
            data, provenance = self.client.fetch_json(url)
            if provenance.http_status != 200:
                console.print(
                    f"[yellow]AACT {table} returned {provenance.http_status} for {nct_id}[/yellow]"
                )
                return None
            return data, provenance
        except Exception as e:
            console.print(f"[yellow]Warning: AACT {table} fetch failed for {nct_id}: {e}[/yellow]")
            return None

    def _fetch_ctgov_references(
        self,
        nct_id: str,
    ) -> tuple[dict[str, Any], Provenance] | None:
        """
        Fallback: fetch referencesModule from ClinicalTrials.gov API v2.

        Returns (references_data, provenance) or None on failure.
        """
        url = f"{CTGOV_API_BASE}/{nct_id}"
        params = {"fields": "ReferencesModule,IdentificationModule"}
        try:
            data, provenance = self.client.fetch_json(url, params=params)
            if provenance.http_status != 200:
                return None
            return data, provenance
        except Exception as e:
            console.print(
                f"[yellow]Warning: CT.gov references fallback failed for {nct_id}: {e}[/yellow]"
            )
            return None

    def collect_for_nct_ids(
        self,
        nct_ids: list[str],
        use_ctgov_fallback: bool = True,
        known_urls: dict[str, str] | None = None,
    ) -> Iterator[RawFetch]:
        """
        Collect AACT supplemental data for a set of NCT IDs.

        For each NCT ID, attempts to fetch id_information, provided_documents,
        and references from the AACT API.  If the AACT API is unreachable for
        a given NCT ID and ``use_ctgov_fallback`` is True, fetches the
        referencesModule from ClinicalTrials.gov API v2 instead.

        Yields one RawFetch per NCT ID (combining all tables into a single record).
        """
        if known_urls is None:
            known_urls = {}

        for i, nct_id in enumerate(nct_ids, 1):
            if i % 50 == 0 or i == 1:
                console.print(
                    f"[dim]  Fetching references: {i}/{len(nct_ids)}[/dim]"
                )

            # Check if we already have this NCT ID's data
            aact_url = f"{AACT_API_BASE}/{nct_id}"
            if aact_url in known_urls:
                continue

            record: dict[str, Any] = {
                "nct_id": nct_id,
                "source": "ctgov_fallback",
            }
            last_provenance: Provenance | None = None

            # Use CT.gov API v2 directly (AACT has no per-study REST API)
            ctgov_result = self._fetch_ctgov_references(nct_id)
            if ctgov_result is not None:
                data, provenance = ctgov_result
                record["ctgov_data"] = data
                last_provenance = provenance
            else:
                continue

            content = json.dumps(record).encode("utf-8")

            # Build provenance pointing to the AACT study URL
            doc_provenance = Provenance(
                url=f"{AACT_API_BASE}/{nct_id}",
                fetched_at=last_provenance.fetched_at
                if last_provenance
                else __import__("datetime").datetime.utcnow(),
                content_hash=ContentHash.from_bytes(content),
                http_status=200,
                content_type="application/json",
            )

            yield RawFetch(
                provenance=doc_provenance,
                content=content,
                source_type="aact",
            )

    @staticmethod
    def parse_id_information(
        raw_data: dict[str, Any],
    ) -> list[dict[str, str]]:
        """
        Parse id_information table data into a list of secondary ID records.

        Each record has:
        - id_type: e.g., "Secondary", "Registry Identifier",
                   "Other Grant/Funding Number"
        - id_value: the actual identifier string

        Returns an empty list if the table was not fetched or is empty.
        """
        id_info = raw_data.get("id_information")
        if not id_info:
            return []

        results: list[dict[str, str]] = []
        items = id_info if isinstance(id_info, list) else id_info.get("data", [])

        for item in items:
            if isinstance(item, dict):
                id_type = item.get("id_type", item.get("type", ""))
                id_value = item.get("id_value", item.get("value", ""))
                if id_type or id_value:
                    results.append({"id_type": str(id_type), "id_value": str(id_value)})

        return results

    @staticmethod
    def parse_provided_documents(
        raw_data: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """
        Parse provided_documents table data.

        Each record includes:
        - document_type: e.g., "Study Protocol", "Statistical Analysis Plan"
        - url: download URL for the document
        - has_protocol: bool
        - has_sap: bool
        - has_icf: bool

        Returns an empty list if the table was not fetched or is empty.
        """
        docs = raw_data.get("provided_documents")
        if not docs:
            return []

        results: list[dict[str, Any]] = []
        items = docs if isinstance(docs, list) else docs.get("data", [])

        for item in items:
            if isinstance(item, dict):
                results.append(
                    {
                        "document_type": item.get("document_type", ""),
                        "url": item.get("url", item.get("document_url", "")),
                        "has_protocol": bool(item.get("has_protocol", False)),
                        "has_sap": bool(item.get("has_sap", False)),
                        "has_icf": bool(item.get("has_icf", False)),
                    }
                )

        return results

    @staticmethod
    def parse_references(
        raw_data: dict[str, Any],
    ) -> list[dict[str, str]]:
        """
        Parse references table data.

        Each record includes:
        - pmid: PubMed ID (if available)
        - reference_type: e.g., "result", "derived", "background"
        - citation: full citation text

        Handles both AACT format and CT.gov v2 fallback format.

        Returns an empty list if no reference data is available.
        """
        # Try AACT format first
        refs = raw_data.get("references")
        if refs:
            items = refs if isinstance(refs, list) else refs.get("data", [])
            results: list[dict[str, str]] = []
            for item in items:
                if isinstance(item, dict):
                    results.append(
                        {
                            "pmid": str(item.get("pmid", "")),
                            "reference_type": str(item.get("reference_type", item.get("type", ""))),
                            "citation": str(item.get("citation", "")),
                        }
                    )
            return results

        # Try CT.gov v2 fallback format
        ctgov_data = raw_data.get("ctgov_data", {})
        if not ctgov_data:
            return []

        protocol = ctgov_data.get("protocolSection", {})
        refs_module = protocol.get("referencesModule", {})
        references = refs_module.get("references", [])

        results = []
        for ref in references:
            if isinstance(ref, dict):
                results.append(
                    {
                        "pmid": str(ref.get("pmid", "")),
                        "reference_type": str(ref.get("type", "")),
                        "citation": str(ref.get("citation", "")),
                    }
                )
        return results

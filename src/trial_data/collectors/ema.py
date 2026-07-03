"""European Medicines Agency (EMA) collector for medicine authorization data."""

import json
from collections.abc import Iterator
from typing import Any

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.evidence import (
    EMAMetadata,
    EvidenceItem,
    EvidenceType,
)
from trial_data.models.provenance import Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

# EMA publishes a static JSON file of all medicines, updated twice daily.
# There is no REST search API — we download the full list and filter locally.
EMA_MEDICINES_URL = (
    "https://www.ema.europa.eu/en/documents/report/"
    "medicines-output-medicines_json-report_en.json"
)

console = Console()


class EMACollector:
    """
    Collector for EMA (European Medicines Agency) public medicines data.

    Downloads the full EMA medicines JSON catalogue and filters by drug name.
    The catalogue is a static file (~2MB) updated twice daily by EMA.

    Rate limit: Conservative — single download per run.
    """

    def __init__(self, client: HttpClient | None = None):
        self.client = client or HttpClient(
            rate_limit=RateLimit.ema(),
            user_agent="TrialTimelinesBot/1.0 (research; clinical-trial-timeline-builder)",
        )
        self._owns_client = client is None
        self._medicines_cache: list[dict[str, Any]] | None = None

    def close(self) -> None:
        """Close the HTTP client if we own it."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "EMACollector":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _load_medicines(self) -> list[dict[str, Any]]:
        """Download and cache the full EMA medicines catalogue."""
        if self._medicines_cache is not None:
            return self._medicines_cache

        try:
            data, _provenance = self.client.fetch_json(EMA_MEDICINES_URL)
        except Exception as e:
            console.print(f"[yellow]Warning: EMA catalogue download failed: {e}[/yellow]")
            self._medicines_cache = []
            return []

        # The response may be a list directly or wrapped in a dict
        if isinstance(data, list):
            self._medicines_cache = data
        elif isinstance(data, dict):
            for key in ("results", "data", "medicines", "content", "items"):
                if key in data and isinstance(data[key], list):
                    self._medicines_cache = data[key]
                    break
            else:
                self._medicines_cache = []
        else:
            self._medicines_cache = []

        count = len(self._medicines_cache)
        console.print(f"[dim]Loaded {count} medicines from EMA catalogue[/dim]")
        return self._medicines_cache

    def search_medicines(
        self,
        query: str,
    ) -> list[dict[str, Any]]:
        """
        Search EMA medicines by name (case-insensitive substring match).

        Returns matching medicine records from the cached catalogue.
        """
        all_medicines = self._load_medicines()
        query_lower = query.lower()
        matches = []

        for medicine in all_medicines:
            # Search across multiple name fields (actual EMA catalogue fields
            # plus common alternatives for forward-compatibility)
            searchable = " ".join(
                str(medicine.get(k, ""))
                for k in (
                    "name_of_medicine",
                    "active_substance",
                    "international_non_proprietary_name_common_name",
                    "category",
                    # Fallbacks in case EMA changes field names
                    "medicine_name", "medicineName", "name",
                    "activeSubstance", "inn", "brandName",
                )
            ).lower()

            if query_lower in searchable:
                matches.append(medicine)

        return matches

    def collect_for_asset(
        self,
        asset: Asset,
        max_per_query: int = 100,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """
        Collect EMA medicine records for an asset.

        Downloads the EMA catalogue once, then filters by each name/synonym.
        Deduplicates by product_number (or medicine_name as fallback).
        """
        seen_keys: set[str] = set()

        # Provenance for all results points to the catalogue URL
        catalogue = self._load_medicines()
        if not catalogue:
            return

        provenance = Provenance.create(
            url=EMA_MEDICINES_URL,
            content=json.dumps(catalogue[:1]).encode("utf-8"),
            http_status=200,
            content_type="application/json",
        )

        for name in asset.get_all_names():
            console.print(f"[dim]Searching EMA: {name}[/dim]")
            matches = self.search_medicines(name)

            for medicine in matches[:max_per_query]:
                dedup_key = self._get_dedup_key(medicine)
                if not dedup_key or dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                content = json.dumps(medicine).encode("utf-8")
                yield RawFetch(
                    provenance=provenance,
                    content=content,
                    source_type="ema",
                )

    def _get_dedup_key(self, medicine: dict[str, Any]) -> str:
        """Get a deduplication key for a medicine record."""
        for key in ("ema_product_number", "product_number", "productNumber"):
            if val := medicine.get(key):
                return str(val)

        for key in ("name_of_medicine", "medicine_name", "medicineName", "name"):
            if val := medicine.get(key):
                return str(val).lower()

        return ""

    def _get_field(
        self,
        data: dict[str, Any],
        *keys: str,
    ) -> str | None:
        """Get a field value trying multiple possible key names."""
        for key in keys:
            if val := data.get(key):
                return str(val)
        return None

    def raw_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert raw EMA medicine data to EvidenceItem."""
        product_number = self._get_field(
            raw_data, "ema_product_number", "product_number", "productNumber",
        )
        active_substance = self._get_field(
            raw_data, "active_substance", "activeSubstance",
        )
        authorization_date = self._get_field(
            raw_data,
            "marketing_authorisation_date",
            "authorization_date",
            "authorizationDate",
            "european_commission_decision_date",
        )
        therapeutic_area = self._get_field(
            raw_data, "therapeutic_area_mesh", "therapeutic_area", "therapeuticArea",
        )
        atc_code = self._get_field(
            raw_data, "atc_code_human", "atc_code", "atcCode",
        )
        authorization_status = self._get_field(
            raw_data,
            "medicine_status",
            "authorization_status",
            "authorizationStatus",
        )
        condition = self._get_field(
            raw_data, "therapeutic_indication", "condition", "indication",
        )

        medicine_name = self._get_field(
            raw_data, "name_of_medicine", "medicine_name", "medicineName", "name",
        )
        title = medicine_name or "Unknown EMA Medicine"

        metadata = EMAMetadata(
            product_number=product_number,
            active_substance=active_substance,
            authorization_date=authorization_date,
            therapeutic_area=therapeutic_area,
            atc_code=atc_code,
            authorization_status=authorization_status,
            condition=condition,
        )

        # Build URL to EMA product page if possible
        ema_url = self._get_field(raw_data, "medicine_url", "url", "product_url")
        if not ema_url and product_number:
            ema_url = (
                f"https://www.ema.europa.eu/en/medicines/human/EPAR/"
                f"{title.lower().replace(' ', '-')}"
            )
        ema_url = ema_url or ""

        return EvidenceItem.create(
            evidence_type=EvidenceType.EMA_DOCUMENT,
            title=title,
            url=ema_url,
            asset_slug=asset_slug,
            provenance=provenance,
            metadata=metadata,
        )

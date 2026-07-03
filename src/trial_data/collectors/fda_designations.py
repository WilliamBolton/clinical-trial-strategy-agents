"""FDA designations collector for breakthrough therapy, orphan drug, and fast track designations.

Fetches designation data from:
- FDA Orphan Drug API (api.fda.gov/drug/orphan.json)
- OpenFDA drugsfda endpoint (api.fda.gov/drug/drugsfda.json) for submission-level designation info
"""

import json
from collections.abc import Iterator
from typing import Any

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.provenance import ContentHash, Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

ORPHAN_API_URL = "https://api.fda.gov/drug/orphan.json"
DRUGSFDA_API_URL = "https://api.fda.gov/drug/drugsfda.json"

console = Console()


class FDADesignationsCollector:
    """
    Collector for FDA breakthrough therapy, orphan drug, and fast track designations.

    Queries two endpoints:
    - FDA Orphan Drug Designations API: orphan drug designation grants
    - OpenFDA drugsfda: submission-level data including review priority and
      designation information (breakthrough, fast track, accelerated approval)

    API docs: https://open.fda.gov/apis/
    Rate limit: 240 requests/minute without API key (shared with OpenFDA).
    """

    def __init__(self, client: HttpClient | None = None):
        self.client = client or HttpClient(
            rate_limit=RateLimit.openfda(),
            user_agent="TrialTimelinesBot/1.0 (research)",
        )
        self._owns_client = client is None

    def close(self) -> None:
        """Close the HTTP client if we own it."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "FDADesignationsCollector":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _search_orphan_designations(
        self,
        name: str,
        max_results: int,
    ) -> tuple[list[dict[str, Any]], Provenance] | None:
        """Search FDA Orphan Drug Designations API for a given drug name.

        Returns (results_list, provenance) or None on failure/no results.
        """
        params = {
            "search": f'generic_name:"{name}"+brand_name:"{name}"',
            "limit": min(max_results, 100),
        }

        try:
            data, provenance = self.client.fetch_json(ORPHAN_API_URL, params=params)
        except Exception as e:
            console.print(
                f"[yellow]Warning: FDA Orphan Drug API failed for '{name}': {e}[/yellow]"
            )
            return None

        results = data.get("results", [])
        if not results:
            return None

        return results, provenance

    def _search_drugsfda_designations(
        self,
        name: str,
        max_results: int,
    ) -> tuple[list[dict[str, Any]], Provenance] | None:
        """Search OpenFDA drugsfda endpoint for designation-related submission data.

        Looks for submissions with review_priority or special designation markers
        (breakthrough therapy, fast track, accelerated approval, priority review).

        Returns (results_list, provenance) or None on failure/no results.
        """
        params = {
            "search": f'openfda.brand_name:"{name}"+openfda.generic_name:"{name}"',
            "limit": min(max_results, 100),
        }

        try:
            data, provenance = self.client.fetch_json(DRUGSFDA_API_URL, params=params)
        except Exception as e:
            console.print(
                f"[yellow]Warning: OpenFDA drugsfda failed for '{name}': {e}[/yellow]"
            )
            return None

        results = data.get("results", [])
        if not results:
            return None

        # Filter to results that contain designation-relevant submission info
        designation_results = []
        for result in results:
            submissions = result.get("submissions", [])
            for sub in submissions:
                review_priority = sub.get("review_priority", "")
                sub_type = sub.get("submission_type", "")
                # Include if there is review priority info or application_docs
                # that reference designations
                if review_priority or sub_type:
                    designation_results.append(result)
                    break

        if not designation_results:
            return None

        return designation_results, provenance

    def collect_for_asset(
        self,
        asset: Asset,
        max_per_query: int = 100,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """
        Collect FDA designation data for an asset.

        Queries both the Orphan Drug API and drugsfda endpoint for each
        name/synonym. Yields RawFetch objects, deduplicated by URL.

        **kwargs accepts ``known_urls`` dict mapping URL to content hash for
        skipping previously downloaded content.
        """
        known_urls: dict[str, str] = kwargs.get("known_urls", {})
        seen_urls: set[str] = set()

        for name in asset.get_all_names():
            # --- Orphan Drug Designations ---
            console.print(f"[dim]Searching FDA Orphan Drug designations: {name}[/dim]")
            orphan_result = self._search_orphan_designations(name, max_per_query)

            if orphan_result is not None:
                results, provenance = orphan_result
                prov_url = provenance.url

                if prov_url not in seen_urls and prov_url not in known_urls:
                    seen_urls.add(prov_url)

                    wrapped = {
                        "designation_source": "orphan_drug",
                        "drug_name": name,
                        "results": results,
                    }
                    content = json.dumps(wrapped).encode("utf-8")

                    # Create provenance with correct content hash
                    fetch_provenance = Provenance(
                        url=prov_url,
                        fetched_at=provenance.fetched_at,
                        content_hash=ContentHash.from_bytes(content),
                        http_status=provenance.http_status,
                        content_type="application/json",
                    )

                    yield RawFetch(
                        provenance=fetch_provenance,
                        content=content,
                        source_type="fda_designations",
                    )

            # --- drugsfda submissions with designation info ---
            console.print(f"[dim]Searching FDA drugsfda designations: {name}[/dim]")
            drugsfda_result = self._search_drugsfda_designations(name, max_per_query)

            if drugsfda_result is not None:
                results, provenance = drugsfda_result
                prov_url = provenance.url

                if prov_url not in seen_urls and prov_url not in known_urls:
                    seen_urls.add(prov_url)

                    wrapped = {
                        "designation_source": "drugsfda_submissions",
                        "drug_name": name,
                        "results": results,
                    }
                    content = json.dumps(wrapped).encode("utf-8")

                    fetch_provenance = Provenance(
                        url=prov_url,
                        fetched_at=provenance.fetched_at,
                        content_hash=ContentHash.from_bytes(content),
                        http_status=provenance.http_status,
                        content_type="application/json",
                    )

                    yield RawFetch(
                        provenance=fetch_provenance,
                        content=content,
                        source_type="fda_designations",
                    )

"""OpenFDA collector for drug approvals, labels, and adverse events."""

from collections.abc import Iterator
from typing import Any

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.evidence import (
    EvidenceItem,
    EvidenceType,
    FDAMetadata,
)
from trial_data.models.provenance import Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

OPENFDA_API_BASE = "https://api.fda.gov/drug/"

console = Console()


class OpenFDACollector:
    """
    Collector for OpenFDA drug API.

    Queries three endpoints:
    - drugsfda.json: approval history
    - label.json: drug labeling
    - event.json: adverse event reports (aggregated counts)

    API docs: https://open.fda.gov/apis/
    Rate limit: 240 requests/minute without API key.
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

    def __enter__(self) -> "OpenFDACollector":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _build_endpoints(self, name: str) -> list[dict[str, Any]]:
        """Build the three endpoint queries for a given drug name."""
        return [
            {
                "endpoint": "drugsfda.json",
                "params": {
                    "search": (f'openfda.brand_name:"{name}"+openfda.generic_name:"{name}"'),
                    "limit": 100,
                },
            },
            {
                "endpoint": "label.json",
                "params": {
                    "search": (f'openfda.brand_name:"{name}"+openfda.generic_name:"{name}"'),
                    "limit": 100,
                },
            },
            {
                "endpoint": "event.json",
                "params": {
                    "search": f'patient.drug.openfda.brand_name:"{name}"',
                    "count": "patient.reaction.reactionmeddrapt.exact",
                },
            },
        ]

    def collect_for_asset(
        self,
        asset: Asset,
        max_per_query: int = 100,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """
        Collect FDA data for an asset.

        Queries all three OpenFDA endpoints for each name/synonym.
        Yields RawFetch objects, deduplicated by URL.
        """
        import json

        seen_urls: set[str] = set()

        for name in asset.get_all_names():
            for ep in self._build_endpoints(name):
                endpoint = ep["endpoint"]
                params = ep["params"]
                url = f"{OPENFDA_API_BASE}{endpoint}"

                console.print(f"[dim]Searching OpenFDA {endpoint}: {name}[/dim]")

                try:
                    data, provenance = self.client.fetch_json(url, params=params)
                except Exception as e:
                    console.print(
                        f"[yellow]Warning: OpenFDA {endpoint} failed for '{name}': {e}[/yellow]"
                    )
                    continue

                # Skip if no results
                results = data.get("results", [])
                if not results:
                    continue

                prov_url = provenance.url
                if prov_url in seen_urls:
                    continue
                seen_urls.add(prov_url)

                # Wrap the response with the endpoint tag for raw_to_evidence
                wrapped = {
                    "fda_endpoint": endpoint,
                    "results": results,
                    "meta": data.get("meta", {}),
                }
                content = json.dumps(wrapped).encode("utf-8")

                yield RawFetch(
                    provenance=provenance,
                    content=content,
                    source_type="openfda",
                )

    def raw_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert raw OpenFDA data to EvidenceItem."""
        endpoint = raw_data.get("fda_endpoint", "")
        results = raw_data.get("results", [])

        if endpoint == "drugsfda.json":
            return self._approval_to_evidence(results, endpoint, asset_slug, provenance)
        elif endpoint == "label.json":
            return self._label_to_evidence(results, endpoint, asset_slug, provenance)
        elif endpoint == "event.json":
            return self._adverse_event_to_evidence(results, endpoint, asset_slug, provenance)
        else:
            # Fallback for unknown endpoints
            return EvidenceItem.create(
                evidence_type=EvidenceType.FDA_DOCUMENT,
                title=f"OpenFDA data ({endpoint})",
                url=provenance.url,
                asset_slug=asset_slug,
                provenance=provenance,
                metadata=FDAMetadata(fda_endpoint=endpoint),
            )

    def _approval_to_evidence(
        self,
        results: list[dict[str, Any]],
        endpoint: str,
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Parse drugsfda.json results into an EvidenceItem."""
        # Use the first result for primary metadata
        first = results[0] if results else {}
        app_number = first.get("application_number", "")

        # Extract the most recent submission
        submissions = first.get("submissions", [])
        latest_sub = submissions[0] if submissions else {}
        submission_type = latest_sub.get("submission_type", "")
        approval_date = latest_sub.get("submission_status_date", "")
        review_priority = latest_sub.get("review_priority", "")

        # Build title from products
        products = first.get("products", [])
        brand_names = {p.get("brand_name", "") for p in products if p.get("brand_name")}
        title = (
            f"FDA Approval: {', '.join(sorted(brand_names))}"
            if brand_names
            else f"FDA Approval: {app_number}"
        )

        metadata = FDAMetadata(
            application_number=app_number or None,
            submission_type=submission_type or None,
            approval_date=approval_date or None,
            review_priority=review_priority or None,
            fda_endpoint=endpoint,
        )

        # Summarize all submissions as content text
        lines = []
        for sub in submissions:
            sub_type = sub.get("submission_type", "")
            sub_num = sub.get("submission_number", "")
            sub_date = sub.get("submission_status_date", "")
            sub_status = sub.get("submission_status", "")
            lines.append(f"{sub_type}{sub_num}: {sub_status} ({sub_date})")
        content_text = "\n".join(lines) if lines else None

        return EvidenceItem.create(
            evidence_type=EvidenceType.FDA_APPROVAL,
            title=title,
            url=provenance.url,
            asset_slug=asset_slug,
            provenance=provenance,
            content_text=content_text,
            metadata=metadata,
        )

    def _label_to_evidence(
        self,
        results: list[dict[str, Any]],
        endpoint: str,
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Parse label.json results into an EvidenceItem."""
        first = results[0] if results else {}
        openfda = first.get("openfda", {})

        brand_names = openfda.get("brand_name", [])
        app_numbers = openfda.get("application_number", [])

        title_name = brand_names[0] if brand_names else "Unknown Drug"

        # Extract effective_time (format: YYYYMMDD)
        effective_time = first.get("effective_time", "")
        effective_date = None
        if effective_time and len(effective_time) >= 8:
            try:
                year = effective_time[:4]
                month = effective_time[4:6]
                day = effective_time[6:8]
                effective_date = f"{year}-{month}-{day}"
            except (IndexError, ValueError):
                pass

        title = f"FDA Label: {title_name}"
        if effective_date:
            title += f" ({effective_date})"

        # Extract key label sections as content text
        sections = [
            "indications_and_usage",
            "dosage_and_administration",
            "warnings_and_cautions",
            "adverse_reactions",
            "clinical_studies",
        ]
        text_parts = []
        for section in sections:
            section_text = first.get(section, [])
            if section_text:
                header = section.replace("_", " ").title()
                text_parts.append(f"## {header}")
                text_parts.extend(section_text)
                text_parts.append("")

        content_text = "\n".join(text_parts) if text_parts else None
        abstract = None
        indications = first.get("indications_and_usage", [])
        if indications:
            abstract = indications[0][:1000]

        metadata = FDAMetadata(
            application_number=app_numbers[0] if app_numbers else None,
            approval_date=effective_date,
            fda_endpoint=endpoint,
        )

        return EvidenceItem.create(
            evidence_type=EvidenceType.FDA_LABEL,
            title=title,
            url=provenance.url,
            asset_slug=asset_slug,
            provenance=provenance,
            content_text=content_text,
            abstract=abstract,
            metadata=metadata,
        )

    def _adverse_event_to_evidence(
        self,
        results: list[dict[str, Any]],
        endpoint: str,
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Parse event.json count results into an EvidenceItem."""
        title = "OpenFDA Adverse Event Report (Aggregated)"

        # Build content from top adverse events
        lines = []
        for entry in results[:50]:
            term = entry.get("term", "")
            count = entry.get("count", 0)
            lines.append(f"{term}: {count}")

        content_text = "\n".join(lines) if lines else None

        metadata = FDAMetadata(fda_endpoint=endpoint)

        return EvidenceItem.create(
            evidence_type=EvidenceType.ADVERSE_EVENT_REPORT,
            title=title,
            url=provenance.url,
            asset_slug=asset_slug,
            provenance=provenance,
            content_text=content_text,
            metadata=metadata,
        )

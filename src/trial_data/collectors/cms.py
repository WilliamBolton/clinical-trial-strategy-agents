"""CMS Medicare Part D prescribing data collector.

Fetches drug-level prescribing data (beneficiaries, claims, spending) from
the CMS Medicare Part D Spending by Drug dataset. This provides real patient
reach data for computing RL reward signals.

Data source: https://data.cms.gov/summary-statistics-on-use-and-payments/
    medicare-medicaid-spending-by-drug/medicare-part-d-spending-by-drug

The CMS API requires the dataset UUID which changes yearly. This collector
supports two modes:
1. API mode: queries the CMS SOCRATA-compatible API directly
2. File mode: reads from pre-downloaded CSV files

Like StockPriceCollector, this returns structured data directly (not RawFetch).
"""

from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Known CMS Part D Spending by Drug dataset UUIDs (may change yearly)
# These can be discovered at https://data.cms.gov/data.json
CMS_DATASET_UUIDS: dict[int, str] = {
    # Update these as CMS publishes new years
    # Format: year → dataset UUID
}

# API base URL for CMS SOCRATA-compatible API
CMS_API_BASE = "https://data.cms.gov/data-api/v1/dataset"


@dataclass
class CMSPrescribingRecord:
    """A single year of prescribing data for a drug."""

    year: int
    brand_name: str
    generic_name: str
    total_claims: int
    total_beneficiaries: int
    total_spending: float  # USD
    total_spending_per_beneficiary: float
    source: str = "cms_part_d"


class CMSCollector:
    """Collector for CMS Medicare Part D prescribing data.

    Supports querying by brand name or generic name across multiple years.
    """

    def __init__(self, data_dir: Path | None = None):
        """Initialize.

        Args:
            data_dir: Optional directory containing pre-downloaded CMS CSV files.
                      Files should be named like `cms_part_d_{year}.csv`.
        """
        self.data_dir = data_dir

    def get_prescribing_data(
        self,
        brand_names: list[str],
        generic_names: list[str] | None = None,
        years: list[int] | None = None,
    ) -> list[CMSPrescribingRecord]:
        """Fetch prescribing data for a drug across years.

        Tries file mode first (pre-downloaded CSVs), then API mode.

        Args:
            brand_names: Brand name(s) to search (e.g., ["TAGRISSO", "Tagrisso"]).
            generic_names: Generic name(s) (e.g., ["Osimertinib"]).
            years: Specific years to query. Default: all available.

        Returns:
            List of CMSPrescribingRecord sorted by year.
        """
        records = []

        # Normalize search terms
        brand_upper = {n.upper() for n in brand_names}
        generic_upper = {n.upper() for n in (generic_names or [])}

        # Try file mode first
        if self.data_dir and self.data_dir.exists():
            records = self._from_files(brand_upper, generic_upper, years)

        # Try API if no file results
        if not records:
            records = self._from_api(brand_upper, generic_upper, years)

        records.sort(key=lambda r: r.year)
        return records

    def _from_files(
        self,
        brand_upper: set[str],
        generic_upper: set[str],
        years: list[int] | None,
    ) -> list[CMSPrescribingRecord]:
        """Read from pre-downloaded CSV files."""
        records = []
        for csv_file in sorted(self.data_dir.glob("cms_part_d_*.csv")):
            # Extract year from filename
            try:
                year = int(csv_file.stem.split("_")[-1])
            except ValueError:
                continue
            if years and year not in years:
                continue

            try:
                with csv_file.open() as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        brnd = (row.get("Brnd_Name") or row.get("brand_name") or "").upper()
                        gnrc = (row.get("Gnrc_Name") or row.get("generic_name") or "").upper()

                        if brnd in brand_upper or gnrc in generic_upper:
                            records.append(self._parse_row(row, year))
            except Exception as e:
                logger.warning("Error reading %s: %s", csv_file, e)

        return records

    def _from_api(
        self,
        brand_upper: set[str],
        generic_upper: set[str],
        years: list[int] | None,
    ) -> list[CMSPrescribingRecord]:
        """Query CMS API directly."""
        try:
            import httpx
        except ImportError:
            logger.debug("httpx not available, skipping CMS API")
            return []

        records = []
        search_years = years or list(CMS_DATASET_UUIDS.keys())

        for year in search_years:
            uuid = CMS_DATASET_UUIDS.get(year)
            if not uuid:
                continue

            for brand in brand_upper:
                url = (
                    f"{CMS_API_BASE}/{uuid}/data"
                    f"?filter[Brnd_Name]={brand}&size=100"
                )
                try:
                    resp = httpx.get(url, timeout=30)
                    if resp.status_code == 200:
                        for row in resp.json():
                            records.append(self._parse_row(row, year))
                except Exception as e:
                    logger.warning("CMS API error for %s/%d: %s", brand, year, e)

        return records

    def _parse_row(self, row: dict, year: int) -> CMSPrescribingRecord:
        """Parse a CSV/API row into a CMSPrescribingRecord."""
        return CMSPrescribingRecord(
            year=year,
            brand_name=row.get("Brnd_Name") or row.get("brand_name") or "",
            generic_name=row.get("Gnrc_Name") or row.get("generic_name") or "",
            total_claims=_safe_int(
                row.get("Tot_Clms") or row.get("total_claims") or 0
            ),
            total_beneficiaries=_safe_int(
                row.get("Tot_Benes") or row.get("total_beneficiaries") or 0
            ),
            total_spending=_safe_float(
                row.get("Tot_Spndng") or row.get("total_spending") or 0
            ),
            total_spending_per_beneficiary=_safe_float(
                row.get("Tot_Spndng_Per_Bene")
                or row.get("total_spending_per_beneficiary")
                or 0
            ),
        )


def _safe_int(val) -> int:
    """Safely convert to int."""
    try:
        return int(str(val).replace(",", ""))
    except (ValueError, TypeError):
        return 0


def _safe_float(val) -> float:
    """Safely convert to float."""
    try:
        return float(str(val).replace(",", "").replace("$", ""))
    except (ValueError, TypeError):
        return 0.0


def aggregate_by_year(records: list[CMSPrescribingRecord]) -> dict[str, dict]:
    """Aggregate prescribing records by year for reward computation.

    Returns dict of {year_str: {total_beneficiaries, total_claims, total_spending}}.
    """
    from collections import defaultdict

    yearly: dict[int, dict] = defaultdict(
        lambda: {"total_beneficiaries": 0, "total_claims": 0, "total_spending": 0.0}
    )
    for r in records:
        yearly[r.year]["total_beneficiaries"] += r.total_beneficiaries
        yearly[r.year]["total_claims"] += r.total_claims
        yearly[r.year]["total_spending"] += r.total_spending

    return {str(y): v for y, v in sorted(yearly.items())}

"""NCI SEER cancer epidemiology data collector.

Scrapes SEER Cancer Stat Facts pages for incidence, mortality, survival,
and stage distribution data. Returns structured CancerEpidemiology objects
rather than RawFetch items (like stock_price.py).

Data source: https://seer.cancer.gov/statfacts/
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

from trial_data.models.extraction import CancerEpidemiology

logger = logging.getLogger(__name__)

# ── Static indication → SEER site mapping ──

INDICATION_TO_SEER_SITE: dict[str, str] = {
    "nsclc": "Lung and Bronchus",
    "sclc": "Lung and Bronchus",
    "lung cancer": "Lung and Bronchus",
    "non-small cell lung cancer": "Lung and Bronchus",
    "breast cancer": "Breast",
    "triple negative breast cancer": "Breast",
    "her2+ breast cancer": "Breast",
    "melanoma": "Melanoma of the Skin",
    "colorectal cancer": "Colon and Rectum",
    "crc": "Colon and Rectum",
    "prostate cancer": "Prostate",
    "bladder cancer": "Urinary Bladder",
    "renal cell carcinoma": "Kidney and Renal Pelvis",
    "rcc": "Kidney and Renal Pelvis",
    "hepatocellular carcinoma": "Liver and Intrahepatic Bile Duct",
    "hcc": "Liver and Intrahepatic Bile Duct",
    "pancreatic cancer": "Pancreas",
    "ovarian cancer": "Ovary",
    "glioblastoma": "Brain and Other Nervous System",
    "gbm": "Brain and Other Nervous System",
    "aml": "Leukemia",
    "cll": "Leukemia",
    "all": "Leukemia",
    "dlbcl": "Non-Hodgkin Lymphoma",
    "nhl": "Non-Hodgkin Lymphoma",
    "multiple myeloma": "Myeloma",
    "head and neck cancer": "Oral Cavity and Pharynx",
    "hnscc": "Oral Cavity and Pharynx",
    "gastric cancer": "Stomach",
    "esophageal cancer": "Esophagus",
    "cervical cancer": "Cervix Uteri",
    "endometrial cancer": "Corpus and Uterus, NOS",
    "uterine cancer": "Corpus and Uterus, NOS",
    "thyroid cancer": "Thyroid",
    "mesothelioma": "Mesothelioma",
}

# SEER site name → stat facts URL slug
_SITE_TO_URL_SLUG: dict[str, str] = {
    "Lung and Bronchus": "lungb",
    "Breast": "breast",
    "Melanoma of the Skin": "melan",
    "Colon and Rectum": "colorect",
    "Prostate": "prost",
    "Urinary Bladder": "urinb",
    "Kidney and Renal Pelvis": "kidrp",
    "Liver and Intrahepatic Bile Duct": "livibd",
    "Pancreas": "pancre",
    "Ovary": "ovary",
    "Brain and Other Nervous System": "brain",
    "Leukemia": "leuks",
    "Non-Hodgkin Lymphoma": "nhl",
    "Myeloma": "mulmy",
    "Oral Cavity and Pharynx": "oralcav",
    "Stomach": "stomach",
    "Esophagus": "esoph",
    "Cervix Uteri": "cervix",
    "Corpus and Uterus, NOS": "corp",
    "Thyroid": "thyro",
    "Mesothelioma": "meso",
}

_STAT_FACTS_BASE = "https://seer.cancer.gov/statfacts/html"


def _parse_number(text: str) -> int | None:
    """Extract integer from text like '238,340' or '238340'."""
    cleaned = re.sub(r"[^\d]", "", text.strip())
    if cleaned:
        try:
            return int(cleaned)
        except ValueError:
            return None
    return None


def _parse_float(text: str) -> float | None:
    """Extract float from text like '23.4%' or '23.4'."""
    match = re.search(r"([\d.]+)", text.strip())
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _fuzzy_match_site(indication: str) -> str | None:
    """Try fuzzy substring matching against known SEER sites."""
    indication_lower = indication.lower()
    # Check if any key is a substring of the indication or vice versa
    for key, site in INDICATION_TO_SEER_SITE.items():
        if key in indication_lower or indication_lower in key:
            return site
    # Check against site names directly
    for site in _SITE_TO_URL_SLUG:
        if site.lower() in indication_lower or indication_lower in site.lower():
            return site
    return None


class SEERCollector:
    """Collect cancer epidemiology data from NCI SEER Cancer Stat Facts."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=30.0,
                headers={"User-Agent": "trial-data/1.0 (cancer-epi-research)"},
                follow_redirects=True,
            )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> SEERCollector:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # ── Public API ──

    def map_indication(self, indication: str) -> str | None:
        """Map a clinical indication string to a SEER cancer site name.

        Tries exact match (case-insensitive) first, then fuzzy substring match.
        Returns None if no match found.
        """
        key = indication.strip().lower()
        # Exact match
        site = INDICATION_TO_SEER_SITE.get(key)
        if site:
            return site
        # Fuzzy match
        return _fuzzy_match_site(key)

    def get_cancer_stats(
        self,
        cancer_site: str,
        year: int | None = None,
    ) -> CancerEpidemiology | None:
        """Fetch epidemiology stats for a cancer site from SEER Stat Facts.

        Args:
            cancer_site: SEER cancer site name (e.g., "Lung and Bronchus").
            year: Optional year. Defaults to current year. Used for cache keying;
                  the stat facts page always shows the latest available data.

        Returns:
            CancerEpidemiology with parsed stats, or None on failure.
        """
        if year is None:
            year = datetime.utcnow().year

        # Check cache
        cached = self._load_cache(cancer_site, year)
        if cached is not None:
            return cached

        url_slug = _SITE_TO_URL_SLUG.get(cancer_site)
        if not url_slug:
            logger.warning("No SEER stat facts URL slug for site: %s", cancer_site)
            return None

        url = f"{_STAT_FACTS_BASE}/{url_slug}.html"
        logger.info("Fetching SEER stat facts: %s", url)

        try:
            resp = self._get_client().get(url)
            resp.raise_for_status()
        except httpx.HTTPError:
            logger.warning("Failed to fetch SEER stat facts: %s", url, exc_info=True)
            return None

        result = self._parse_stat_facts(resp.text, cancer_site, year)
        if result:
            self._save_cache(result, cancer_site, year)
        return result

    def get_all_cancer_sites(self) -> list[str]:
        """Return all known SEER cancer site names."""
        return sorted(_SITE_TO_URL_SLUG.keys())

    def normalize_condition_llm(self, condition: str) -> str | None:
        """LLM fallback to map free-text condition to SEER site.

        Only called when static + fuzzy match fail. Cached per condition string.
        """
        # Check LLM cache
        cache_path = self.cache_dir / "llm_condition_map.json"
        cache: dict[str, str | None] = {}
        if cache_path.exists():
            try:
                cache = json.loads(cache_path.read_text())
            except (json.JSONDecodeError, OSError):
                pass

        condition_key = condition.strip().lower()
        if condition_key in cache:
            return cache[condition_key]

        try:
            from trial_data.agents.providers import create_adapter

            adapter = create_adapter("openai")
            valid_sites = ", ".join(sorted(_SITE_TO_URL_SLUG.keys()))
            messages = [
                {
                    "role": "user",
                    "content": (
                        f"Map this clinical condition to the closest NCI SEER cancer site name.\n"
                        f"Condition: {condition}\n"
                        f"Valid SEER sites: {valid_sites}\n\n"
                        f"Respond with ONLY the exact SEER site name, or 'NONE' if no match."
                    ),
                }
            ]
            response = adapter.chat(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.0,
                max_tokens=100,
            )
            result_text = response.choices[0].message.content.strip()
            site = result_text if result_text in _SITE_TO_URL_SLUG else None
        except Exception:
            logger.warning(
                "LLM condition normalization failed for: %s", condition, exc_info=True
            )
            site = None

        # Cache result
        cache[condition_key] = site
        try:
            cache_path.write_text(json.dumps(cache, indent=2))
        except OSError:
            pass

        return site

    # ── Parsing ──

    def _parse_stat_facts(
        self,
        html: str,
        cancer_site: str,
        year: int,
    ) -> CancerEpidemiology | None:
        """Parse SEER Cancer Stat Facts HTML page for key statistics."""
        soup = BeautifulSoup(html, "html.parser")

        new_cases: int | None = None
        deaths: int | None = None
        five_year_survival: float | None = None
        incidence_rate: float | None = None
        mortality_rate: float | None = None
        prevalence: int | None = None
        median_age: float | None = None
        stage_dist: dict[str, float] | None = None

        # The stat facts pages have structured data in various sections.
        # Look for key statistics in the page text.
        text = soup.get_text(separator="\n")

        # New cases: "Estimated New Cases in YYYY: NNN,NNN"
        new_cases_match = re.search(
            r"(?:Estimated\s+)?[Nn]ew\s+[Cc]ases.*?(\d[\d,]+)", text
        )
        if new_cases_match:
            new_cases = _parse_number(new_cases_match.group(1))

        # Deaths: "Estimated Deaths in YYYY: NNN,NNN"
        deaths_match = re.search(
            r"(?:Estimated\s+)?[Dd]eaths.*?(\d[\d,]+)", text
        )
        if deaths_match:
            deaths = _parse_number(deaths_match.group(1))

        # 5-year survival: "5-Year Relative Survival Rate: XX.X%"
        survival_match = re.search(
            r"5[- ][Yy]ear\s+[Rr]elative\s+[Ss]urvival.*?([\d.]+)\s*%", text
        )
        if survival_match:
            five_year_survival = _parse_float(survival_match.group(1))

        # Incidence rate: "Rate of New Cases: XX.X per 100,000"
        incidence_match = re.search(
            r"[Rr]ate\s+of\s+[Nn]ew\s+[Cc]ases.*?([\d.]+)\s*(?:per|/)\s*100", text
        )
        if incidence_match:
            incidence_rate = _parse_float(incidence_match.group(1))

        # Mortality rate: "Death Rate: XX.X per 100,000"
        mortality_match = re.search(
            r"[Dd]eath\s+[Rr]ate.*?([\d.]+)\s*(?:per|/)\s*100", text
        )
        if mortality_match:
            mortality_rate = _parse_float(mortality_match.group(1))

        # Prevalence: "Estimated Prevalence: NNN,NNN"
        prevalence_match = re.search(
            r"[Pp]revalence.*?(\d[\d,]+)", text
        )
        if prevalence_match:
            prevalence = _parse_number(prevalence_match.group(1))

        # Median age: "Median Age at Diagnosis: XX.X"
        median_age_match = re.search(
            r"[Mm]edian\s+[Aa]ge\s+at\s+[Dd]iagnosis.*?([\d.]+)", text
        )
        if median_age_match:
            median_age = _parse_float(median_age_match.group(1))

        # Stage distribution: look for localized/regional/distant percentages
        stage_dist = {}
        for stage_name in ("localized", "regional", "distant"):
            stage_match = re.search(
                rf"{stage_name}.*?([\d.]+)\s*%", text, re.IGNORECASE
            )
            if stage_match:
                val = _parse_float(stage_match.group(1))
                if val is not None:
                    stage_dist[stage_name] = round(val / 100.0, 4)
        if not stage_dist:
            stage_dist = None

        # Only return if we parsed at least some data
        if new_cases is None and deaths is None and five_year_survival is None:
            logger.warning("Could not parse any stats from SEER page for %s", cancer_site)
            return None

        return CancerEpidemiology(
            cancer_site=cancer_site,
            indication_mapped=cancer_site,
            year=year,
            new_cases_us=new_cases,
            deaths_us=deaths,
            incidence_rate_per_100k=incidence_rate,
            mortality_rate_per_100k=mortality_rate,
            five_year_survival_pct=five_year_survival,
            prevalence_us=prevalence,
            median_age_at_diagnosis=median_age,
            stage_distribution=stage_dist,
            source="seer",
        )

    # ── Caching ──

    def _cache_key(self, cancer_site: str, year: int) -> str:
        """Generate cache filename for a cancer site + year."""
        safe_name = re.sub(r"[^a-zA-Z0-9]", "_", cancer_site).lower()
        return f"{safe_name}_{year}.json"

    def _load_cache(self, cancer_site: str, year: int) -> CancerEpidemiology | None:
        """Load cached stats if available."""
        path = self.cache_dir / self._cache_key(cancer_site, year)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
            return CancerEpidemiology(**data)
        except (json.JSONDecodeError, OSError, ValueError):
            logger.warning("Failed to load SEER cache: %s", path, exc_info=True)
            return None

    def _save_cache(
        self,
        result: CancerEpidemiology,
        cancer_site: str,
        year: int,
    ) -> None:
        """Save stats to cache."""
        path = self.cache_dir / self._cache_key(cancer_site, year)
        try:
            path.write_text(result.model_dump_json(indent=2))
        except OSError:
            logger.warning("Failed to save SEER cache: %s", path, exc_info=True)

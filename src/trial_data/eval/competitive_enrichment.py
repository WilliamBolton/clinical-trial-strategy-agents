"""Enrich competitor data with MoA, approvals, and revenue/spending.

Adds context that helps the model reason about competitive positioning
for indication expansion decisions.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# Drug name → target/pathway (specific known drugs)
_KNOWN_DRUG_MOA: dict[str, str] = {
    # Checkpoint inhibitors
    "pembrolizumab": "anti-PD-1", "nivolumab": "anti-PD-1",
    "cemiplimab": "anti-PD-1", "dostarlimab": "anti-PD-1",
    "atezolizumab": "anti-PD-L1", "durvalumab": "anti-PD-L1",
    "avelumab": "anti-PD-L1",
    "ipilimumab": "anti-CTLA-4", "tremelimumab": "anti-CTLA-4",
    # HER2
    "trastuzumab": "anti-HER2", "pertuzumab": "anti-HER2",
    "trastuzumab emtansine": "anti-HER2 ADC", "t-dm1": "anti-HER2 ADC",
    "trastuzumab deruxtecan": "anti-HER2 ADC",
    "tucatinib": "HER2 kinase inhibitor", "lapatinib": "HER2/EGFR kinase inhibitor",
    # EGFR
    "erlotinib": "EGFR kinase inhibitor", "gefitinib": "EGFR kinase inhibitor",
    "afatinib": "EGFR kinase inhibitor", "osimertinib": "EGFR kinase inhibitor",
    "cetuximab": "anti-EGFR", "panitumumab": "anti-EGFR",
    "amivantamab": "anti-EGFR/MET bispecific",
    # ALK/ROS1
    "crizotinib": "ALK/ROS1 inhibitor", "alectinib": "ALK inhibitor",
    "ceritinib": "ALK inhibitor", "lorlatinib": "ALK/ROS1 inhibitor",
    "brigatinib": "ALK inhibitor",
    # VEGF/angiogenesis
    "bevacizumab": "anti-VEGF", "ramucirumab": "anti-VEGFR2",
    "sunitinib": "VEGFR/PDGFR multi-kinase inhibitor",
    "sorafenib": "VEGFR/RAF multi-kinase inhibitor",
    "pazopanib": "VEGFR/PDGFR multi-kinase inhibitor",
    "axitinib": "VEGFR inhibitor", "cabozantinib": "VEGFR/MET/AXL inhibitor",
    "lenvatinib": "VEGFR/FGFR multi-kinase inhibitor",
    # BRAF/MEK
    "dabrafenib": "BRAF inhibitor", "vemurafenib": "BRAF inhibitor",
    "encorafenib": "BRAF inhibitor",
    "trametinib": "MEK inhibitor", "cobimetinib": "MEK inhibitor",
    "binimetinib": "MEK inhibitor",
    # CDK
    "palbociclib": "CDK4/6 inhibitor", "ribociclib": "CDK4/6 inhibitor",
    "abemaciclib": "CDK4/6 inhibitor",
    # PARP
    "olaparib": "PARP inhibitor", "rucaparib": "PARP inhibitor",
    "niraparib": "PARP inhibitor", "talazoparib": "PARP inhibitor",
    # BTK
    "ibrutinib": "BTK inhibitor", "acalabrutinib": "BTK inhibitor",
    "zanubrutinib": "BTK inhibitor",
    # BCR-ABL
    "imatinib": "BCR-ABL kinase inhibitor", "dasatinib": "BCR-ABL/SRC kinase inhibitor",
    "nilotinib": "BCR-ABL kinase inhibitor", "bosutinib": "BCR-ABL kinase inhibitor",
    "ponatinib": "BCR-ABL/multi-kinase inhibitor",
    # Proteasome
    "bortezomib": "proteasome inhibitor", "carfilzomib": "proteasome inhibitor",
    "ixazomib": "proteasome inhibitor",
    # Immunomodulatory
    "lenalidomide": "immunomodulatory (cereblon)", "pomalidomide": "immunomodulatory (cereblon)",
    "thalidomide": "immunomodulatory (cereblon)",
    # AR
    "enzalutamide": "androgen receptor inhibitor", "abiraterone": "CYP17 inhibitor",
    "apalutamide": "androgen receptor inhibitor", "darolutamide": "androgen receptor inhibitor",
    # KRAS
    "sotorasib": "KRAS G12C inhibitor", "adagrasib": "KRAS G12C inhibitor",
    # Other
    "navitoclax": "BCL-2/BCL-XL inhibitor", "venetoclax": "BCL-2 inhibitor",
    "sacituzumab govitecan": "anti-Trop-2 ADC",
    "brentuximab vedotin": "anti-CD30 ADC",
    "rituximab": "anti-CD20",
    "obinutuzumab": "anti-CD20",
    "daratumumab": "anti-CD38",
    "elotuzumab": "anti-SLAMF7",
    "savolitinib": "MET inhibitor",
    "capmatinib": "MET inhibitor",
    "tepotinib": "MET inhibitor",
}

# Fallback: drug name suffix → target/pathway
_SUFFIX_MOA: list[tuple[str, str]] = [
    # Specific target suffixes (ordered longest first)
    ("parib", "PARP inhibitor"),
    ("ciclib", "CDK inhibitor"),
    ("rafenib", "RAF/kinase inhibitor"),
    ("metinib", "MET inhibitor"),
    ("zomib", "proteasome inhibitor"),
    ("vedotin", "ADC (antibody-drug conjugate)"),
    ("govitecan", "ADC (antibody-drug conjugate)"),
    ("tansine", "ADC (antibody-drug conjugate)"),
    ("tinib", "kinase inhibitor"),
    ("nib", "kinase inhibitor"),
    ("mide", "immunomodulatory"),
    ("mab", "targeted antibody"),
]


def infer_moa(drug_name: str) -> str:
    """Infer mechanism of action from known drug list or name suffix."""
    name_lower = drug_name.lower().strip()
    # Check known drugs first (target-specific)
    if name_lower in _KNOWN_DRUG_MOA:
        return _KNOWN_DRUG_MOA[name_lower]
    # Check partial match (drug name might have salt/formulation suffix)
    for known, moa in _KNOWN_DRUG_MOA.items():
        if name_lower.startswith(known) or known.startswith(name_lower):
            return moa
    # Fallback to suffix heuristic
    for suffix, moa in _SUFFIX_MOA:
        if name_lower.endswith(suffix):
            return moa
    return ""


def build_drug_moa_map() -> dict[str, str]:
    """Build drug name → MoA mapping from asset configs + heuristics."""
    moa_map: dict[str, str] = {}

    # From our asset configs (authoritative)
    assets_dir = Path("assets")
    if assets_dir.exists():
        for slug in os.listdir(assets_dir):
            af = assets_dir / slug / "asset.json"
            if not af.exists():
                continue
            try:
                a = json.loads(af.read_text())
                moa = a.get("mechanism_of_action", "")
                if moa:
                    for name in [a.get("name", "")] + a.get("synonyms", []):
                        if name:
                            moa_map[name.lower()] = moa
            except (json.JSONDecodeError, KeyError):
                pass

    return moa_map


def load_cms_competitor_spending(cms_dir: Path | None = None) -> dict[str, dict[int, float]]:
    """Load CMS spending data for all drugs (not just ours).

    Returns {brand_name_upper: {year: total_spending}}.
    """
    if cms_dir is None:
        cms_dir = Path("data/external/cms_part_d")

    annual_file = cms_dir / "cms_part_d_annual.csv"
    if not annual_file.exists():
        return {}

    import csv

    spending: dict[str, dict[int, float]] = {}
    with open(annual_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            brand = (row.get("Brnd_Name") or "").strip().upper()
            generic = (row.get("Gnrc_Name") or "").strip().upper()
            for year in range(2019, 2024):
                spend = row.get(f"Tot_Spndng_{year}", "")
                if spend:
                    try:
                        val = float(spend)
                        if brand:
                            spending.setdefault(brand, {})[year] = val
                        if generic:
                            spending.setdefault(generic, {})[year] = val
                    except ValueError:
                        pass

    return spending


def enrich_competitor(
    competitor: dict,
    moa_map: dict[str, str],
    cms_spending: dict[str, dict[int, float]],
    snapshot_year: int | None = None,
) -> dict:
    """Add MoA, approval status hints, and spending to a competitor entry."""
    enriched = dict(competitor)

    # MoA from map or heuristic
    drugs = competitor.get("drugs", [])
    moas = []
    for drug in drugs if isinstance(drugs, list) else [drugs]:
        drug_str = str(drug).strip()
        # Try exact match from our assets
        moa = moa_map.get(drug_str.lower(), "")
        if not moa:
            # Try suffix heuristic
            moa = infer_moa(drug_str)
        if moa and moa not in moas:
            moas.append(moa)
    if moas:
        enriched["moa"] = ", ".join(moas)

    # CMS spending (if available for this drug)
    # Try exact match, then partial match (CMS has "OSIMERTINIB MESYLATE", trials have "Osimertinib")
    for drug in drugs if isinstance(drugs, list) else [drugs]:
        drug_upper = str(drug).strip().upper()
        # Exact match
        if drug_upper in cms_spending:
            year = snapshot_year or 2023
            for y in range(min(year, 2023), 2018, -1):
                if y in cms_spending[drug_upper]:
                    enriched["annual_spending_usd"] = cms_spending[drug_upper][y]
                    enriched["spending_year"] = y
                    break
            break
        # Partial match (drug name is prefix of CMS name)
        for cms_name, years in cms_spending.items():
            if cms_name.startswith(drug_upper) or drug_upper.startswith(cms_name.split()[0]):
                year = snapshot_year or 2023
                for y in range(min(year, 2023), 2018, -1):
                    if y in years:
                        enriched["annual_spending_usd"] = years[y]
                        enriched["spending_year"] = y
                        break
                break

    return enriched

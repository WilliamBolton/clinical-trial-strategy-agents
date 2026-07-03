"""Auto-enrichment for asset initialization.

Discovers sponsor, indication, synonyms, and SEC identifiers from
ClinicalTrials.gov and SEC EDGAR data.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DiscoveredSponsor:
    """Sponsor discovered from CT.gov trials."""

    name: str
    trial_count: int
    total_trials: int


@dataclass
class DiscoveredIndication:
    """Indication discovered from CT.gov trials."""

    name: str
    trial_count: int


@dataclass
class CTGovDiscovery:
    """Aggregated discovery results from ClinicalTrials.gov."""

    sponsor: DiscoveredSponsor | None = None
    indication: DiscoveredIndication | None = None
    suggested_synonyms: list[str] = field(default_factory=list)
    total_studies_searched: int = 0


@dataclass
class SECDiscovery:
    """Discovery results from SEC EDGAR."""

    company_title: str | None = None
    ticker: str | None = None
    cik: str | None = None


def _is_phase2_or_later(phases: list[str]) -> bool:
    """Check if a study's phases include Phase 2 or later."""
    if not phases:
        return False
    for phase in phases:
        p = phase.upper().replace(" ", "")
        if p in ("PHASE2", "PHASE3", "PHASE4", "PHASE2/PHASE3"):
            return True
    return False


def _extract_synonym_candidates(
    drug_name: str,
    interventions: list[dict[str, str]],
) -> list[str]:
    """Extract conservative synonym candidates from intervention names.

    Only returns names that:
    - Come from Drug or Biological interventions
    - Are NOT the drug name itself (or contain it as substring)
    - Are NOT combination names (containing +, /, and, etc.)
    - Appear in at least 2 trials
    - Are reasonably short (<=40 chars)
    """
    drug_lower = drug_name.lower()
    candidates: Counter[str] = Counter()

    for interv in interventions:
        itype = interv.get("type", "")
        iname = interv.get("name", "").strip()

        if not iname:
            continue

        # Only Drug or Biological interventions
        if itype.lower() not in ("drug", "biological"):
            continue

        iname_lower = iname.lower()

        # Skip if it IS the drug name (exact or substring)
        if iname_lower == drug_lower or drug_lower in iname_lower:
            continue

        # Skip combination names
        combo_markers = [" + ", " / ", " and ", " combined with", " plus "]
        if any(marker in iname_lower for marker in combo_markers):
            continue

        # Skip very long names (likely descriptions)
        if len(iname) > 40:
            continue

        candidates[iname] += 1

    # Require 2+ appearances to filter noise
    result = [name for name, count in candidates.most_common() if count >= 2]

    # Deduplicate case-insensitively, keeping the most common casing
    seen_lower: set[str] = set()
    deduped = []
    for name in result:
        if name.lower() not in seen_lower:
            seen_lower.add(name.lower())
            deduped.append(name)

    return deduped[:5]


def discover_from_ctgov(
    drug_name: str,
    collector: Any,
    max_results: int = 200,
) -> CTGovDiscovery:
    """Search CT.gov to discover sponsor, indication, and synonym candidates.

    Searches for the drug name without sponsor filter, filters to Phase 2+
    interventional trials, and identifies the most common lead sponsor
    (the originator company) and primary indication.

    Args:
        drug_name: The drug name to search for.
        collector: A ClinicalTrialsCollector instance.
        max_results: Maximum number of studies to fetch from CT.gov.

    Returns:
        CTGovDiscovery with discovered values (any field may be None).
    """
    sponsor_counts: Counter[str] = Counter()
    condition_counts: Counter[str] = Counter()
    all_interventions: list[dict[str, str]] = []
    phase2_plus_count = 0

    try:
        for study_data, _provenance in collector.search_studies(
            query=drug_name,
            max_results=max_results,
        ):
            protocol = study_data.get("protocolSection", {})
            design = protocol.get("designModule", {})

            # Filter: interventional only
            study_type = design.get("studyType", "")
            if study_type.lower() != "interventional":
                continue

            # Filter: Phase 2+
            phases = design.get("phases", [])
            if not _is_phase2_or_later(phases):
                continue

            phase2_plus_count += 1

            # Tally sponsors
            sponsor_module = protocol.get("sponsorCollaboratorsModule", {})
            lead_sponsor = sponsor_module.get("leadSponsor", {}).get("name")
            if lead_sponsor:
                sponsor_counts[lead_sponsor] += 1

            # Tally conditions
            conditions_module = protocol.get("conditionsModule", {})
            for condition in conditions_module.get("conditions", []):
                condition_counts[condition] += 1

            # Collect interventions for synonym extraction
            arms_module = protocol.get("armsInterventionsModule", {})
            for interv in arms_module.get("interventions", []):
                all_interventions.append(
                    {
                        "type": interv.get("type", ""),
                        "name": interv.get("name", ""),
                    }
                )
    except Exception:
        # CT.gov unreachable or other error — return empty discovery
        return CTGovDiscovery()

    result = CTGovDiscovery(total_studies_searched=phase2_plus_count)

    if sponsor_counts:
        top_sponsor, top_count = sponsor_counts.most_common(1)[0]
        result.sponsor = DiscoveredSponsor(
            name=top_sponsor,
            trial_count=top_count,
            total_trials=phase2_plus_count,
        )

    if condition_counts:
        top_condition, cond_count = condition_counts.most_common(1)[0]
        result.indication = DiscoveredIndication(
            name=top_condition,
            trial_count=cond_count,
        )

    result.suggested_synonyms = _extract_synonym_candidates(
        drug_name, all_interventions
    )

    return result


def discover_sec_info(
    company_name: str,
    collector: Any,
) -> SECDiscovery | None:
    """Search SEC company_tickers.json by company name.

    Args:
        company_name: The company name to search for.
        collector: A SECEdgarCollector instance.

    Returns:
        SECDiscovery with ticker and CIK, or None if not found.
    """
    try:
        result = collector.lookup_by_company_name(company_name)
        if result is None:
            return None
        return SECDiscovery(
            company_title=result["title"],
            ticker=result["ticker"],
            cik=result["cik"],
        )
    except Exception:
        return None


def infer_mechanism_from_labels(
    slug: str,
    layout: Any,
    provider: str = "openai",
    model: str = "gpt-5.4",
) -> dict[str, str | list[str]]:
    """Infer mechanism_of_action, drug_target, drug_class_names from stored drug labels.

    Uses a single LLM call on the drug label text to extract pharmacological
    classification. Cached per drug slug so it only runs once.

    Returns dict with keys: mechanism_of_action, drug_target, drug_class_names
    """
    import hashlib
    import json
    import logging
    from pathlib import Path

    logger = logging.getLogger(__name__)

    # Check cache
    cache_dir = layout.extraction_cache_dir("drug_class_inference")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{slug}.json"

    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text())
        except (json.JSONDecodeError, OSError):
            pass

    # Load drug label text from evidence
    from trial_data.storage.evidence import EvidenceStorage

    evidence_storage = EvidenceStorage(layout)
    evidence_items = evidence_storage.list_all(slug)

    # Find a drug label or FDA document with text
    label_text = None
    for ev in evidence_items:
        if ev.evidence_type.value in ("drug_label", "fda_label", "fda_document"):
            if ev.content_text and len(ev.content_text) > 200:
                label_text = ev.content_text[:20_000]
                break

    if not label_text:
        logger.warning("No drug label text found for %s, cannot infer mechanism", slug)
        return {}

    # Single LLM call
    from trial_data.agents.providers import create_adapter

    adapter = create_adapter(provider)
    prompt = (
        "Extract the drug's pharmacological classification from this label text.\n\n"
        "Return ONLY this JSON:\n"
        '{"mechanism_of_action": "...", "drug_target": "...", '
        '"drug_class_names": ["...", "..."]}\n\n'
        f"Label text:\n{label_text}"
    )

    try:
        text, _ = adapter.call(
            model=model,
            messages=[
                {"role": "system", "content": "Extract drug classification. Return only JSON."},
                {"role": "user", "content": prompt},
            ],
            tools=[],
            temperature=0.0,
            max_tokens=500,
        )

        # Parse JSON from response
        if text:
            text = text.strip()
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1:
                result = json.loads(text[start : end + 1])
                cache_path.write_text(json.dumps(result, indent=2))
                logger.info("Inferred drug class for %s: %s", slug, result)
                return result
    except Exception:
        logger.warning("Failed to infer drug class for %s", slug, exc_info=True)

    return {}

"""Aggregate trial outcomes from all sources into unified summaries.

Merges outcomes from:
- External datasets (CTO, TrialPanorama, TrialBench) via DatasetIngestor
- CT.gov structured results (parsed from resultsSection)
- LLM extraction from documents (FDA reviews, EPARs, publications)

Each source adds signal — no single source is preferred. Where sources disagree,
the aggregator flags discrepancies for review.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from trial_data.models.extraction import (
    AdverseEventEntry,
    ExtractedOutcome,
    TrialOutcomeSummary,
)
from trial_data.models.trial import TrialNormalized
from trial_data.storage.layout import StorageLayout

logger = logging.getLogger(__name__)


def _outcome_label_from_status(trial: TrialNormalized) -> str:
    """Infer a coarse outcome label from trial status."""
    status = trial.overall_status.value.lower()
    if "completed" in status:
        return "completed"
    if "terminated" in status:
        return "terminated"
    if "withdrawn" in status:
        return "withdrawn"
    if "recruiting" in status or "active" in status:
        return "ongoing"
    return "unknown"


def _extract_efficacy_from_results_tables(trial: TrialNormalized) -> list[dict]:
    """Extract key efficacy values from CT.gov results tables."""
    efficacy: list[dict] = []
    for table in trial.results_tables:
        entry: dict = {
            "endpoint": table.measure,
            "type": table.outcome_type,
            "time_frame": table.time_frame,
            "source": "ctgov",
        }

        # Extract group results
        for group in table.groups:
            if group.results:
                r = group.results[0]
                entry[f"value_{group.group_id}"] = r.value
                entry[f"spread_{group.group_id}"] = r.spread

        # Extract statistical analyses
        for analysis in table.analyses:
            if analysis.param_value:
                entry["param_type"] = analysis.param_type
                entry["param_value"] = analysis.param_value
                entry["p_value"] = analysis.p_value
                entry["ci"] = (
                    f"{analysis.ci_pct}% CI: {analysis.ci_lower}-{analysis.ci_upper}"
                    if analysis.ci_lower and analysis.ci_upper
                    else None
                )
                break  # Take first analysis

        efficacy.append(entry)
    return efficacy


def aggregate_outcomes(
    slug: str,
    layout: StorageLayout,
    trials: list[TrialNormalized],
    dataset_outcomes: dict[str, dict] | None = None,
    llm_outcomes: dict[str, list[ExtractedOutcome]] | None = None,
) -> dict[str, TrialOutcomeSummary]:
    """Aggregate outcomes from all sources for all trials.

    Parameters
    ----------
    slug:
        Asset slug.
    layout:
        Storage layout for path resolution.
    trials:
        All normalized trials for the asset.
    dataset_outcomes:
        Merged outcomes from DatasetIngestor.ingest_all().
    llm_outcomes:
        LLM-extracted outcomes keyed by NCT ID.

    Returns
    -------
    Dict mapping NCT ID to TrialOutcomeSummary.
    """
    dataset_outcomes = dataset_outcomes or {}
    llm_outcomes = llm_outcomes or {}

    summaries: dict[str, TrialOutcomeSummary] = {}

    for trial in trials:
        nct_id = trial.nct_id
        sources: list[str] = []

        # Start with trial status
        overall = _outcome_label_from_status(trial)

        # ── CT.gov structured results ──
        key_efficacy: list[dict] = []
        primary_met: bool | None = None

        if trial.has_results and trial.results_tables:
            sources.append("ctgov")
            key_efficacy.extend(_extract_efficacy_from_results_tables(trial))

        # ── External dataset outcomes ──
        ds = dataset_outcomes.get(nct_id, {})
        stock_movement: float | None = None
        news_sentiment: float | None = None

        if ds:
            ds_sources = ds.get("sources", [])
            sources.extend(ds_sources)

            # CTO outcome label
            cto_outcome = ds.get("cto_outcome")
            if cto_outcome and cto_outcome != "unknown":
                if overall in ("completed", "unknown"):
                    overall = cto_outcome

            stock_movement = ds.get("stock_movement_pct")
            news_sentiment = ds.get("news_sentiment")

            # TrialPanorama results
            tp_results = ds.get("trialpanorama_results", [])
            for r in tp_results:
                key_efficacy.append({**r, "source": "trialpanorama"})

            # TrialBench approval
            tb_outcome = ds.get("approval_outcome")
            if tb_outcome:
                if overall in ("completed", "unknown"):
                    overall = "success" if str(tb_outcome) == "1" else "failure"

        # ── LLM-extracted outcomes ──
        llm_results = llm_outcomes.get(nct_id, [])
        adverse_events: list[AdverseEventEntry] = []

        if llm_results:
            sources.append("llm")
            for outcome in llm_results:
                key_efficacy.append(
                    {
                        "endpoint": outcome.endpoint_name,
                        "type": outcome.endpoint_type.value if outcome.endpoint_type else None,
                        "value": outcome.result_value,
                        "unit": outcome.result_unit,
                        "comparator": outcome.comparator,
                        "p_value": outcome.statistical_significance,
                        "ci": outcome.confidence_interval,
                        "source": "llm",
                    }
                )

        # ── Adverse events from datasets ──
        ds_aes = ds.get("adverse_events", [])
        for ae_dict in ds_aes:
            if isinstance(ae_dict, dict):
                try:
                    adverse_events.append(AdverseEventEntry(**ae_dict))
                except Exception:
                    pass

        # ── Cross-check agreement ──
        source_agreement: bool | None = None
        disagreement_notes: str | None = None

        if len(sources) > 1:
            # Check if CTO and TrialBench agree on outcome
            cto_outcome = ds.get("cto_outcome")
            tb_outcome = ds.get("approval_outcome")
            if cto_outcome and tb_outcome:
                tb_label = "success" if str(tb_outcome) == "1" else "failure"
                if cto_outcome == tb_label:
                    source_agreement = True
                else:
                    source_agreement = False
                    disagreement_notes = (
                        f"CTO says {cto_outcome}, TrialBench says {tb_label}"
                    )

        # Deduplicate sources
        sources = list(dict.fromkeys(sources))

        summaries[nct_id] = TrialOutcomeSummary(
            nct_id=nct_id,
            primary_met=primary_met,
            overall_outcome=overall,
            key_efficacy=key_efficacy,
            safety_signals=adverse_events,
            regulatory_outcome=None,  # Will be enriched by FDA data
            approval_date=None,
            stock_movement_pct=stock_movement,
            news_sentiment=news_sentiment,
            sources=sources,
            source_agreement=source_agreement,
            disagreement_notes=disagreement_notes,
        )

    logger.info(
        "Aggregated outcomes for %d trials (%d with data from external sources)",
        len(summaries),
        sum(1 for s in summaries.values() if len(s.sources) > 0),
    )
    return summaries


def save_outcomes(
    slug: str,
    layout: StorageLayout,
    summaries: dict[str, TrialOutcomeSummary],
) -> Path:
    """Save aggregated outcomes to derived data directory."""
    path = layout.trial_outcomes_path(slug)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {nct_id: s.model_dump(mode="json") for nct_id, s in summaries.items()}
    path.write_text(json.dumps(data, indent=2, default=str))
    logger.info("Saved %d trial outcomes to %s", len(summaries), path)
    return path


def load_outcomes(
    slug: str,
    layout: StorageLayout,
) -> dict[str, TrialOutcomeSummary]:
    """Load aggregated outcomes from derived data directory."""
    path = layout.trial_outcomes_path(slug)
    if not path.exists():
        return {}

    data = json.loads(path.read_text())
    return {
        nct_id: TrialOutcomeSummary.model_validate(s)
        for nct_id, s in data.items()
    }

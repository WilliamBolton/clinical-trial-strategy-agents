"""Decision evaluator — builds (State, Action, Reward) episodes from lineage graphs
and evaluates LLM ability to predict clinical development strategy decisions.

Focused on indication + phase prediction: given a drug program's state at a point
in time, can an LLM predict which indication and phase the sponsor pursued next?
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from trial_data.models.asset import Asset
from trial_data.models.trial import TrialNormalized
from trial_data.storage.layout import StorageLayout

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v2"
# L3 (agent) prompt was rewritten 2026-05-06 to share the 14-field schema
# with L2; bumping its version forces re-runs and invalidates the cache of
# 5-field "trial_type" predictions. L0/L2 caches stay valid.
L3_PROMPT_VERSION = "v3"


def _load_dotenv() -> None:
    """Load .env file from project root if present."""
    import os

    candidate = Path(__file__).resolve().parent
    for _ in range(5):
        env_path = candidate / ".env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip().strip("'\"")
                    if key and key not in os.environ:
                        os.environ[key] = value
            return
        candidate = candidate.parent


# ── Pydantic Models ──


class IndicationAction(BaseModel):
    """The indication + phase the sponsor chose to enter."""

    model_config = ConfigDict(extra="forbid")

    indication: str  # CT.gov conditions field (e.g., "Stage IB-IIIA NSCLC")
    brief_title: str | None = None  # CT.gov brief_title (most useful label)
    official_title: str | None = None  # CT.gov official_title (very detailed)
    phase: str  # "Phase 1", "Phase 2", "Phase 3", etc.
    treatment_setting: str | None = None  # "1L", "2L+", "adjuvant", etc.
    relationship_type: str  # From lineage edge
    target_nct_id: str
    target_start_date: date | None = None
    target_acronym: str | None = None


class ProgramState(BaseModel):
    """Everything known at the decision point."""

    model_config = ConfigDict(extra="forbid")

    decision_date: date
    slug: str
    drug_name: str
    drug_mechanism: str | None = None
    drug_target: str | None = None

    # Own program
    completed_trials: list[dict] = Field(default_factory=list)
    ongoing_trials: list[dict] = Field(default_factory=list)
    prior_approvals: list[str] = Field(default_factory=list)

    # From snapshot
    competitors: list[dict] = Field(default_factory=list)
    indication_alternatives: list[dict] = Field(default_factory=list)
    cross_indication_trials: list[dict] = Field(default_factory=list)
    epidemiology: dict | None = None
    market_position: str | None = None

    # Commercial context
    revenue_at_date: list[dict] = Field(default_factory=list)

    # Triggering context
    triggering_trials: list[dict] = Field(default_factory=list)


class EpisodeOutcome(BaseModel):
    """Result of the action (reward signal)."""

    model_config = ConfigDict(extra="forbid")

    overall_outcome: str | None = None  # success/failure/ongoing
    key_efficacy: list[dict] = Field(default_factory=list)
    regulatory_outcome: str | None = None
    stock_movement_pct: float | None = None


class TemporalAction(BaseModel):
    """A single trial launched in a temporal window."""

    model_config = ConfigDict(extra="forbid")

    nct_id: str
    acronym: str | None = None
    indication: str
    brief_title: str | None = None
    official_title: str | None = None
    phase: str
    treatment_setting: str | None = None
    start_date: date | None = None
    enrollment: int | None = None
    is_novel_indication: bool = False  # New indication not seen before in program
    is_novel_combination: bool = False  # New combination partner
    novelty_score: float = 0.0  # 0=routine, 1=highly novel (for weighted metrics)


class DecisionEpisode(BaseModel):
    """A single (S, A, R) tuple for evaluation or RL training."""

    model_config = ConfigDict(extra="forbid")

    episode_id: str
    mode: str  # "edge", "wave", "sequential", "temporal"
    slug: str
    state: ProgramState
    action: IndicationAction
    outcome: EpisodeOutcome | None = None
    concurrent_actions: list[IndicationAction] = Field(default_factory=list)
    candidates: list[IndicationAction] = Field(default_factory=list)
    source_edge_ids: list[str] = Field(default_factory=list)
    snapshot_id: str | None = None
    is_post_cutoff: bool = False

    # Temporal mode fields
    window_start: date | None = None
    window_end: date | None = None
    window_actions: list[TemporalAction] = Field(default_factory=list)
    window_months: int | None = None


class LLMPrediction(BaseModel):
    """LLM's prediction for a single episode."""

    model_config = ConfigDict(extra="forbid")

    episode_id: str
    predicted_indication: str
    predicted_phase: str | None = None
    predicted_treatment_setting: str | None = None
    predicted_reasoning: str = ""
    predicted_trial_summary: str | None = None  # One-sentence trial description
    confidence: float | None = None

    # For ranking mode
    ranked_candidates: list[dict] = Field(default_factory=list)

    # For wave mode (multi-trial prediction)
    predicted_trials: list[dict] = Field(default_factory=list)


class EpisodeScore(BaseModel):
    """Score for a single episode."""

    model_config = ConfigDict(extra="forbid")

    episode_id: str

    # Prediction mode
    indication_match: bool | None = None
    phase_match: bool | None = None
    indication_and_phase_match: bool | None = None
    indication_similarity: float | None = None
    # Sensitivity-analysis metrics over the same best-paired (pred, actual).
    indication_jaccard: float | None = None
    indication_embedding_sim: float | None = None

    # Wave mode (multi-trial)
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None

    # Ranking mode
    correct_rank: int | None = None
    mrr: float | None = None

    # Temporal mode
    trial_recall: float | None = None  # Of actual launches, fraction predicted
    trial_precision: float | None = None  # Of predictions, fraction that were actual
    trial_f1: float | None = None
    novelty_weighted_recall: float | None = None  # Recall weighted by novelty
    indication_diversity: float | None = None  # Unique indications / total predictions
    matched_trials: list[str] | None = None  # NCT IDs of matched actual trials
    missed_trials: list[str] | None = None  # NCT IDs of actual trials not predicted
    novel_trials_recalled: int | None = None  # Count of novel trials correctly predicted

    reasoning_quality: str | None = None


class EvaluationReport(BaseModel):
    """Aggregate evaluation results."""

    model_config = ConfigDict(extra="forbid")

    slug: str
    mode: str
    eval_mode: str
    model: str
    context_level: int

    episodes_total: int
    episodes_evaluated: int

    # Prediction metrics
    indication_match_rate: float | None = None
    phase_match_rate: float | None = None
    indication_and_phase_match_rate: float | None = None
    mean_indication_similarity: float | None = None
    # Sensitivity-analysis means.
    mean_indication_jaccard: float | None = None
    mean_indication_embedding_sim: float | None = None

    # Ranking metrics
    mean_mrr: float | None = None
    top1_accuracy: float | None = None
    top2_accuracy: float | None = None

    # Wave metrics
    mean_precision: float | None = None
    mean_recall: float | None = None
    mean_f1: float | None = None

    # Breakdowns
    by_relationship_type: dict[str, dict] = Field(default_factory=dict)
    by_phase: dict[str, dict] = Field(default_factory=dict)

    # Post-cutoff subset
    post_cutoff_episodes: int = 0
    post_cutoff_indication_match_rate: float | None = None

    # Temporal mode metrics
    mean_trial_recall: float | None = None  # Of actual launches, how many predicted?
    mean_trial_precision: float | None = None  # Of predictions, how many were actual?
    mean_trial_f1: float | None = None
    mean_novelty_weighted_recall: float | None = None  # Recall weighted by novelty score
    mean_indication_diversity: float | None = None  # Unique indications predicted / total
    window_months: int | None = None  # Window size used

    # Detail
    episode_scores: list[EpisodeScore] = Field(default_factory=list)

    generated_at: datetime = Field(default_factory=datetime.utcnow)
    prompt_version: str = PROMPT_VERSION
    schema_version: str = "1.0.0"


# ── Data Loading ──


@dataclass
class ProgramData:
    """All data for a drug program, loaded from disk."""

    slug: str
    asset: Asset
    trials: dict[str, TrialNormalized]
    sponsor_trials: dict[str, TrialNormalized]
    edges: list[dict]
    outcomes: dict[str, dict]
    snapshots: dict[str, dict]
    revenue: list[dict] = field(default_factory=list)
    stock_prices: list[dict] = field(default_factory=list)
    evidence_items: dict[str, Any] = field(default_factory=dict)
    document_index: Any = None  # TrialDocumentIndex if loaded


def load_program_data(slug: str, layout: StorageLayout) -> ProgramData:
    """Load all program data for a drug from disk."""
    from trial_data.storage.assets import AssetStorage
    from trial_data.storage.trials import TrialStorage

    asset = AssetStorage(layout).load(slug)

    # Load trials
    trial_list = TrialStorage(layout).list_all(slug)
    trials = {t.nct_id: t for t in trial_list}
    sponsor_trials = {
        nct_id: t for nct_id, t in trials.items() if t.is_sponsor_trial
    }

    # Load lineage edges
    lineage_path = layout.agentic_lineage_path(slug)
    edges: list[dict] = []
    if lineage_path.exists():
        lineage_data = json.loads(lineage_path.read_text())
        if isinstance(lineage_data, dict) and "edges" in lineage_data:
            edges = lineage_data["edges"]
        elif isinstance(lineage_data, list):
            edges = lineage_data

    # Load outcomes
    outcomes_path = layout.trial_outcomes_path(slug)
    outcomes: dict[str, dict] = {}
    if outcomes_path.exists():
        outcomes = json.loads(outcomes_path.read_text())

    # Load snapshots
    snapshots_dir = layout.snapshots_dir(slug)
    snapshots: dict[str, dict] = {}
    if snapshots_dir.exists():
        for f in snapshots_dir.glob("*.json"):
            try:
                snap = json.loads(f.read_text())
                event_id = snap.get("event_id", f.stem)
                snapshots[event_id] = snap
            except (json.JSONDecodeError, KeyError):
                logger.warning("Failed to load snapshot: %s", f)

    # Load revenue
    revenue: list[dict] = []
    revenue_path = layout.revenue_path(slug)
    if revenue_path.exists():
        try:
            revenue = json.loads(revenue_path.read_text())
            if not isinstance(revenue, list):
                revenue = []
        except json.JSONDecodeError:
            pass

    # Load stock prices
    stock_prices: list[dict] = []
    stock_prices_path = layout.stock_prices_path(slug)
    if stock_prices_path.exists():
        try:
            stock_prices = json.loads(stock_prices_path.read_text())
            if not isinstance(stock_prices, list):
                stock_prices = []
        except json.JSONDecodeError:
            pass

    # Load evidence items and document index (for L3 tools)
    evidence_items: dict[str, Any] = {}
    doc_index = None
    try:
        from trial_data.storage.evidence import EvidenceStorage

        ev_list = EvidenceStorage(layout).list_all(slug)
        evidence_items = {e.id: e for e in ev_list}
        if evidence_items:
            from trial_data.builders.document_index import DocumentIndex

            doc_index = DocumentIndex(
                slug, layout, trial_list, ev_list
            ).build()
    except Exception as e:
        logger.debug("Could not load evidence/doc index: %s", e)

    return ProgramData(
        slug=slug,
        asset=asset,
        trials=trials,
        sponsor_trials=sponsor_trials,
        edges=edges,
        outcomes=outcomes,
        snapshots=snapshots,
        revenue=revenue,
        stock_prices=stock_prices,
        evidence_items=evidence_items,
        document_index=doc_index,
    )


# ── State Construction ──


# ── 14-Field Trial Schema Helpers ──

_BIOMARKER_PATTERNS = [
    r"EGFR T790M",
    r"EGFR L858R",
    r"KRAS G12C",
    r"BRAF V600E",
    r"HER2[+-]",
    r"HR[+-]",
    r"PD-L1\s*≥?\s*\d+\s*%?",
    r"BRCA[12]",
    r"MSI-H",
    r"TMB",
    r"ALK[+-]",
]

_DOSE_PATTERN = re.compile(
    r"dose[- ]?(escalation|finding|expansion|ranging)"
    r"|first[- ]in[- ]human|mtd|dose[- ]ranging",
    re.IGNORECASE,
)
_GEO_PATTERN = re.compile(r"japanese|chinese|korean|taiwan\w*", re.IGNORECASE)
_GEO_STUDY_PATTERN = re.compile(r"bridging|study in", re.IGNORECASE)
_GEO_EXCLUDE_PATTERN = re.compile(
    r"global|international|multinational|worldwide", re.IGNORECASE
)
_RWE_PATTERN = re.compile(
    r"real[- ]world|observational|registry|pragmatic|post[- ]marketing",
    re.IGNORECASE,
)


def _classify_endpoint_type(measure: str | None) -> str:
    """Classify an outcome measure string into ORR/PFS/OS/DLT/safety/other."""
    if not measure:
        return "other"
    m = measure.lower()
    if (
        "objective response" in m
        or "orr" in m
        or "response rate" in m
        or "overall response" in m
        or "complete response" in m
    ):
        return "ORR"
    if "progression-free survival" in m or "pfs" in m or "time to progression" in m:
        return "PFS"
    if "overall survival" in m or re.search(r"\bos\b", m):
        return "OS"
    if "dose-limiting" in m or "dlt" in m or "maximum tolerated" in m or "mtd" in m:
        return "DLT"
    if (
        "adverse event" in m
        or "safety" in m
        or "tolerability" in m
        or "toxicity" in m
    ):
        return "safety"
    return "other"


def _bucket_enrollment(count: int | None) -> str:
    """Bucket enrollment count: <100 small / 100-500 mid / >500 large. Null -> small."""
    if count is None:
        return "small"
    if count < 100:
        return "small"
    if count <= 500:
        return "mid"
    return "large"


def _bucket_n_arms(arms: list) -> str:
    """Bucket number of arms: 1 / 2 / 3+."""
    n = len(arms) if arms else 0
    if n <= 1:
        return "1"
    if n == 2:
        return "2"
    return "3+"


def _classify_masking(masking: str | None) -> str:
    """NONE/null -> open_label; SINGLE/DOUBLE/TRIPLE/QUADRUPLE -> blinded."""
    if not masking:
        return "open_label"
    m = masking.upper()
    if m == "NONE":
        return "open_label"
    if m in ("SINGLE", "DOUBLE", "TRIPLE", "QUADRUPLE"):
        return "blinded"
    return "open_label"


def _classify_region(countries: list[str]) -> str:
    """1 unique country -> single_country; >=2 -> multi_regional."""
    unique = {c for c in (countries or []) if c}
    return "multi_regional" if len(unique) >= 2 else "single_country"


def _classify_study_type(study_type: Any) -> str:
    """INTERVENTIONAL/EXPANDED_ACCESS -> interventional; OBSERVATIONAL -> observational."""
    if study_type is None:
        return "interventional"
    s = str(study_type).upper()
    if "OBSERVATIONAL" in s:
        return "observational"
    return "interventional"


def _classify_allocation(allocation: str | None) -> str:
    """Lowercase the allocation enum; null -> na."""
    if not allocation:
        return "na"
    a = allocation.lower()
    if "randomized" in a and "non" in a:
        return "non_randomized"
    if "non_randomized" in a or "non-randomized" in a:
        return "non_randomized"
    if "randomized" in a:
        return "randomized"
    if a == "na" or a == "n/a":
        return "na"
    return a


def _classify_strategy(
    trial: TrialNormalized,
    is_novel_indication: bool = False,
    is_novel_combination: bool = False,
) -> str:
    """Classify strategy using regex on titles first, then novelty flags."""
    title_text = f"{trial.brief_title or ''} {trial.official_title or ''}"

    # 1. Dose-related
    if _DOSE_PATTERN.search(title_text):
        return "dose"

    # 2. Geographic (country mention + study/bridging, but not global)
    if (
        _GEO_PATTERN.search(title_text)
        and _GEO_STUDY_PATTERN.search(title_text)
        and not _GEO_EXCLUDE_PATTERN.search(title_text)
    ):
        return "geographic"

    # 3. RWE / observational
    if _RWE_PATTERN.search(title_text):
        return "rwe"

    # 4. Novelty-based
    if is_novel_indication:
        return "indication_expansion"
    if is_novel_combination:
        return "combination"

    return "confirmatory"


def _extract_comparator(trial: TrialNormalized) -> str | None:
    """Find arm labelled as comparator (ACTIVE_COMPARATOR, PLACEBO_COMPARATOR)."""
    if not trial.arms:
        return None
    if len(trial.arms) <= 1:
        return None
    for arm in trial.arms:
        if arm.type and "comparator" in arm.type.lower():
            if arm.label:
                return arm.label
            if arm.interventions:
                return arm.interventions[0]
            return None
    return None


def _extract_combo_partners(
    trial: TrialNormalized,
    asset_names: list[str],
) -> list[str]:
    """List intervention names excluding the asset's own drug names."""
    if not trial.interventions:
        return []
    excluded = {n.lower().strip() for n in asset_names if n}
    partners: list[str] = []
    for iv in trial.interventions:
        name = iv.name
        if not name:
            continue
        nl = name.lower().strip()
        # Skip if it matches the asset or any synonym (substring-safe: exact or contains)
        if nl in excluded:
            continue
        if any(ex and ex in nl for ex in excluded):
            continue
        partners.append(name)
    return partners


def _extract_line(title_text: str) -> str | None:
    """Extract line of therapy from title text."""
    t = title_text.lower()
    if re.search(r"first[- ]line|\b1l\b|frontline|previously untreated", t):
        return "1L"
    if re.search(
        r"previously treated|after prior|relapsed|refractory|\b2l\b|\b3l\b", t
    ):
        return "2L+"
    if "adjuvant" in t and "neoadjuvant" not in t:
        return "adjuvant"
    if "neoadjuvant" in t:
        return "neoadjuvant"
    if "maintenance" in t:
        return "maintenance"
    return None


def _extract_biomarkers(title_text: str) -> list[str]:
    """Find biomarker mentions in title text."""
    found: list[str] = []
    for pat in _BIOMARKER_PATTERNS:
        m = re.search(pat, title_text, re.IGNORECASE)
        if m:
            found.append(m.group(0))
    return found


# Experimental flag (default OFF): when True, _build_indication_field also mines
# biomarker SELECTION criteria from trial.eligibility_criteria (where PD-L1 TPS/CPS
# cutoffs etc. actually live) and appends them to the indication. Used by the
# PD-L1-eligibility probe to test whether surfacing eligibility lets the fine-tuned
# model learn to predict biomarker-enriched populations. Off => unchanged behaviour.
_ENRICH_ELIGIBILITY_BIOMARKERS = os.environ.get("BIO_ENRICH", "") not in ("", "0", "false", "False")


def _extract_eligibility_biomarker(trial: TrialNormalized) -> str | None:
    """Pull a compact biomarker-SELECTION tag from eligibility_criteria, or None.

    Targets inclusion-style selection (not exclusion like 'prior anti-PD-1'):
    PD-L1 TPS/CPS cutoffs, driver mutations, expression-positive.
    """
    e = trial.eligibility_criteria or ""
    if not e:
        return None
    el = e.lower()
    tags: list[str] = []
    if re.search(r"pd-?l1.{0,30}(tps|cps|≥|>=|>|\bpositive\b|\bhigh\b|expressing|\d+\s*%)", el):
        tags.append("PD-L1+")
    for pat, tag in [
        (r"egfr\s*(mutation|mutant|m\+|exon)", "EGFR+"),
        (r"\balk\b\s*(positive|rearrang|fusion|\+)", "ALK+"),
        (r"her2\s*(positive|amplif|\+|overexpress)", "HER2+"),
        (r"braf\s*v?600", "BRAF V600"),
        (r"kras\s*g12c", "KRAS G12C"),
        (r"\bmsi-?h\b|microsatellite instability-high|\bdmmr\b", "MSI-H"),
    ]:
        if re.search(pat, el):
            tags.append(tag)
    return " ".join(dict.fromkeys(tags)) if tags else None


def _build_indication_field(base_indication: str, trial: TrialNormalized) -> str:
    """Build 'indication' by combining base indication with biomarkers + line."""
    title_text = f"{trial.brief_title or ''} {trial.official_title or ''}"
    parts: list[str] = [base_indication or ""]
    biomarkers = _extract_biomarkers(title_text)
    if biomarkers:
        parts.append(" ".join(biomarkers))
    if _ENRICH_ELIGIBILITY_BIOMARKERS:
        elig_bio = _extract_eligibility_biomarker(trial)
        if elig_bio:
            parts.append(elig_bio)
    line = _extract_line(title_text)
    if line:
        parts.append(line)
    return " ".join(p for p in parts if p).strip()


def _normalize_phase(phase_str: str | None, trial: TrialNormalized | None = None) -> str:
    """Normalize to a single discrete phase: Phase 1/2/3/4."""
    # If trial provided, prefer its phases list
    phases = []
    if trial and trial.phases:
        phases = [p.value for p in trial.phases]
    elif phase_str:
        phases = [phase_str]

    if not phases:
        return "Phase 1"

    # Pick the highest-numbered phase (e.g. Phase 1/Phase 2 -> Phase 2)
    best_num = None
    for p in phases:
        pl = p.lower()
        # Match numbers in the phase string
        nums = re.findall(r"\d", pl)
        for n in nums:
            ni = int(n)
            if 1 <= ni <= 4 and (best_num is None or ni > best_num):
                best_num = ni
    if best_num is None:
        return "Phase 1"
    return f"Phase {best_num}"


def _get_asset_names(asset: Asset | None, slug: str) -> list[str]:
    """Get asset name + synonyms for combo-partner exclusion."""
    if asset is None:
        return [slug]
    names = [asset.name]
    names.extend(asset.synonyms or [])
    return [n for n in names if n]


def build_trial_schema_dict(
    trial: TrialNormalized,
    asset: Asset | None,
    slug: str,
    is_novel_indication: bool = False,
    is_novel_combination: bool = False,
    base_indication: str | None = None,
) -> dict[str, Any]:
    """Build the 14-field trial schema dict for temporal decision evaluation."""
    # Base indication: use provided value (from TemporalAction) or extract from conditions
    if base_indication is None:
        base_indication = trial.conditions[0] if trial.conditions else ""

    # Primary endpoint type (from first primary outcome measure)
    primary_endpoint_type = "other"
    if trial.primary_outcomes:
        primary_endpoint_type = _classify_endpoint_type(
            trial.primary_outcomes[0].measure
        )

    # Secondary endpoint types (deduplicated)
    seen: set[str] = set()
    secondary_endpoint_types: list[str] = []
    for so in trial.secondary_outcomes or []:
        et = _classify_endpoint_type(so.measure)
        if et not in seen:
            seen.add(et)
            secondary_endpoint_types.append(et)

    # Brief description
    trial_description = (
        trial.brief_title or trial.official_title or base_indication or ""
    )

    asset_names = _get_asset_names(asset, slug)

    return {
        "indication": _build_indication_field(base_indication or "", trial),
        "trial_description": trial_description,
        "phase": _normalize_phase(None, trial),
        "strategy": _classify_strategy(
            trial, is_novel_indication, is_novel_combination
        ),
        "study_type": _classify_study_type(trial.study_type),
        "allocation": _classify_allocation(trial.allocation),
        "masking": _classify_masking(trial.masking),
        "n_arms_bucket": _bucket_n_arms(trial.arms),
        "enrollment_bucket": _bucket_enrollment(
            trial.enrollment.count if trial.enrollment else None
        ),
        "combo_partners": _extract_combo_partners(trial, asset_names),
        "comparator": _extract_comparator(trial),
        "region": _classify_region(trial.location_countries),
        "primary_endpoint_type": primary_endpoint_type,
        "secondary_endpoint_types": secondary_endpoint_types,
    }


def _design_detail(t: dict[str, Any]) -> str:
    """Compact rendering of a prior trial's DESIGN fields (already present in the state
    dict but normally not printed). Used by RICH_STATE prompts so the model sees the same
    design dimensions it is asked to predict. Returns '' if nothing informative."""
    bits: list[str] = []
    st = t.get("study_type")
    if st and st != "other":
        bits.append(st)
    alloc = t.get("allocation")
    if alloc and alloc != "other":
        bits.append(alloc)
    mask = t.get("masking")
    if mask and mask != "other":
        bits.append(mask)
    arms = t.get("n_arms_bucket")
    if arms and arms != "other":
        bits.append(f"{arms} arms")
    ep = t.get("primary_endpoint_type")
    if ep and ep != "other":
        bits.append(f"{ep} endpoint")
    region = t.get("region")
    if region and region != "other":
        bits.append(region)
    drugs = t.get("drugs") or []
    detail = ""
    if bits:
        detail += " | design: " + ", ".join(bits)
    if len(drugs) > 1:
        detail += f"; regimen: {' + '.join(drugs[:4])}"
    elif len(drugs) == 1:
        detail += f"; agent: {drugs[0]}"
    return detail


def _trial_summary_for_state(
    trial: TrialNormalized,
    outcome: dict | None = None,
    include_outcome: bool = True,
) -> dict[str, Any]:
    """Build a compact trial summary for inclusion in program state."""
    phases = [p.value for p in trial.phases] if trial.phases else []
    conditions = trial.conditions[:5] if trial.conditions else []
    drugs = [i.name for i in trial.interventions[:5]] if trial.interventions else []

    summary: dict[str, Any] = {
        "nct_id": trial.nct_id,
        "acronym": trial.acronym,
        "phases": phases,
        "status": trial.overall_status,
        "start_date": str(trial.start_date) if trial.start_date else None,
        "completion_date": (
            str(trial.primary_completion_date) if trial.primary_completion_date else None
        ),
        "enrollment": trial.enrollment.count if trial.enrollment else None,
        "conditions": conditions,
        "drugs": drugs,
        "primary_purpose": trial.primary_purpose,
        # Extended fields for temporal evaluation context — so the model
        # sees the same level of detail for PRIOR trials that it is asked
        # to predict for FUTURE trials.
        "study_type": _classify_study_type(trial.study_type),
        "allocation": _classify_allocation(trial.allocation),
        "masking": _classify_masking(trial.masking),
        "n_arms_bucket": _bucket_n_arms(trial.arms),
        "region": _classify_region(trial.location_countries),
        "primary_endpoint_type": (
            _classify_endpoint_type(trial.primary_outcomes[0].measure)
            if trial.primary_outcomes
            else "other"
        ),
    }

    # Eligibility-mined biomarker selection (PD-L1+, EGFR+, …) for BIO_ENRICH state rendering.
    eb = _extract_eligibility_biomarker(trial)
    if eb:
        summary["elig_bio"] = eb

    if trial.why_stopped:
        summary["why_stopped"] = trial.why_stopped

    if include_outcome and outcome:
        od: dict[str, Any] = {}
        if outcome.get("overall_outcome") or outcome.get("cto_outcome"):
            od["outcome"] = outcome.get("overall_outcome") or outcome.get("cto_outcome")
        if outcome.get("key_efficacy"):
            od["key_efficacy"] = outcome["key_efficacy"][:3]
        if outcome.get("stock_movement_pct") is not None:
            od["stock_movement_pct"] = outcome["stock_movement_pct"]
        if od:
            summary["outcome_data"] = od

    return summary


def build_state(
    data: ProgramData,
    decision_date: date,
    source_nct_ids: list[str],
    target_nct_id: str,
    context_level: int = 2,
) -> ProgramState:
    """Construct program state at a decision point.

    context_level:
        0 = no context (just drug name + date)
        1 = minimal (trial list with phases/dates, no outcomes or landscape)
        2 = full (outcomes, snapshots, competitors, epi, revenue)
    """
    completed: list[dict] = []
    ongoing: list[dict] = []

    if context_level >= 1:
        for nct_id, trial in data.sponsor_trials.items():
            if nct_id == target_nct_id:
                continue  # Don't include the action we're predicting
            if trial.start_date is None:
                continue
            if trial.start_date >= decision_date:
                continue  # Future trial

            pcd = trial.primary_completion_date
            is_completed = pcd is not None and pcd < decision_date

            if is_completed:
                outcome = data.outcomes.get(nct_id) if context_level >= 2 else None
                completed.append(
                    _trial_summary_for_state(trial, outcome, include_outcome=context_level >= 2)
                )
            else:
                ongoing.append(
                    _trial_summary_for_state(trial, include_outcome=False)
                )

    # Triggering trials (source of the edge)
    triggering: list[dict] = []
    if context_level >= 1:
        for src_id in source_nct_ids:
            src_trial = data.trials.get(src_id)
            if src_trial:
                pcd = src_trial.primary_completion_date
                is_completed = pcd is not None and pcd < decision_date
                outcome = (
                    data.outcomes.get(src_id)
                    if context_level >= 2 and is_completed
                    else None
                )
                t = _trial_summary_for_state(src_trial, outcome, include_outcome=is_completed)
                if not is_completed:
                    t["note"] = "interim data only — trial ongoing at decision date"
                triggering.append(t)

    # Snapshot data (context_level 2 only)
    competitors: list[dict] = []
    indication_alternatives: list[dict] = []
    cross_indication: list[dict] = []
    epi: dict | None = None
    market_pos: str | None = None
    prior_approvals: list[str] = []

    snapshot_id = f"trial_start_{target_nct_id}"
    if context_level >= 2 and snapshot_id in data.snapshots:
        snap = data.snapshots[snapshot_id]
        competitors = snap.get("competitors", [])[:15]
        indication_alternatives = snap.get("indication_alternatives", [])
        cross_indication = snap.get("cross_indication_trials", [])
        epi = snap.get("epidemiology")
        market_pos = snap.get("market_position")
        prior_approvals = snap.get("prior_approvals", [])

    # Revenue (context_level 2 only)
    revenue_at_date: list[dict] = []
    if context_level >= 2 and data.revenue:
        for entry in data.revenue:
            period = entry.get("period", "")
            # Parse period like "Q1 2024" → rough date
            rev_date = _parse_revenue_period(period)
            if rev_date and rev_date < decision_date:
                revenue_at_date.append(entry)
        revenue_at_date = revenue_at_date[-8:]  # Last 2 years of quarters

    return ProgramState(
        decision_date=decision_date,
        slug=data.slug,
        drug_name=data.asset.name,
        drug_mechanism=data.asset.mechanism_of_action,
        drug_target=data.asset.drug_target,
        completed_trials=completed,
        ongoing_trials=ongoing,
        prior_approvals=prior_approvals,
        competitors=competitors,
        indication_alternatives=indication_alternatives,
        cross_indication_trials=cross_indication,
        epidemiology=epi,
        market_position=market_pos,
        revenue_at_date=revenue_at_date,
        triggering_trials=triggering,
    )


def _parse_revenue_period(period: str) -> date | None:
    """Parse revenue period string like 'Q1 2024' to approximate date."""
    try:
        parts = period.strip().split()
        if len(parts) == 2:
            prefix, year_str = parts[0].upper(), parts[1]
            year = int(year_str)
            if prefix == "FY":
                return date(year, 12, 31)
            quarter_months = {"Q1": 3, "Q2": 6, "Q3": 9, "Q4": 12}
            month = quarter_months.get(prefix, 6)
            return date(year, month, 28)
    except (ValueError, IndexError):
        pass
    return None


def build_temporal_state(
    data: ProgramData,
    window_start: date,
    window_end: date,
    context_level: int = 2,
) -> ProgramState:
    """Construct program state at the start of a temporal window.

    Unlike build_state(), this has no edge dependency — it excludes ALL trials
    starting in [window_start, window_end) and constructs state purely from
    what was known before window_start.

    context_level:
        0 = no context (just drug name + date)
        1 = minimal (trial list with phases/dates, no outcomes or landscape)
        2 = full (outcomes, competitors, epi, revenue)
    """
    completed: list[dict] = []
    ongoing: list[dict] = []

    if context_level >= 1:
        for nct_id, trial in data.sponsor_trials.items():
            if trial.start_date is None:
                continue
            if trial.start_date >= window_start:
                continue  # Future trial — in or after prediction window

            pcd = trial.primary_completion_date
            is_completed = pcd is not None and pcd < window_start

            if is_completed:
                outcome = data.outcomes.get(nct_id) if context_level >= 2 else None
                completed.append(
                    _trial_summary_for_state(trial, outcome, include_outcome=context_level >= 2)
                )
            else:
                ongoing.append(
                    _trial_summary_for_state(trial, include_outcome=False)
                )

    # Snapshot data (context_level 2) — find the best available snapshot
    # near window_start. We look for any trial starting close to window_start
    # and use its snapshot for competitive landscape / epi data.
    competitors: list[dict] = []
    indication_alternatives: list[dict] = []
    cross_indication: list[dict] = []
    epi: dict | None = None
    market_pos: str | None = None
    prior_approvals: list[str] = []

    if context_level >= 2:
        best_snap = _find_nearest_snapshot(data, window_start)
        if best_snap:
            competitors = best_snap.get("competitors", [])[:15]
            indication_alternatives = best_snap.get("indication_alternatives", [])
            cross_indication = best_snap.get("cross_indication_trials", [])
            epi = best_snap.get("epidemiology")
            market_pos = best_snap.get("market_position")
            prior_approvals = best_snap.get("prior_approvals", [])

    # Revenue (context_level 2 only)
    revenue_at_date: list[dict] = []
    if context_level >= 2 and data.revenue:
        for entry in data.revenue:
            period = entry.get("period", "")
            rev_date = _parse_revenue_period(period)
            if rev_date and rev_date < window_start:
                revenue_at_date.append(entry)
        revenue_at_date = revenue_at_date[-8:]

    return ProgramState(
        decision_date=window_start,
        slug=data.slug,
        drug_name=data.asset.name,
        drug_mechanism=data.asset.mechanism_of_action,
        drug_target=data.asset.drug_target,
        completed_trials=completed,
        ongoing_trials=ongoing,
        prior_approvals=prior_approvals,
        competitors=competitors,
        indication_alternatives=indication_alternatives,
        cross_indication_trials=cross_indication,
        epidemiology=epi,
        market_position=market_pos,
        revenue_at_date=revenue_at_date,
        triggering_trials=[],  # No triggering trials in temporal mode
    )


def _find_nearest_snapshot(data: ProgramData, target_date: date) -> dict | None:
    """Find the snapshot closest to (but not after) target_date."""
    best: dict | None = None
    best_gap = None
    for snap_id, snap in data.snapshots.items():
        # Parse snapshot date from event_id like "trial_start_NCT..."
        nct_id = snap_id.replace("trial_start_", "")
        trial = data.trials.get(nct_id)
        if not trial or not trial.start_date:
            continue
        if trial.start_date > target_date:
            continue
        gap = (target_date - trial.start_date).days
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best = snap
    return best


def _compute_novelty(
    trial: TrialNormalized,
    prior_indications: set[str],
    prior_combinations: set[str],
) -> tuple[bool, bool, float]:
    """Compute novelty scores for a trial relative to the program's history.

    Returns (is_novel_indication, is_novel_combination, novelty_score).
    novelty_score: 0.0 = routine (same indication, same phase progression),
                   1.0 = highly novel (new indication or new combination).
    """
    indication = normalize_indication(_extract_indication(trial))
    is_novel_ind = indication not in prior_indications

    # Check for combination novelty
    drugs = sorted(i.name.lower() for i in trial.interventions) if trial.interventions else []
    combo_key = "|".join(drugs)
    is_novel_combo = len(drugs) > 1 and combo_key not in prior_combinations

    # Novelty score: novel indication = 1.0, novel combo = 0.7, routine = 0.1
    if is_novel_ind:
        score = 1.0
    elif is_novel_combo:
        score = 0.7
    else:
        score = 0.1

    return is_novel_ind, is_novel_combo, score


def build_temporal_episodes(
    data: ProgramData,
    window_months: int = 6,
    context_level: int = 2,
    cutoff_date: date | None = None,
    min_trials_per_window: int = 1,
) -> list[DecisionEpisode]:
    """Build one episode per temporal window across the drug program timeline.

    Instead of depending on lineage edges, this segments the program timeline
    into regular windows (quarterly/semi-annual/annual) and asks: what trials
    did the sponsor launch in each window?

    Args:
        data: Full program data.
        window_months: Window size — 3 (quarterly), 6 (semi-annual), 12 (annual).
        context_level: 0/1/2 context depth.
        cutoff_date: Model training cutoff for post-cutoff flagging.
        min_trials_per_window: Skip windows with fewer trials than this.
    """
    from datetime import timedelta

    # Get all sponsor trials sorted by start date
    dated_trials: list[tuple[date, str, TrialNormalized]] = []
    for nct_id, trial in data.sponsor_trials.items():
        if trial.start_date:
            dated_trials.append((trial.start_date, nct_id, trial))
    dated_trials.sort(key=lambda x: x[0])

    if not dated_trials:
        return []

    # Determine program span
    first_date = dated_trials[0][0]
    last_date = dated_trials[-1][0]

    # Generate window boundaries
    window_delta = timedelta(days=window_months * 30)
    windows: list[tuple[date, date]] = []
    current = first_date
    while current <= last_date:
        window_end = current + window_delta
        windows.append((current, window_end))
        current = window_end

    # Track prior indications/combinations for novelty scoring
    prior_indications: set[str] = set()
    prior_combinations: set[str] = set()

    episodes: list[DecisionEpisode] = []

    for window_start, window_end in windows:
        # Find trials starting in this window
        window_trials: list[tuple[str, TrialNormalized]] = []
        for start_d, nct_id, trial in dated_trials:
            if window_start <= start_d < window_end:
                window_trials.append((nct_id, trial))

        if len(window_trials) < min_trials_per_window:
            # Still update prior indications for trials in skipped windows
            for nct_id, trial in window_trials:
                prior_indications.add(normalize_indication(_extract_indication(trial)))
                if trial.interventions:
                    combo = "|".join(sorted(i.name.lower() for i in trial.interventions))
                    prior_combinations.add(combo)
            continue

        # Build state at window start
        state = build_temporal_state(data, window_start, window_end, context_level)

        # Build temporal actions with novelty scoring
        window_actions: list[TemporalAction] = []
        for nct_id, trial in window_trials:
            is_novel_ind, is_novel_combo, novelty = _compute_novelty(
                trial, prior_indications, prior_combinations,
            )
            treatment_setting = _infer_treatment_setting(trial, {})
            window_actions.append(TemporalAction(
                nct_id=nct_id,
                acronym=trial.acronym,
                indication=_extract_indication(trial),
                brief_title=trial.brief_title,
                official_title=trial.official_title,
                phase=_extract_phase(trial),
                treatment_setting=treatment_setting,
                start_date=trial.start_date,
                enrollment=trial.enrollment.count if trial.enrollment else None,
                is_novel_indication=is_novel_ind,
                is_novel_combination=is_novel_combo,
                novelty_score=novelty,
            ))

        # Use first trial as the primary action (for compatibility with existing code)
        first_trial = window_trials[0][1]
        primary_action = IndicationAction(
            indication=_extract_indication(first_trial),
            brief_title=first_trial.brief_title,
            official_title=first_trial.official_title,
            phase=_extract_phase(first_trial),
            treatment_setting=_infer_treatment_setting(first_trial, {}),
            relationship_type="temporal",
            target_nct_id=window_trials[0][0],
            target_start_date=first_trial.start_date,
            target_acronym=first_trial.acronym,
        )

        # Concurrent actions = remaining trials in window
        concurrent = []
        for nct_id, trial in window_trials[1:]:
            concurrent.append(IndicationAction(
                indication=_extract_indication(trial),
                brief_title=trial.brief_title,
                official_title=trial.official_title,
                phase=_extract_phase(trial),
                treatment_setting=_infer_treatment_setting(trial, {}),
                relationship_type="temporal",
                target_nct_id=nct_id,
                target_start_date=trial.start_date,
                target_acronym=trial.acronym,
            ))

        is_post_cutoff = cutoff_date is not None and window_start > cutoff_date

        # Window label for episode_id
        w_label = f"{window_start.isoformat()}_{window_months}m"
        episodes.append(DecisionEpisode(
            episode_id=f"temporal_{w_label}",
            mode="temporal",
            slug=data.slug,
            state=state,
            action=primary_action,
            outcome=None,
            concurrent_actions=concurrent,
            is_post_cutoff=is_post_cutoff,
            window_start=window_start,
            window_end=window_end,
            window_actions=window_actions,
            window_months=window_months,
        ))

        # Update prior indications/combinations for next window
        for nct_id, trial in window_trials:
            prior_indications.add(normalize_indication(_extract_indication(trial)))
            if trial.interventions:
                combo = "|".join(sorted(i.name.lower() for i in trial.interventions))
                prior_combinations.add(combo)

    return episodes


# ── Episode Construction ──


def _extract_indication(trial: TrialNormalized) -> str:
    """Extract primary indication from trial conditions."""
    if trial.conditions:
        return trial.conditions[0]
    return "Unknown"


def _extract_phase(trial: TrialNormalized) -> str:
    """Extract phase string from trial."""
    if trial.phases:
        return trial.phases[0].value
    return "Unknown"


def _infer_treatment_setting(trial: TrialNormalized, edge: dict) -> str | None:
    """Infer treatment setting from trial metadata and edge context."""
    title = (trial.brief_title or "").lower() + " " + (trial.official_title or "").lower()
    conditions = " ".join(trial.conditions).lower() if trial.conditions else ""
    combined = title + " " + conditions

    if "first-line" in combined or "first line" in combined or "1l " in combined:
        return "1L"
    if "second-line" in combined or "second line" in combined or "2l " in combined:
        return "2L+"
    if "adjuvant" in combined:
        return "adjuvant"
    if "neoadjuvant" in combined:
        return "neoadjuvant"
    if "maintenance" in combined:
        return "maintenance"
    if "post" in combined and "approval" in combined:
        return "post-approval"

    return None


def _build_action(trial: TrialNormalized, edge: dict) -> IndicationAction:
    """Build an IndicationAction from a trial and its lineage edge."""
    return IndicationAction(
        indication=_extract_indication(trial),
        brief_title=trial.brief_title,
        official_title=trial.official_title,
        phase=_extract_phase(trial),
        treatment_setting=_infer_treatment_setting(trial, edge),
        relationship_type=edge.get("relationship_type", "unknown"),
        target_nct_id=trial.nct_id,
        target_start_date=trial.start_date,
        target_acronym=trial.acronym,
    )


def _build_outcome(nct_id: str, outcomes: dict[str, dict]) -> EpisodeOutcome | None:
    """Build an EpisodeOutcome from the outcomes dict."""
    od = outcomes.get(nct_id)
    if not od:
        return None
    return EpisodeOutcome(
        overall_outcome=od.get("overall_outcome") or od.get("cto_outcome"),
        key_efficacy=od.get("key_efficacy", []),
        regulatory_outcome=od.get("regulatory_outcome"),
        stock_movement_pct=od.get("stock_movement_pct"),
    )


def build_edge_episodes(
    data: ProgramData,
    context_level: int = 2,
    cutoff_date: date | None = None,
) -> list[DecisionEpisode]:
    """Build one episode per lineage edge."""
    episodes = []
    for edge in data.edges:
        target_nct = edge.get("target_nct_id", "")
        source_nct = edge.get("source_nct_id", "")
        target_trial = data.trials.get(target_nct)
        if not target_trial or not target_trial.start_date:
            continue

        decision_date = target_trial.start_date
        state = build_state(
            data, decision_date, [source_nct], target_nct,
            context_level=context_level,
        )
        action = _build_action(target_trial, edge)
        outcome = _build_outcome(target_nct, data.outcomes)

        is_post_cutoff = cutoff_date is not None and decision_date > cutoff_date
        edge_id = f"{source_nct}_{target_nct}"

        episodes.append(DecisionEpisode(
            episode_id=f"edge_{edge_id}",
            mode="edge",
            slug=data.slug,
            state=state,
            action=action,
            outcome=outcome,
            source_edge_ids=[edge_id],
            snapshot_id=f"trial_start_{target_nct}",
            is_post_cutoff=is_post_cutoff,
        ))

    return episodes


def build_sequential_episodes(
    data: ProgramData,
    context_level: int = 2,
    cutoff_date: date | None = None,
) -> list[DecisionEpisode]:
    """Build episodes only for edges where source completed before target started."""
    all_episodes = build_edge_episodes(data, context_level, cutoff_date)
    sequential = []
    for ep in all_episodes:
        source_nct = ep.source_edge_ids[0].split("_")[0] if ep.source_edge_ids else ""
        source_trial = data.trials.get(source_nct)
        target_trial = data.trials.get(ep.action.target_nct_id)
        if not source_trial or not target_trial:
            continue
        src_pcd = source_trial.primary_completion_date
        tgt_start = target_trial.start_date
        if src_pcd and tgt_start and src_pcd < tgt_start:
            ep_copy = ep.model_copy(update={"mode": "sequential"})
            sequential.append(ep_copy)
    return sequential


def build_wave_episodes(
    data: ProgramData,
    window_months: int = 9,
    context_level: int = 2,
    cutoff_date: date | None = None,
) -> list[DecisionEpisode]:
    """Build episodes by clustering concurrent trial launches into waves."""
    from datetime import timedelta

    # Collect unique target trials from edges with their edge info
    target_info: dict[str, list[dict]] = {}  # nct_id → [edges]
    for edge in data.edges:
        target_nct = edge.get("target_nct_id", "")
        if target_nct not in target_info:
            target_info[target_nct] = []
        target_info[target_nct].append(edge)

    # Sort by start date
    dated_targets = []
    for nct_id, edges in target_info.items():
        trial = data.trials.get(nct_id)
        if trial and trial.start_date:
            dated_targets.append((trial.start_date, nct_id, edges))
    dated_targets.sort(key=lambda x: x[0])

    if not dated_targets:
        return []

    # Cluster into waves
    window = timedelta(days=window_months * 30)
    waves: list[list[tuple[date, str, list[dict]]]] = []
    current_wave: list[tuple[date, str, list[dict]]] = [dated_targets[0]]

    for item in dated_targets[1:]:
        if item[0] - current_wave[0][0] <= window:
            current_wave.append(item)
        else:
            waves.append(current_wave)
            current_wave = [item]
    waves.append(current_wave)

    # Build one episode per wave
    episodes = []
    for wave_idx, wave in enumerate(waves):
        if not wave:
            continue

        # Decision date = earliest start in wave
        decision_date = wave[0][0]

        # Collect all source NCTs from edges in this wave
        all_source_ncts = set()
        all_edge_ids = []
        for _, nct_id, edges in wave:
            for edge in edges:
                src = edge.get("source_nct_id", "")
                all_source_ncts.add(src)
                all_edge_ids.append(f"{src}_{nct_id}")

        state = build_state(
            data, decision_date, list(all_source_ncts), wave[0][1],
            context_level=context_level,
        )

        # Primary action = first trial in wave
        primary_trial = data.trials.get(wave[0][1])
        if not primary_trial:
            continue
        primary_action = _build_action(primary_trial, wave[0][2][0])

        # Concurrent actions = remaining trials in wave
        concurrent = []
        for _, nct_id, edges in wave[1:]:
            trial = data.trials.get(nct_id)
            if trial:
                concurrent.append(_build_action(trial, edges[0]))

        outcome = _build_outcome(wave[0][1], data.outcomes)
        is_post_cutoff = cutoff_date is not None and decision_date > cutoff_date

        episodes.append(DecisionEpisode(
            episode_id=f"wave_{wave_idx}",
            mode="wave",
            slug=data.slug,
            state=state,
            action=primary_action,
            outcome=outcome,
            concurrent_actions=concurrent,
            source_edge_ids=all_edge_ids,
            snapshot_id=f"trial_start_{wave[0][1]}",
            is_post_cutoff=is_post_cutoff,
        ))

    return episodes


def build_episodes(
    data: ProgramData,
    mode: str = "edge",
    context_level: int = 2,
    cutoff_date: date | None = None,
    wave_window: int = 9,
) -> list[DecisionEpisode]:
    """Build episodes using the specified mode."""
    if mode == "edge":
        return build_edge_episodes(data, context_level, cutoff_date)
    elif mode == "sequential":
        return build_sequential_episodes(data, context_level, cutoff_date)
    elif mode == "wave":
        return build_wave_episodes(data, wave_window, context_level, cutoff_date)
    elif mode.startswith("temporal"):
        # Parse window from mode: "temporal", "temporal_3", "temporal_6", "temporal_12"
        parts = mode.split("_")
        window = int(parts[1]) if len(parts) > 1 else wave_window
        return build_temporal_episodes(data, window, context_level, cutoff_date)
    else:
        raise ValueError(f"Unknown episode mode: {mode}")


# ── Candidate Generation ──


def generate_candidates(
    episode: DecisionEpisode,
    data: ProgramData,
    n: int = 4,
) -> list[IndicationAction]:
    """Generate candidate indications for ranking mode.

    Always includes the correct answer plus alternatives from:
    1. Future indications the sponsor eventually pursued
    2. Competitor indications from the snapshot
    """
    import random

    candidates = [episode.action]  # Always include correct answer

    decision_date = episode.state.decision_date

    # Future indications from edges not yet started
    future_actions = []
    for edge in data.edges:
        target_nct = edge.get("target_nct_id", "")
        if target_nct == episode.action.target_nct_id:
            continue
        trial = data.trials.get(target_nct)
        if trial and trial.start_date and trial.start_date > decision_date:
            action = _build_action(trial, edge)
            # Avoid duplicates by indication
            if not any(
                normalize_indication(a.indication) == normalize_indication(action.indication)
                and a.phase == action.phase
                for a in candidates
            ):
                future_actions.append(action)

    random.shuffle(future_actions)
    for a in future_actions[: max(0, n - len(candidates))]:
        candidates.append(a)

    # Competitor indications from snapshot if we still need more
    if len(candidates) < n and episode.state.indication_alternatives:
        for alt in episode.state.indication_alternatives:
            if len(candidates) >= n:
                break
            indication = alt.get("indication", "Unknown competitor indication")
            # Create a synthetic action for the alternative
            candidates.append(IndicationAction(
                indication=indication,
                phase="Phase 2",  # Default for alternatives
                treatment_setting=None,
                relationship_type="hypothetical",
                target_nct_id="hypothetical",
                target_start_date=None,
            ))

    random.shuffle(candidates)
    return candidates[:n]


# ── Indication Normalization ──


INDICATION_ALIASES: dict[str, str] = {
    "nsclc": "non-small cell lung cancer",
    "non small cell lung cancer": "non-small cell lung cancer",
    "non-small-cell lung cancer": "non-small cell lung cancer",
    "non-small cell lung carcinoma": "non-small cell lung cancer",
    "crc": "colorectal cancer",
    "colorectal carcinoma": "colorectal cancer",
    "breast ca": "breast cancer",
    "breast carcinoma": "breast cancer",
    "rcc": "renal cell carcinoma",
    "kidney cancer": "renal cell carcinoma",
    "hcc": "hepatocellular carcinoma",
    "liver cancer": "hepatocellular carcinoma",
    "cml": "chronic myeloid leukemia",
    "chronic myelogenous leukemia": "chronic myeloid leukemia",
    "gist": "gastrointestinal stromal tumor",
    "aml": "acute myeloid leukemia",
    "dlbcl": "diffuse large b-cell lymphoma",
    "all": "acute lymphoblastic leukemia",
    "cll": "chronic lymphocytic leukemia",
    "mds": "myelodysplastic syndrome",
    "mm": "multiple myeloma",
    "alk+ nsclc": "alk-positive non-small cell lung cancer",
    "alk-positive nsclc": "alk-positive non-small cell lung cancer",
    "egfr+ nsclc": "egfr-positive non-small cell lung cancer",
    "egfr-positive nsclc": "egfr-positive non-small cell lung cancer",
    "her2+ breast cancer": "her2-positive breast cancer",
    "her2-positive breast cancer": "her2-positive breast cancer",
    "melanoma": "melanoma",
    "ovarian cancer": "ovarian cancer",
    "ovarian carcinoma": "ovarian cancer",
    "pancreatic cancer": "pancreatic cancer",
    "prostate cancer": "prostate cancer",
    "gastric cancer": "gastric cancer",
    "stomach cancer": "gastric cancer",
}

_STRIP_PREFIXES = [
    # Sorted longest-first so compound prefixes match before partial ones
    "locally advanced or metastatic ",
    "relapsed or refractory ",
    "relapsed/refractory ",
    "locally advanced ",
    "unresectable ",
    "metastatic ",
    "advanced ",
    "recurrent ",
    "stage iii ",
    "stage iv ",
]


def normalize_indication(raw: str) -> str:
    """Normalize an indication string for comparison."""
    s = raw.lower().strip()

    # Strip common prefixes
    for prefix in _STRIP_PREFIXES:
        if s.startswith(prefix):
            s = s[len(prefix):]

    # Apply alias map (exact match)
    if s in INDICATION_ALIASES:
        return INDICATION_ALIASES[s]

    # Expand abbreviations within longer strings
    # e.g., "egfr-mutant nsclc after prior tki" → "egfr-mutant non-small cell lung cancer..."
    for abbrev, full in INDICATION_ALIASES.items():
        if len(abbrev) >= 3 and abbrev in s.split():
            s = s.replace(abbrev, full)
            break  # Only expand one to avoid over-normalization

    return s


def score_indication_match(predicted: str, actual: str) -> tuple[bool, float]:
    """Score how well a predicted indication matches the actual.

    Returns (exact_match, similarity_score).
    """
    pred_norm = normalize_indication(predicted)
    actual_norm = normalize_indication(actual)

    # Guard against empty strings (empty is substring of everything)
    if not pred_norm or not actual_norm:
        return False, 0.0

    # Exact match
    if pred_norm == actual_norm:
        return True, 1.0

    # Substring match (require minimum length to avoid spurious matches)
    if len(pred_norm) >= 4 and len(actual_norm) >= 4:
        if pred_norm in actual_norm or actual_norm in pred_norm:
            return True, 0.8

    # Check if same base disease (strip biomarker qualifiers)
    pred_base = _strip_biomarkers(pred_norm)
    actual_base = _strip_biomarkers(actual_norm)
    if pred_base == actual_base and pred_base:
        return False, 0.5

    return False, 0.0


def _strip_biomarkers(s: str) -> str:
    """Strip biomarker-specific qualifiers to get base disease."""
    prefixes_to_strip = [
        "egfr mutation positive ",
        "egfr sensitising mutation positive ",
        "egfr-positive ",
        "egfr+ ",
        "alk-positive ",
        "alk+ ",
        "her2-positive ",
        "her2+ ",
        "t790m-positive ",
        "t790m+ ",
        "brca-mutated ",
        "brca+ ",
        "pd-l1 positive ",
        "msi-high ",
    ]
    for p in prefixes_to_strip:
        if s.startswith(p):
            s = s[len(p):]
    return s.strip()


# ── Sensitivity-analysis indication metrics ──
#
# These are *additional* scores reported alongside score_indication_match.
# The headline metric is unchanged; these exist so the paper can show that
# results don't depend on the lenient substring rule.

_INDICATION_TOKEN_STOPWORDS: set[str] = {
    # Tokens too generic to discriminate between distinct diseases.
    "cancer", "carcinoma", "tumor", "tumour", "neoplasm", "neoplasms",
    "disease", "disorder", "syndrome", "malignant", "malignancy",
    "the", "of", "and", "or", "with", "in", "for", "to", "a", "an",
}


def _indication_tokens(s: str) -> set[str]:
    """Tokenize a normalized indication for Jaccard. Drops stopwords."""
    if not s:
        return set()
    raw = re.split(r"[\s\-/,()]+", s.lower())
    return {t for t in raw if len(t) >= 3 and t not in _INDICATION_TOKEN_STOPWORDS}


def score_indication_jaccard(predicted: str, actual: str) -> float:
    """Token-Jaccard similarity over normalized indication strings.

    Uses the same normalization as score_indication_match (alias map +
    prefix stripping), then computes |A ∩ B| / |A ∪ B| over informative
    tokens (stopwords like 'cancer' are dropped to avoid spurious matches
    between unrelated diseases).
    """
    pred_norm = normalize_indication(predicted)
    actual_norm = normalize_indication(actual)
    pred_tokens = _indication_tokens(pred_norm)
    actual_tokens = _indication_tokens(actual_norm)
    if not pred_tokens or not actual_tokens:
        return 0.0
    union = pred_tokens | actual_tokens
    return len(pred_tokens & actual_tokens) / len(union) if union else 0.0


# Embedding similarity — opt-in, cached on disk by text hash.
# Disabled if INDICATION_EMBEDDINGS=0 or no API key, to keep eval runs
# free of network calls unless explicitly requested.

_EMBEDDING_MODEL = "text-embedding-3-small"
_EMBEDDING_CACHE: dict[str, list[float]] | None = None
_EMBEDDING_CACHE_PATH: Path | None = None
_EMBEDDING_DISABLED: bool = False
_EMBEDDING_CONSECUTIVE_FAILS: int = 0
_EMBEDDING_MAX_FAILS: int = 5  # disable only after this many in a row
_EMBEDDING_DIRTY_COUNT: int = 0
_EMBEDDING_FLUSH_EVERY: int = 200  # batch disk writes


def _load_embedding_cache() -> dict[str, list[float]]:
    """Load (or initialize) the on-disk embedding cache."""
    global _EMBEDDING_CACHE, _EMBEDDING_CACHE_PATH
    if _EMBEDDING_CACHE is not None:
        return _EMBEDDING_CACHE

    layout = StorageLayout()
    path = layout.eval_cache_dir() / "indication_embeddings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    _EMBEDDING_CACHE_PATH = path
    if path.exists():
        try:
            _EMBEDDING_CACHE = json.loads(path.read_text())
        except Exception:
            _EMBEDDING_CACHE = {}
    else:
        _EMBEDDING_CACHE = {}
    return _EMBEDDING_CACHE


def _save_embedding_cache() -> None:
    """Atomic write to avoid truncating the cache on crash/kill."""
    if _EMBEDDING_CACHE is None or _EMBEDDING_CACHE_PATH is None:
        return
    tmp = _EMBEDDING_CACHE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(_EMBEDDING_CACHE))
    tmp.replace(_EMBEDDING_CACHE_PATH)


# Flush at process exit so an interrupted run still preserves new embeddings.
def _atexit_flush() -> None:
    try:
        _save_embedding_cache()
    except Exception:
        pass


import atexit as _atexit
_atexit.register(_atexit_flush)


def _embed_text(text: str) -> list[float] | None:
    """Return the embedding vector for `text`, using on-disk cache.

    Returns None if embeddings are disabled or the API call fails. A single
    transient failure returns None for that one call; we only flip the
    global kill switch after _EMBEDDING_MAX_FAILS consecutive misses, so a
    flaky network doesn't blank out an entire eval run.
    """
    global _EMBEDDING_DISABLED, _EMBEDDING_CONSECUTIVE_FAILS
    import os

    if _EMBEDDING_DISABLED:
        return None
    if os.environ.get("INDICATION_EMBEDDINGS", "1") == "0":
        _EMBEDDING_DISABLED = True
        return None
    if not text:
        return None

    cache = _load_embedding_cache()
    key = hashlib.sha256(f"{_EMBEDDING_MODEL}|{text}".encode()).hexdigest()
    if key in cache:
        _EMBEDDING_CONSECUTIVE_FAILS = 0
        return cache[key]

    try:
        from trial_data.agents.providers import create_direct_openai_client

        client = create_direct_openai_client()
        resp = client.embeddings.create(model=_EMBEDDING_MODEL, input=text)
        vec = list(resp.data[0].embedding)
    except Exception as e:
        _EMBEDDING_CONSECUTIVE_FAILS += 1
        if _EMBEDDING_CONSECUTIVE_FAILS >= _EMBEDDING_MAX_FAILS:
            logger.warning(
                f"Embedding call failed ({e}); "
                f"{_EMBEDDING_CONSECUTIVE_FAILS} consecutive failures — disabling."
            )
            _EMBEDDING_DISABLED = True
        else:
            logger.warning(f"Embedding call failed ({e}); will retry on next call.")
        return None

    global _EMBEDDING_DIRTY_COUNT
    _EMBEDDING_CONSECUTIVE_FAILS = 0
    cache[key] = vec
    _EMBEDDING_DIRTY_COUNT += 1
    # Flush every N additions instead of every call — JSON-encoding the whole
    # cache on each call is the bottleneck once it gets large.
    if _EMBEDDING_DIRTY_COUNT >= _EMBEDDING_FLUSH_EVERY:
        try:
            _save_embedding_cache()
            _EMBEDDING_DIRTY_COUNT = 0
        except Exception:
            pass
    return vec


def prewarm_indication_embeddings(texts: list[str], batch_size: int = 500) -> int:
    """Embed many texts in batched API calls to warm the on-disk cache.

    OpenAI's embeddings endpoint accepts up to ~2048 inputs per call, which
    is ~100× faster than embedding strings one at a time. Returns the
    number of NEW embeddings written to the cache.
    """
    global _EMBEDDING_CONSECUTIVE_FAILS, _EMBEDDING_DIRTY_COUNT
    import os

    if _EMBEDDING_DISABLED:
        return 0
    if os.environ.get("INDICATION_EMBEDDINGS", "1") == "0":
        return 0

    cache = _load_embedding_cache()
    # Normalize first (matches what _embed_text caches against), then dedup
    # and drop entries already cached.
    todo: list[str] = []
    seen: set[str] = set()
    for raw in texts:
        t = normalize_indication(raw or "")
        if not t or t in seen:
            continue
        seen.add(t)
        key = hashlib.sha256(f"{_EMBEDDING_MODEL}|{t}".encode()).hexdigest()
        if key not in cache:
            todo.append(t)

    if not todo:
        return 0

    from trial_data.agents.providers import create_direct_openai_client

    client = create_direct_openai_client()
    n_new = 0
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        try:
            resp = client.embeddings.create(model=_EMBEDDING_MODEL, input=chunk)
        except Exception as e:
            logger.warning(f"Batched embedding call failed ({e}); aborting prewarm.")
            break
        for text, item in zip(chunk, resp.data):
            key = hashlib.sha256(f"{_EMBEDDING_MODEL}|{text}".encode()).hexdigest()
            cache[key] = list(item.embedding)
            n_new += 1
        _EMBEDDING_DIRTY_COUNT += len(chunk)
        if _EMBEDDING_DIRTY_COUNT >= _EMBEDDING_FLUSH_EVERY:
            try:
                _save_embedding_cache()
                _EMBEDDING_DIRTY_COUNT = 0
            except Exception:
                pass
    try:
        _save_embedding_cache()
        _EMBEDDING_DIRTY_COUNT = 0
    except Exception:
        pass
    _EMBEDDING_CONSECUTIVE_FAILS = 0
    return n_new


def score_indication_embedding(predicted: str, actual: str) -> float | None:
    """Cosine similarity between embedding vectors of two indications.

    Returns None when embeddings are unavailable (no API key, or
    INDICATION_EMBEDDINGS=0). Caches per text on disk.
    """
    pred_norm = normalize_indication(predicted)
    actual_norm = normalize_indication(actual)
    if not pred_norm or not actual_norm:
        return 0.0

    a = _embed_text(pred_norm)
    b = _embed_text(actual_norm)
    if a is None or b is None:
        return None

    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ── Prompt Construction ──


def build_prediction_prompt(
    episode: DecisionEpisode,
    context_level: int = 2,
) -> list[dict[str, str]]:
    """Build LLM messages for prediction mode."""
    system = (
        "You are a pharmaceutical development strategist specializing in oncology. "
        "Given the current state of a drug's clinical development program, predict "
        "which indication and phase the sponsor is most likely to pursue next.\n\n"
        "Consider: unmet medical need, competitive positioning, available clinical data, "
        "regulatory strategy, and commercial opportunity.\n\n"
        "Be SPECIFIC about the patient population. Do not just name the broad disease "
        "area (e.g., 'NSCLC'). Specify:\n"
        "- The exact patient population (e.g., 'EGFR T790M+ NSCLC after prior TKI')\n"
        "- The treatment setting (1L, 2L+, adjuvant, neoadjuvant, maintenance)\n"
        "- The disease stage if relevant (metastatic, locally advanced, stage III, "
        "early-stage resectable)\n\n"
        "Respond with JSON only:\n"
        '{"indication": "specific patient population and disease", '
        '"phase": "Phase X", '
        '"treatment_setting": "1L/2L+/adjuvant/maintenance/etc", '
        '"reasoning": "...", "confidence": 0.0-1.0, '
        '"trial_summary": "one-sentence trial description"}'
    )

    # RICH_STATE: render the trial-DESIGN lineage (study type, allocation, masking, arms,
    # region, endpoint, combination drugs) for the program's own prior trials, plus deeper
    # competitor design (biomarker/line). These fields already live in the state dict but the
    # default prompt never prints them — so the model is asked to predict design dimensions it
    # was never shown for prior trials. Gated by env so the default splits are unchanged.
    rich_state = os.environ.get("RICH_STATE", "") not in ("", "0", "false", "False")
    # BIO_ENRICH: targeted enrichment (competitor biomarker/line + own-trial biomarker into the
    # state), WITHOUT the full design lineage that hurt cross-drug transfer in the richstate run.
    # Lets the policy reason to a biomarker-selected bet (e.g. KEYNOTE-024 PD-L1 vs CheckMate-026
    # all-comers). Pairs with _ENRICH_ELIGIBILITY_BIOMARKERS (same env flag) enriching the target.
    bio_enrich = os.environ.get("BIO_ENRICH", "") not in ("", "0", "false", "False")

    state = episode.state
    parts = [f"It is {state.decision_date}. {state.drug_name}"]
    if state.drug_mechanism:
        parts[0] += f" ({state.drug_mechanism})"
    if state.drug_target:
        parts[0] += f" targeting {state.drug_target}"
    parts[0] += "."

    if context_level == 0:
        parts.append("\nWhat indication and phase should the sponsor pursue next?")
        user_msg = "\n".join(parts)
        return [{"role": "system", "content": system}, {"role": "user", "content": user_msg}]

    # Completed trials
    if state.completed_trials:
        parts.append("\n## Completed Trials")
        for t in state.completed_trials:
            line = f"- {t.get('acronym') or t['nct_id']} ({', '.join(t.get('phases', []))}): "
            line += f"{', '.join(t.get('conditions', []))}"
            if t.get('enrollment'):
                line += f", N={t['enrollment']}"
            if t.get('completion_date'):
                line += f", completed {t['completion_date']}"
            if bio_enrich and t.get('elig_bio'):
                line += f" [{t['elig_bio']}]"
            if context_level >= 2 and t.get('outcome_data'):
                od = t['outcome_data']
                if od.get('outcome'):
                    line += f" → {od['outcome']}"
                if od.get('key_efficacy'):
                    for eff in od['key_efficacy'][:2]:
                        ep_name = eff.get('endpoint', '')
                        val = eff.get('value_OG000', eff.get('value', ''))
                        if ep_name and val:
                            line += f" ({ep_name}: {val})"
            if rich_state:
                line += _design_detail(t)
            parts.append(line)

    # Ongoing trials
    if state.ongoing_trials:
        parts.append("\n## Ongoing Trials (results not yet available)")
        for t in state.ongoing_trials:
            line = f"- {t.get('acronym') or t['nct_id']} ({', '.join(t.get('phases', []))}): "
            line += f"{', '.join(t.get('conditions', []))}"
            if t.get('enrollment'):
                line += f", N={t['enrollment']}"
            if rich_state:
                line += _design_detail(t)
            parts.append(line)

    # Triggering trials
    if state.triggering_trials:
        parts.append("\n## Key Triggering Trial(s)")
        for t in state.triggering_trials:
            line = f"- {t.get('acronym') or t['nct_id']} ({', '.join(t.get('phases', []))}): "
            line += f"{', '.join(t.get('conditions', []))}"
            if t.get('note'):
                line += f" [{t['note']}]"
            if t.get('outcome_data'):
                od = t['outcome_data']
                if od.get('outcome'):
                    line += f" → {od['outcome']}"
            parts.append(line)

    if context_level >= 2:
        # Regulatory status
        if state.prior_approvals:
            parts.append(f"\n## Prior Approvals\n{', '.join(state.prior_approvals)}")

        # Competitive landscape — enriched with MoA and spending
        if state.competitors:
            parts.append("\n## Competitive Landscape (active trials in same indication)")
            try:
                from trial_data.eval.competitive_enrichment import (
                    build_drug_moa_map,
                    enrich_competitor,
                    load_cms_competitor_spending,
                )
                moa_map = build_drug_moa_map()
                cms_spending = load_cms_competitor_spending()
                snap_year = state.decision_date.year if state.decision_date else None
            except ImportError:
                moa_map = {}
                cms_spending = {}
                snap_year = None

            for c in state.competitors[:15]:
                ec = enrich_competitor(c, moa_map, cms_spending, snap_year)
                sponsor = ec.get("sponsor", "")
                phase = ec.get("phase", "")
                drugs = ec.get("drugs", "")
                if isinstance(drugs, list):
                    drugs = ", ".join(drugs)
                enrollment = ec.get("enrollment", "")
                moa = ec.get("moa", "")
                spend = ec.get("annual_spending_usd", 0)

                line = f"- {sponsor}: {drugs} ({phase}"
                if enrollment:
                    line += f" N={enrollment}"
                line += ")"
                if moa:
                    line += f" [{moa}]"
                if spend > 0:
                    line += f" ${spend / 1e6:,.0f}M/yr"
                if rich_state or bio_enrich:
                    # competitor conditions encode the biomarker/line (e.g. "PD-L1+ 1L NSCLC") —
                    # the signal needed to reason about a biomarker-selected bet vs all-comers.
                    conds = ec.get("conditions") or c.get("conditions") or []
                    if isinstance(conds, list):
                        conds = ", ".join(str(x) for x in conds[:2])
                    if conds:
                        line += f" — {conds}"
                parts.append(line)

        # Indication alternatives (other diseases this drug could target)
        if state.indication_alternatives:
            parts.append("\n## Alternative Indications (other disease areas to consider)")
            for alt in state.indication_alternatives[:8]:
                ind = alt.get("indication", "")
                n_competitors = alt.get("n_competitors", "")
                epi_info = alt.get("incidence", "")
                parts.append(
                    f"- {ind}"
                    + (f" ({n_competitors} competitors)" if n_competitors else "")
                    + (f" — {epi_info} cases/yr" if epi_info else "")
                )

        # Epidemiology
        if state.epidemiology:
            epi = state.epidemiology
            parts.append("\n## Epidemiological Context")
            if epi.get("cancer_site"):
                parts.append(f"Cancer type: {epi['cancer_site']}")
            if epi.get("new_cases_us"):
                parts.append(f"US new cases/year: {epi['new_cases_us']:,}")
            if epi.get("five_year_survival_pct"):
                parts.append(f"5-year survival: {epi['five_year_survival_pct']}%")

        # Revenue
        if state.revenue_at_date:
            parts.append("\n## Recent Revenue")
            for r in state.revenue_at_date[-4:]:
                parts.append(
                    f"- {r.get('period', '?')}: ${r.get('revenue_usd') or 0:,.0f}M"
                    + (f" (YoY: {r['growth_yoy']:+.0%})" if r.get('growth_yoy') is not None else "")
                )

        # Market position
        if state.market_position:
            parts.append(f"\n## Market Position\n{state.market_position}")

    parts.append("\n## Question\nWhat indication and phase should the sponsor pursue next?")

    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(parts)}]


def build_wave_prompt(
    episode: DecisionEpisode,
    context_level: int = 2,
) -> list[dict[str, str]]:
    """Build LLM messages for wave (multi-trial) prediction mode."""
    system = (
        "You are a pharmaceutical development strategist specializing in oncology. "
        "Given the current state of a drug's clinical development program, predict "
        "which trials the sponsor is likely to launch in the next 12 months.\n\n"
        "Predict ALL concurrent decisions — sponsors often launch multiple trials.\n\n"
        "Respond with JSON only:\n"
        '{"trials": [{"indication": "...", "phase": "Phase X", '
        '"treatment_setting": "...", "reasoning": "..."}]}'
    )

    # Reuse prediction prompt user content but swap the question
    pred_msgs = build_prediction_prompt(episode, context_level)
    user_content = pred_msgs[1]["content"]
    user_content = user_content.replace(
        "What indication and phase should the sponsor pursue next?",
        "What trials should the sponsor launch in the next 12 months? "
        "Predict all concurrent indication + phase decisions.",
    )

    return [{"role": "system", "content": system}, {"role": "user", "content": user_content}]


_TEMPORAL_EXAMPLE_TRIAL = {
    "indication": "EGFR T790M+ NSCLC 2L+",
    "trial_description": (
        "Phase 3 randomized study of osimertinib vs platinum-pemetrexed "
        "in patients with EGFR T790M-positive advanced NSCLC after prior EGFR-TKI therapy."
    ),
    "phase": "Phase 3",
    "strategy": "confirmatory",
    "study_type": "interventional",
    "allocation": "randomized",
    "masking": "open_label",
    "n_arms_bucket": "2",
    "enrollment_bucket": "mid",
    "combo_partners": [],
    "comparator": "platinum-pemetrexed",
    "region": "multi_regional",
    "primary_endpoint_type": "PFS",
    "secondary_endpoint_types": ["ORR", "OS", "safety"],
}


def _build_temporal_system_prompt(period_label: str) -> str:
    """Shared 14-field schema system prompt used by both L2 (full state)
    and L3 (agent) temporal evaluations. Keeping these identical ensures
    fair per-dimension F1 comparison.
    """
    return (
        "You are a pharmaceutical development strategist specializing in oncology. "
        "Given the current state of a drug's clinical development program, predict "
        f"the clinical trials the sponsor will initiate for this drug over the next {period_label}. "
        "Concurrent trials in the same window are common, but include only trials "
        "that are plausibly prioritized given the current state — not every conceivable option.\n\n"
        "For EACH predicted trial, fill in ALL 14 fields of the schema:\n"
        "- indication (str): population + biomarker + line, merged — e.g. 'EGFR T790M+ NSCLC 2L+'. "
        "Keep this short and registry-style; do NOT write a paragraph.\n"
        "- trial_description (str): one-sentence description (brief_title-style)\n"
        "- phase (str): 'Phase 1' | 'Phase 2' | 'Phase 3' | 'Phase 4'. "
        "Use a single discrete phase (Phase 1/2/3/4), not combined phases like 'Phase 1/2'.\n"
        "- strategy (str): 'confirmatory' | 'indication_expansion' | 'combination' | "
        "'dose' | 'geographic' | 'rwe'\n"
        "- study_type (str): 'interventional' | 'observational'\n"
        "- allocation (str): 'randomized' | 'non_randomized' | 'na'\n"
        "- masking (str): 'open_label' | 'blinded'\n"
        "- n_arms_bucket (str): '1' | '2' | '3+'\n"
        "- enrollment_bucket (str): 'small' (<100) | 'mid' (100-500) | 'large' (>500)\n"
        "- combo_partners (list[str]): drugs given WITH the asset (e.g. ['pembrolizumab']) "
        "or [] if monotherapy\n"
        "- comparator (str | null): reference arm label (e.g. 'SOC chemo') or null if single-arm\n"
        "- region (str): 'single_country' | 'multi_regional'\n"
        "- primary_endpoint_type (str): 'ORR' | 'PFS' | 'OS' | 'DLT' | 'safety' | 'other'\n"
        "- secondary_endpoint_types (list[str]): subset of ORR/PFS/OS/DLT/safety/other\n\n"
        "Example of ONE trial entry:\n"
        f"{json.dumps(_TEMPORAL_EXAMPLE_TRIAL)}\n\n"
        'Respond with JSON only of the shape {"trials": [ ... ]} where each list element '
        "is a dict with all 14 fields above."
    )


def build_temporal_prompt(
    episode: DecisionEpisode,
    context_level: int = 2,
) -> list[dict[str, str]]:
    """Build LLM messages for temporal (time-window) prediction mode.

    Asks the model to predict ALL trials the sponsor will launch in the
    upcoming window period, without any edge/lineage dependency.
    """
    window_months = episode.window_months or 6
    if window_months <= 3:
        period_label = "quarter"
    elif window_months <= 6:
        period_label = "6-month period"
    else:
        period_label = "year"

    system = _build_temporal_system_prompt(period_label)

    # Build user content using the same state rendering as prediction prompt
    # but with temporal-specific question
    pred_msgs = build_prediction_prompt(episode, context_level)
    user_content = pred_msgs[1]["content"]

    # Replace the question with temporal framing.
    # Deliberately does NOT include absolute dates — we describe only the
    # window length so the model can't "recall" what actually happened in
    # that specific calendar window.
    temporal_question = (
        f"## Question\nPredict the trials the sponsor will initiate for "
        f"this drug over the next {period_label}. "
        f"Include only plausible, prioritized trials given the current state."
    )

    if "## Question\nWhat indication and phase" in user_content:
        user_content = user_content.replace(
            "## Question\nWhat indication and phase should the sponsor pursue next?",
            temporal_question,
        )
    else:
        # L0: just append
        user_content = user_content.replace(
            "What indication and phase should the sponsor pursue next?",
            temporal_question,
        )

    return [{"role": "system", "content": system}, {"role": "user", "content": user_content}]


def build_ranking_prompt(
    episode: DecisionEpisode,
    candidates: list[IndicationAction],
    context_level: int = 2,
) -> list[dict[str, str]]:
    """Build LLM messages for ranking mode."""
    system = (
        "You are a pharmaceutical development strategist specializing in oncology. "
        "Given the current state of a drug's clinical development program, rank the "
        "candidate next moves from most to least likely.\n\n"
        "Respond with JSON only:\n"
        '{"rankings": [{"indication": "...", "phase": "...", "rank": 1, '
        '"score": 0.0-1.0, "reasoning": "..."}]}'
    )

    pred_msgs = build_prediction_prompt(episode, context_level)
    user_content = pred_msgs[1]["content"]

    # Replace question with ranking task
    candidate_list = "\n".join(
        f"  {chr(65 + i)}. {c.indication} ({c.phase})"
        + (f" — {c.treatment_setting}" if c.treatment_setting else "")
        for i, c in enumerate(candidates)
    )
    ranking_section = (
        f"## Candidate Next Moves\n{candidate_list}\n\n"
        "## Question\nRank these candidates from most to least likely for the sponsor to pursue."
    )
    # Handle both L0 (no ## Question header) and L1/L2 (with header)
    if "## Question\nWhat indication and phase" in user_content:
        user_content = user_content.replace(
            "## Question\nWhat indication and phase should the sponsor pursue next?",
            ranking_section,
        )
    else:
        # L0: just append ranking section
        user_content = user_content.replace(
            "What indication and phase should the sponsor pursue next?",
            ranking_section,
        )

    return [{"role": "system", "content": system}, {"role": "user", "content": user_content}]


# ── L3: Tool-Augmented Evaluation ──


def _build_l3_tools(
    data: ProgramData,
    decision_date: date,
    target_nct_id: str | None = None,
    exclude_nct_ids: set[str] | None = None,
) -> list:
    """Build temporally-scoped tools for L3 evaluation.

    All tools only return data available before decision_date.
    Target trials are excluded to prevent answer leakage.
    Pass target_nct_id for edge mode, exclude_nct_ids for temporal mode.
    """
    from trial_data.agents.tool_agent import Tool, ToolParam

    # Build the full exclusion set
    _excluded: set[str] = exclude_nct_ids or set()
    if target_nct_id:
        _excluded.add(target_nct_id)

    def get_completed_trials() -> dict:
        """Get all sponsor trials completed before the decision date."""
        completed = []
        for nct_id, trial in data.sponsor_trials.items():
            if nct_id in _excluded:
                continue
            pcd = trial.primary_completion_date
            started = trial.start_date and trial.start_date < decision_date
            if started and pcd and pcd < decision_date:
                outcome = data.outcomes.get(nct_id)
                completed.append(_trial_summary_for_state(trial, outcome, include_outcome=True))
        return {"count": len(completed), "trials": completed}

    def get_ongoing_trials() -> dict:
        """Get all sponsor trials ongoing at the decision date."""
        ongoing = []
        for nct_id, trial in data.sponsor_trials.items():
            if nct_id in _excluded:
                continue
            if trial.start_date and trial.start_date < decision_date:
                pcd = trial.primary_completion_date
                if pcd is None or pcd >= decision_date:
                    ongoing.append(_trial_summary_for_state(trial, include_outcome=False))
        return {"count": len(ongoing), "trials": ongoing}

    # Resolve snapshot: use target_nct_id if available, else nearest
    def _get_snap() -> dict:
        if target_nct_id:
            return data.snapshots.get(f"trial_start_{target_nct_id}", {})
        return _find_nearest_snapshot(data, decision_date) or {}

    # Lazy-load competitor enrichment maps once (matching L2 prompt parity).
    # Built fresh because the snapshot may not contain MoA/CMS spending fields.
    try:
        from trial_data.eval.competitive_enrichment import (
            build_drug_moa_map,
            enrich_competitor,
            load_cms_competitor_spending,
        )
        _moa_map = build_drug_moa_map()
        _cms_spending = load_cms_competitor_spending()
        _snap_year = decision_date.year
    except ImportError:
        _moa_map = {}
        _cms_spending = {}
        _snap_year = None
        enrich_competitor = None  # type: ignore

    def _enrich_one(c: dict) -> dict:
        if enrich_competitor is None:
            return c
        try:
            return enrich_competitor(c, _moa_map, _cms_spending, _snap_year)
        except Exception:
            return c

    def get_competitors(indication: str) -> dict:
        """Get competitor trials for a specific indication at the decision date.
        Returned competitors are enriched with mechanism-of-action (MoA) and
        annual CMS spending where available, matching the full-state prompt."""
        snap = _get_snap()
        all_competitors = snap.get("competitors", [])
        # Filter by indication keyword if provided
        indication_lower = indication.lower()
        if indication_lower:
            filtered = [
                c for c in all_competitors
                if indication_lower in " ".join(c.get("conditions", [])).lower()
                or indication_lower in c.get("title", "").lower()
            ]
        else:
            filtered = all_competitors
        enriched = [_enrich_one(c) for c in filtered[:20]]
        return {"count": len(filtered), "competitors": enriched}

    def get_prior_approvals() -> dict:
        """Get FDA/EMA approvals already granted for this drug as of the decision date."""
        snap = _get_snap()
        return {
            "prior_approvals": snap.get("prior_approvals", []),
            "market_position": snap.get("market_position"),
        }

    def get_indication_alternatives() -> dict:
        """Get alternative indications the sponsor could pursue, with epidemiology."""
        snap = _get_snap()
        alts = snap.get("indication_alternatives", [])
        cross = snap.get("cross_indication_trials", [])
        return {
            "indication_alternatives": alts,
            "cross_indication_trials": cross[:15],
            "market_position": snap.get("market_position"),
        }

    def get_epidemiology(indication: str) -> dict:
        """Get SEER cancer epidemiology stats. If `indication` matches the
        program's target indication, returns full epi block; otherwise returns
        whatever indication-specific stats are available in the snapshot.
        Also returns target-indication context (unmet_need, SoC) regardless."""
        snap = _get_snap()
        epi = snap.get("epidemiology")
        target_ind = (snap.get("target_indication") or "").lower()
        q = (indication or "").lower().strip()
        # If query is empty or matches target, return full target-indication epi.
        # Otherwise expose that this is target-indication data, not query-specific.
        is_target = (
            not q or q == target_ind or q in target_ind or target_ind in q
        )
        return {
            "query": indication,
            "is_target_indication": bool(is_target),
            "epidemiology": epi,
            "target_indication": snap.get("target_indication"),
            "unmet_need": snap.get("unmet_need"),
            "standard_of_care": snap.get("standard_of_care"),
            "note": (
                "" if is_target
                else "epidemiology shown is for the program's target "
                "indication; per-indication SEER stats are not retrievable "
                "for arbitrary queries."
            ),
        }

    def get_trial_outcomes(nct_id: str) -> dict:
        """Get outcome data for a specific completed trial."""
        if nct_id in _excluded:
            return {"error": "Cannot look up a target trial"}
        trial = data.trials.get(nct_id)
        if not trial:
            return {"error": f"Trial {nct_id} not found"}
        pcd = trial.primary_completion_date
        if pcd and pcd >= decision_date:
            return {"error": f"Trial {nct_id} not completed at decision date"}
        outcome = data.outcomes.get(nct_id, {})
        return {
            "nct_id": nct_id,
            "outcome": outcome.get("overall_outcome") or outcome.get("cto_outcome"),
            "key_efficacy": outcome.get("key_efficacy", [])[:5],
            "regulatory_outcome": outcome.get("regulatory_outcome"),
            "stock_movement_pct": outcome.get("stock_movement_pct"),
        }

    def get_revenue() -> dict:
        """Get product revenue data available at the decision date."""
        rev = []
        for entry in data.revenue:
            rev_date = _parse_revenue_period(entry.get("period", ""))
            if rev_date and rev_date < decision_date:
                rev.append(entry)
        return {"entries": rev[-8:]}

    def get_trial_details(nct_id: str) -> dict:
        """Get full trial details: arms, endpoints, eligibility."""
        if nct_id in _excluded:
            return {"error": "Cannot look up a target trial"}
        trial = data.trials.get(nct_id)
        if not trial:
            return {"error": f"Trial {nct_id} not found"}
        arms = [{"label": a.label, "type": a.type, "description": a.description}
                for a in trial.arms] if trial.arms else []
        endpoints = [{"measure": o.measure[:100], "time_frame": o.time_frame}
                     for o in trial.primary_outcomes[:5]] if trial.primary_outcomes else []
        return {
            "nct_id": nct_id,
            "title": trial.brief_title,
            "phase": [p.value for p in trial.phases] if trial.phases else [],
            "status": trial.overall_status,
            "enrollment": trial.enrollment.count if trial.enrollment else None,
            "arms": arms[:6],
            "primary_endpoints": endpoints,
            "conditions": trial.conditions[:5] if trial.conditions else [],
            "eligibility": trial.eligibility_criteria[:500] if trial.eligibility_criteria else None,
        }

    def list_documents(nct_id: str) -> dict:
        """List FDA/EMA/publication documents mentioning a trial."""
        if data.document_index is None:
            return {"error": "Document index not available"}
        docs = data.document_index.trial_documents.get(nct_id, [])
        # Filter to documents published before decision date
        result = []
        for doc in docs:
            ev = data.evidence_items.get(doc.evidence_id)
            if ev and ev.provenance and ev.provenance.fetched_at:
                result.append({
                    "evidence_id": doc.evidence_id,
                    "type": doc.evidence_type,
                    "title": doc.title[:100],
                    "tier": doc.tier.value,
                    "url": doc.url,
                })
        return {"nct_id": nct_id, "documents": result[:15]}

    def read_document(evidence_id: str) -> dict:
        """Read the text content of an FDA review, EMA EPAR, or publication."""
        ev = data.evidence_items.get(evidence_id)
        if ev is None:
            return {"error": f"Document {evidence_id} not found"}
        text = getattr(ev, "content_text", None) or ""
        if not text:
            abstract = getattr(ev, "abstract", None) or ""
            text = abstract
        # Truncate to avoid token explosion
        return {
            "evidence_id": evidence_id,
            "title": ev.title[:100] if ev.title else "",
            "type": ev.evidence_type.value if ev.evidence_type else "",
            "text": text[:4000],
            "url": ev.url,
        }

    nct_param = ToolParam(
        name="nct_id", type="string",
        description="ClinicalTrials.gov NCT identifier",
    )
    ind_param = ToolParam(
        name="indication", type="string",
        description="Indication to search for (e.g., 'NSCLC', 'breast cancer')",
    )
    ev_param = ToolParam(
        name="evidence_id", type="string",
        description="Evidence document ID (from list_documents)",
    )

    return [
        Tool(
            name="get_completed_trials",
            description="List sponsor trials completed before decision date.",
            parameters=[],
            handler=lambda: get_completed_trials(),
        ),
        Tool(
            name="get_ongoing_trials",
            description="List all sponsor trials currently ongoing at the decision date.",
            parameters=[],
            handler=lambda: get_ongoing_trials(),
        ),
        Tool(
            name="get_competitors",
            description=(
                "Get competitor trials active in a specific indication, "
                "enriched with mechanism-of-action (MoA) and annual CMS "
                "spending where available."
            ),
            parameters=[ind_param],
            handler=lambda indication: get_competitors(indication),
        ),
        Tool(
            name="get_prior_approvals",
            description=(
                "Get FDA/EMA approvals already granted for this drug as of "
                "the decision date, plus market position summary."
            ),
            parameters=[],
            handler=lambda: get_prior_approvals(),
        ),
        Tool(
            name="get_indication_alternatives",
            description=(
                "Get alternative indications the sponsor could pursue, "
                "with epidemiology and competitor counts."
            ),
            parameters=[],
            handler=lambda: get_indication_alternatives(),
        ),
        Tool(
            name="get_epidemiology",
            description="Get SEER cancer epidemiology stats for an indication.",
            parameters=[ind_param],
            handler=lambda indication: get_epidemiology(indication),
        ),
        Tool(
            name="get_trial_outcomes",
            description="Get efficacy and regulatory outcome for a completed trial.",
            parameters=[nct_param],
            handler=lambda nct_id: get_trial_outcomes(nct_id),
        ),
        Tool(
            name="get_revenue",
            description="Get product revenue data (quarterly) available at the decision date.",
            parameters=[],
            handler=lambda: get_revenue(),
        ),
        Tool(
            name="get_trial_details",
            description="Get full trial details: arms, endpoints, eligibility criteria.",
            parameters=[nct_param],
            handler=lambda nct_id: get_trial_details(nct_id),
        ),
        Tool(
            name="list_documents",
            description="List FDA/EMA/publication documents mentioning a trial.",
            parameters=[nct_param],
            handler=lambda nct_id: list_documents(nct_id),
        ),
        Tool(
            name="read_document",
            description="Read text of an FDA review, EMA EPAR, or publication.",
            parameters=[ev_param],
            handler=lambda evidence_id: read_document(evidence_id),
        ),
    ]


def evaluate_episode_l3(
    episode: DecisionEpisode,
    model: str,
    data: ProgramData,
    layout: StorageLayout,
    disable_tools: bool = False,
    bypass_cache: bool = False,
) -> tuple[LLMPrediction, EpisodeScore]:
    """Evaluate an episode using L3 tool-augmented mode.

    The model receives minimal context and uses tools to explore the data.

    If `disable_tools=True`, runs the same L3 system prompt + minimal user
    message but with NO tools available. This isolates the value of the
    agent's retrieval capability vs. the prompt format alone.

    If `bypass_cache=True`, skip cache lookup AND cache write — used for
    autoregressive rollouts where the same `episode` object is run multiple
    times against different mutated `data` clones.
    """
    from trial_data.agents.providers import OpenAIAdapter
    from trial_data.agents.tool_agent import ToolAgent

    _load_dotenv()

    # Use a separate cache slot for the no-tools variant so the two never
    # collide. context_level 4 == "L3 prompt, no tools".
    _ctx_for_cache = 4 if disable_tools else 3
    cache_key = _cache_key(episode, "l3_prediction", model, _ctx_for_cache)
    if bypass_cache:
        cache_key = None  # signals: no read, no write
    # Determine eval mode based on episode type
    l3_eval_mode = "temporal" if episode.mode == "temporal" else "prediction"

    cached = _load_cache(layout, cache_key) if cache_key else None
    if cached:
        raw = cached.get("raw_response", "")
        result = _parse_json_response(raw) if raw else {}
        has_result = (
            (result.get("indication") if l3_eval_mode == "prediction" else False)
            or (result.get("trials") if l3_eval_mode == "temporal" else False)
        )
        if result and has_result:
            prediction = _parse_prediction(result, episode.episode_id, l3_eval_mode)
            score = _score_episode(prediction, episode, l3_eval_mode)
            print(f"  [Cached] {episode.episode_id} → {prediction.predicted_indication[:50]}", flush=True)
            return prediction, score
        print(f"  [Re-running] {episode.episode_id} (previous attempt failed)", flush=True)

    # Build tools scoped to decision date.
    # If disable_tools=True, give the agent the L3 prompt but an empty tool
    # list so it must answer from prompt alone (no retrieval).
    if disable_tools:
        tools = []
    elif episode.mode == "temporal" and episode.window_actions:
        exclude_ids = {a.nct_id for a in episode.window_actions}
        tools = _build_l3_tools(
            data, episode.state.decision_date,
            exclude_nct_ids=exclude_ids,
        )
    else:
        target_nct = episode.action.target_nct_id
        tools = _build_l3_tools(data, episode.state.decision_date, target_nct)

    if l3_eval_mode == "temporal":
        window_months = episode.window_months or 6
        period_label = {3: "quarter", 6: "6-month period", 12: "year"}.get(
            window_months, f"{window_months} months"
        )
        # Reuse the same 14-field schema as L2 so per-dimension F1 is comparable.
        # Prepend a sentence telling the agent it has tools available; the rest
        # of the schema/format spec is identical.
        base_schema = _build_temporal_system_prompt(period_label)
        system_prompt = (
            "You have access to tools (get_completed_trials, get_ongoing_trials, "
            "get_prior_approvals, get_competitors, get_indication_alternatives, "
            "get_epidemiology, get_trial_outcomes, get_revenue, get_trial_details, "
            "list_documents, read_document) that let you explore the program state, "
            "competitive landscape, and supporting documents before predicting. "
            "Use them to gather evidence; then emit the final JSON.\n\n"
            + base_schema
        )
    else:
        system_prompt = (
            "You are a pharmaceutical development strategist specializing in oncology.\n\n"
            "You have access to tools that let you explore a drug's clinical development "
            "program. Use them to understand the program state, competitive landscape, "
            "and strategic opportunities before making your prediction.\n\n"
            "Your task: predict the SPECIFIC indication, treatment setting, and phase "
            "the sponsor should pursue next. Be precise — do not just name the broad "
            "disease area. Specify:\n"
            "- The exact patient population (e.g., 'EGFR T790M+ NSCLC after prior TKI' "
            "not just 'NSCLC')\n"
            "- The treatment setting (1L, 2L+, adjuvant, neoadjuvant, maintenance)\n"
            "- The disease stage if relevant (metastatic, locally advanced, stage III, "
            "early-stage resectable)\n\n"
            "Start by exploring the completed trials and their outcomes. Use "
            "list_documents and read_document to read FDA reviews or key "
            "publications for context. Check the competitive landscape and "
            "indication alternatives.\n\n"
            "When ready, provide your final answer as JSON:\n"
            '{"indication": "specific indication with setting", '
            '"phase": "Phase X", "treatment_setting": "1L/2L+/adjuvant/etc", '
            '"reasoning": "detailed strategic rationale citing specific data", '
            '"trial_summary": "a brief title conveying the trial overview and '
            "why it is being conducted — examples: "
            "'AZD9291 vs Placebo in Stage IB-IIIA NSCLC Following Complete "
            "Tumour Resection' or 'Osimertinib as Maintenance Therapy in "
            "Stage III Unresectable EGFR+ NSCLC After Chemoradiation' or "
            "'Phase 2 Study of Savolitinib + Osimertinib in MET+ NSCLC "
            "After Prior EGFR TKI'\"}"
        )

    state = episode.state
    if l3_eval_mode == "temporal":
        window_end_str = episode.window_end.isoformat() if episode.window_end else "next period"
        user_msg = (
            f"It is {state.decision_date}. {state.drug_name}"
            + (f" ({state.drug_mechanism})" if state.drug_mechanism else "")
            + (f" targeting {state.drug_target}" if state.drug_target else "")
            + f".\n\nUse the available tools to explore the program state and "
            f"competitive landscape, then predict ALL trials the sponsor will "
            f"launch between {state.decision_date} and {window_end_str}."
        )
    else:
        user_msg = (
            f"It is {state.decision_date}. {state.drug_name}"
            + (f" ({state.drug_mechanism})" if state.drug_mechanism else "")
            + (f" targeting {state.drug_target}" if state.drug_target else "")
            + ".\n\nUse the available tools to explore the program state and "
            "competitive landscape, then predict what indication and phase "
            "the sponsor should pursue next. Be specific about the patient "
            "population and treatment setting."
        )

    # L3 uses OpenRouter for all models (reasoning param works via OpenRouter)
    adapter = OpenAIAdapter()

    # Per-model output budget. Input + max_tokens must fit in the model's
    # context window. Default 100k assumes a very-large-context model (GPT-5,
    # Opus 200k, Gemini 1M); smaller-context models need a tighter cap.
    if "qwen/qwen-2.5-7b" in model or "qwen/qwen-2.5-72b" in model or "qwen/qwen3-8b" in model:
        _max_tokens = 4096   # 32k–40k ctx
    elif "qwen/qwen3-235b-a22b-thinking" in model or "qwen/qwen3-next" in model:
        _max_tokens = 24000  # 131k ctx, leave headroom for big input + reasoning
    else:
        _max_tokens = 100000

    agent = ToolAgent(
        adapter=adapter,
        tools=tools,
        system_prompt=system_prompt,
        model=model,
        temperature=0.0,
        max_tokens=_max_tokens,
        max_iterations=15,
    )

    # Run agent
    raw_response = agent.run(user_msg)

    # If max iterations hit, the response is a sentinel — not a prediction.
    # Ask the model one final time without tools to force an answer.
    # Use a TRIMMED transcript to avoid context overflow (the #1 failure cause).
    if "Max iterations" in raw_response or not raw_response.strip():
        print("  [L3 force-answer] Forcing final answer after tool exploration", flush=True)

        # Build a compact summary from the transcript.
        # Include: system prompt, user prompt, assistant reasoning,
        # and truncated tool results (key data the model found).
        compact_msgs = []
        assistant_texts = []
        tool_summary_parts = []
        tool_results_summary = []
        for msg in agent.transcript:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "system":
                compact_msgs.append(msg)
            elif role == "user" and not tool_summary_parts:
                compact_msgs.append(msg)
            elif role == "assistant":
                if isinstance(content, str) and content.strip():
                    assistant_texts.append(content[:500])
                for tc in msg.get("tool_calls", []):
                    fn = tc.get("function", {}).get("name", "?")
                    tool_summary_parts.append(fn)
            elif role == "tool":
                # Keep truncated tool results — the model needs this data
                if isinstance(content, str) and content.strip():
                    tool_results_summary.append(content[:300])

        tools_used = ", ".join(set(tool_summary_parts)) if tool_summary_parts else "none"
        reasoning_summary = "\n".join(assistant_texts[-3:]) if assistant_texts else ""
        # Include up to 5 most recent tool results (truncated) — keep compact
        # for reasoning models that need token budget for thinking
        data_summary = "\n---\n".join(tool_results_summary[-5:]) if tool_results_summary else "No data retrieved"

        if l3_eval_mode == "temporal":
            # Force-answer template must match the 14-field schema used during
            # the agent's main loop, otherwise per-dimension F1 silently zeros.
            json_template = (
                '{"trials": [' + json.dumps(_TEMPORAL_EXAMPLE_TRIAL) + ']}'
            )
        else:
            json_template = (
                '{"indication": "specific patient population and disease", '
                '"phase": "Phase X", '
                '"treatment_setting": "1L/2L/adjuvant/maintenance/etc", '
                '"reasoning": "why this indication and timing", '
                '"trial_summary": "one-sentence description of the predicted trial"}'
            )

        compact_msgs.append({
            "role": "user",
            "content": (
                f"You explored the data using these tools: {tools_used}.\n\n"
                f"Key data you found:\n{data_summary}\n\n"
                f"Your reasoning so far:\n{reasoning_summary}\n\n"
                "Now give your FINAL prediction as JSON. "
                "Be SPECIFIC about the patient population and treatment setting:\n"
                f"{json_template}"
            ),
        })

        # Single call without tools to force JSON output
        try:
            text, _ = adapter.call(
                compact_msgs, tools=[], model=model,
                temperature=0.0, max_tokens=_max_tokens,
            )
            if text:
                raw_response = text
                print(f"  [L3 force-answer] Succeeded: {text[:80]}", flush=True)
            else:
                print("  [L3 force-answer] API returned empty", flush=True)
        except Exception as e:
            print(f"  [L3 force-answer] Failed: {e}", flush=True)

    # Parse final response
    result = _parse_json_response(raw_response)
    prediction = _parse_prediction(
        result, episode.episode_id, l3_eval_mode
    )

    # Cache — include full transcript for future fine-tuning distillation.
    # Skipped when caller passed bypass_cache=True (e.g. AR rollouts).
    if cache_key is not None:
        _save_cache(layout, cache_key, {
            "prediction": prediction.model_dump(mode="json"),
            "raw_response": raw_response,
            "full_transcript": agent.transcript,
            "model": model,
            "eval_mode": f"l3_{l3_eval_mode}",
            "context_level": 3,
            "tool_calls": len(agent.transcript) - 2,
            "transcript": agent.transcript,
        })

    score = _score_episode(prediction, episode, l3_eval_mode)
    return prediction, score


# ── Strict Scoring ──


def score_indication_strict(predicted: str, actual: str) -> tuple[bool, float]:
    """Strict indication scoring that penalises generic predictions.

    Unlike score_indication_match, this requires the prediction to be
    at least as specific as the actual indication. "NSCLC" matching
    "Stage III NSCLC" scores 0.3 (generic penalty) not 0.8.
    """
    pred_norm = normalize_indication(predicted)
    actual_norm = normalize_indication(actual)

    if not pred_norm or not actual_norm:
        return False, 0.0

    # Exact match
    if pred_norm == actual_norm:
        return True, 1.0

    # Prediction is MORE specific than actual (good)
    if len(pred_norm) >= 4 and actual_norm in pred_norm:
        return True, 0.9

    # Prediction is LESS specific than actual (generic penalty)
    if len(actual_norm) >= 4 and pred_norm in actual_norm:
        # Penalise based on how much shorter the prediction is
        specificity_ratio = len(pred_norm) / len(actual_norm)
        return False, max(0.2, specificity_ratio * 0.5)

    # Same base disease after stripping biomarkers
    pred_base = _strip_biomarkers(pred_norm)
    actual_base = _strip_biomarkers(actual_norm)
    if pred_base == actual_base and pred_base:
        return False, 0.3

    return False, 0.0


# ── LLM Evaluation ──


def _cache_key(episode: DecisionEpisode, eval_mode: str, model: str, context_level: int) -> str:
    """Generate a cache key for an LLM evaluation."""
    # Hash the episode state + candidates (not the action — that's the answer)
    state_json = episode.state.model_dump_json()
    candidates_json = json.dumps([c.model_dump(mode="json") for c in episode.candidates])
    content = f"{state_json}|{candidates_json}|{eval_mode}|{context_level}"
    content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]

    # L3 (agent) and L4 (agent prompt, no tools) caches use a separate
    # version so we can invalidate them without blowing away the correct
    # L0/L2/finetuned caches.
    version = L3_PROMPT_VERSION if context_level >= 3 else PROMPT_VERSION
    prompt_hash = hashlib.sha256(
        f"{version}|{eval_mode}".encode()
    ).hexdigest()[:8]

    return f"{content_hash}_{prompt_hash}_{model.replace('/', '_')}"


def _extract_outermost_json(text: str) -> str | None:
    """Find the outermost balanced {...} block in `text`. Used to extract
    JSON from prose-prefaced responses. Returns None if no balanced block.
    Preference order: a block whose top-level keys include 'trials' (so we
    grab the outer wrapper, not the first inner trial dict)."""
    candidates: list[tuple[int, int]] = []
    depth = 0
    start = -1
    in_str = False
    escape = False
    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                candidates.append((start, i + 1))
                start = -1

    if not candidates:
        return None

    # Prefer the candidate whose parsed result has 'trials' (or 'rankings');
    # otherwise return the first candidate.
    for s, e in candidates:
        block = text[s:e]
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and ("trials" in obj or "rankings" in obj):
            return block
    s, e = candidates[0]
    return text[s:e]


def _parse_json_response(raw_text: str) -> dict:
    """Parse JSON from LLM response, handling markdown fences, prose, truncation."""
    import re

    text = raw_text.strip()
    if not text:
        return {}

    # Strip markdown code fences (```json ... ``` or ``` ... ```)
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    # Try parsing as-is
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Outermost balanced-brace extraction (handles prose-prefaced responses
    # with nested objects like {"trials": [{...}, {...}]})
    outer = _extract_outermost_json(text)
    if outer is not None:
        try:
            return json.loads(outer)
        except json.JSONDecodeError:
            pass

    # Try to salvage truncated JSON by closing brackets
    for suffix in ["}", '"}', '"}]', '"}]}']:
        try:
            return json.loads(text + suffix)
        except json.JSONDecodeError:
            continue

    return {}


def _load_cache(layout: StorageLayout, key: str) -> dict | None:
    """Load cached LLM response."""
    cache_dir = layout.extraction_cache_dir("decision_eval")
    cache_path = cache_dir / f"{key}.json"
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text())
        except json.JSONDecodeError:
            pass
    return None


def _save_cache(layout: StorageLayout, key: str, data: dict) -> None:
    """Save LLM response to cache."""
    cache_dir = layout.extraction_cache_dir("decision_eval")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{key}.json"
    cache_path.write_text(json.dumps(data, indent=2, default=str))


def evaluate_episode(
    episode: DecisionEpisode,
    eval_mode: str,
    model: str,
    layout: StorageLayout,
    context_level: int = 2,
    candidates: list[IndicationAction] | None = None,
) -> tuple[LLMPrediction, EpisodeScore]:
    """Evaluate a single episode with an LLM.

    Returns (prediction, score).
    """
    from trial_data.agents.providers import _track_usage, create_direct_openai_client

    # Check cache
    cache_key = _cache_key(episode, eval_mode, model, context_level)
    cached = _load_cache(layout, cache_key)
    if cached:
        # Re-parse from raw_response to pick up markdown fence fixes
        raw = cached.get("raw_response", "")
        result = _parse_json_response(raw) if raw else {}
        if result:
            prediction = _parse_prediction(result, episode.episode_id, eval_mode)
        else:
            prediction = LLMPrediction.model_validate(cached["prediction"])
        score = _score_episode(prediction, episode, eval_mode, candidates)
        return prediction, score

    # Build prompt
    if eval_mode == "prediction":
        messages = build_prediction_prompt(episode, context_level)
    elif eval_mode == "wave":
        messages = build_wave_prompt(episode, context_level)
    elif eval_mode == "temporal":
        messages = build_temporal_prompt(episode, context_level)
    elif eval_mode == "ranking":
        if candidates is None:
            raise ValueError("Candidates required for ranking mode")
        messages = build_ranking_prompt(episode, candidates, context_level)
    else:
        raise ValueError(f"Unknown eval_mode: {eval_mode}")

    # Call LLM — use direct OpenAI for OpenAI models, OpenRouter for others
    openai_prefixes = ("gpt-", "o1", "o3", "o4")
    reasoning_prefixes = ("o1", "o3", "o4", "gpt-5")
    is_openai = model.startswith(openai_prefixes)
    is_reasoning = any(model.startswith(p) for p in reasoning_prefixes)
    is_deepseek_r1 = "deepseek-r1" in model

    if is_openai:
        client = create_direct_openai_client()
    else:
        import openai
        client = openai.OpenAI()  # Uses OPENAI_BASE_URL from env

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }

    if is_reasoning:
        kwargs["response_format"] = {"type": "json_object"}
    elif is_deepseek_r1:
        pass  # No special params needed
    else:
        kwargs["response_format"] = {"type": "json_object"}
        kwargs["temperature"] = 0.0

    try:
        response = client.chat.completions.create(**kwargs)
    except Exception as e:
        # Some models don't support response_format — retry without it
        if "response_format" in str(e) and "response_format" in kwargs:
            logger.warning(
                "Model %s doesn't support response_format, retrying without: %s",
                model, e,
            )
            kwargs.pop("response_format", None)
            response = client.chat.completions.create(**kwargs)
        else:
            raise

    # Track usage
    if response.usage:
        u = response.usage
        _track_usage(
            model,
            getattr(u, "prompt_tokens", 0) or 0,
            getattr(u, "completion_tokens", 0) or 0,
            0,
        )

    raw_text = response.choices[0].message.content or "{}"
    result = _parse_json_response(raw_text)
    if not result:
        logger.warning("Failed to parse LLM response as JSON: %s", raw_text[:200])

    # Build prediction
    prediction = _parse_prediction(result, episode.episode_id, eval_mode)

    # Cache
    _save_cache(layout, cache_key, {
        "prediction": prediction.model_dump(mode="json"),
        "raw_response": raw_text,
        "model": model,
        "eval_mode": eval_mode,
        "context_level": context_level,
    })

    # Score
    score = _score_episode(prediction, episode, eval_mode, candidates)
    return prediction, score


def _parse_prediction(result: dict, episode_id: str, eval_mode: str) -> LLMPrediction:
    """Parse LLM response into a structured prediction."""
    if eval_mode in ("wave", "temporal"):
        trials = result.get("trials", [])
        return LLMPrediction(
            episode_id=episode_id,
            predicted_indication=trials[0].get("indication", "") if trials else "",
            predicted_phase=trials[0].get("phase") if trials else None,
            predicted_treatment_setting=trials[0].get("treatment_setting") if trials else None,
            predicted_reasoning=trials[0].get("reasoning", "") if trials else "",
            predicted_trials=trials,
        )
    elif eval_mode == "ranking":
        rankings = result.get("rankings", [])
        top = rankings[0] if rankings else {}
        phase = top.get("phase")
        return LLMPrediction(
            episode_id=episode_id,
            predicted_indication=str(top.get("indication", "")),
            predicted_phase=str(phase) if phase is not None else None,
            predicted_reasoning=str(top.get("reasoning", "")),
            ranked_candidates=rankings,
        )
    else:
        phase = result.get("phase")
        return LLMPrediction(
            episode_id=episode_id,
            predicted_indication=str(result.get("indication", "")),
            predicted_phase=str(phase) if phase is not None else None,
            predicted_treatment_setting=result.get("treatment_setting"),
            predicted_reasoning=str(result.get("reasoning", "")),
            predicted_trial_summary=result.get("trial_summary"),
            confidence=result.get("confidence"),
        )


# ── Scoring ──


def _score_episode(
    prediction: LLMPrediction,
    episode: DecisionEpisode,
    eval_mode: str,
    candidates: list[IndicationAction] | None = None,
) -> EpisodeScore:
    """Score a prediction against the actual action."""
    score = EpisodeScore(episode_id=episode.episode_id)

    if eval_mode == "prediction":
        # Match prediction against all available actual labels:
        #   indication = conditions[0] (e.g., "Stage IB-IIIA NSCLC")
        #   brief_title (e.g., "AZD9291 vs Placebo in Stage IB-IIIA NSCLC...")
        #   official_title (full protocol title)
        # Plus match trial_summary if the model provided one
        pred_ind = prediction.predicted_indication
        pred_summary = prediction.predicted_trial_summary or ""

        actuals = [episode.action.indication]
        if episode.action.brief_title:
            actuals.append(episode.action.brief_title)
        if episode.action.official_title:
            actuals.append(episode.action.official_title)

        # (pred_label, actual_label, match, sim) for every candidate pair.
        # We pair the headline metric and sensitivity metrics on the same set
        # of pred/actual labels so they're directly comparable.
        pair_records: list[tuple[str, str, bool, float]] = []
        for actual in actuals:
            m, s = score_indication_match(pred_ind, actual)
            pair_records.append((pred_ind, actual, m, s))
            if pred_summary:
                m, s = score_indication_match(pred_summary, actual)
                pair_records.append((pred_summary, actual, m, s))

        # Take best similarity (headline metric)
        best_match = any(m for _, _, m, _ in pair_records)
        best_sim = max(s for _, _, _, s in pair_records)

        # Sensitivity metrics: best Jaccard / embedding cosine across the
        # same pairs. Embedding may be None if disabled.
        best_jaccard = max(
            (score_indication_jaccard(p, a) for p, a, _, _ in pair_records),
            default=0.0,
        )
        emb_sims = [
            v for v in (score_indication_embedding(p, a) for p, a, _, _ in pair_records)
            if v is not None
        ]
        best_emb = max(emb_sims) if emb_sims else None

        def _normalize_phase(p: str) -> str:
            """Normalize phase strings: 'Phase III' -> 'phase 3', etc."""
            p = p.lower().strip()
            p = p.replace("phase ", "").replace("phase", "")
            # Roman numerals
            for roman, arabic in [("iv", "4"), ("iii", "3"), ("ii", "2"), ("i", "1")]:
                if p.strip() == roman:
                    p = arabic
                    break
            # Strip extra text after the number
            p = p.strip().split("/")[0].split(" ")[0]
            return p

        phase_match = (
            prediction.predicted_phase is not None
            and _normalize_phase(prediction.predicted_phase)
            == _normalize_phase(episode.action.phase)
        )
        score.indication_match = best_match
        score.phase_match = phase_match
        score.indication_and_phase_match = best_match and phase_match
        score.indication_similarity = best_sim
        score.indication_jaccard = best_jaccard
        score.indication_embedding_sim = best_emb

    elif eval_mode == "wave":
        # Score multi-trial prediction
        all_actions = [episode.action] + episode.concurrent_actions
        predicted = prediction.predicted_trials

        if predicted and all_actions:
            matches = 0
            for pred in predicted:
                pred_ind = pred.get("indication", "")
                for act in all_actions:
                    match, sim = score_indication_match(pred_ind, act.indication)
                    if match:
                        matches += 1
                        break

            score.precision = matches / len(predicted) if predicted else 0.0
            score.recall = matches / len(all_actions) if all_actions else 0.0
            if score.precision + score.recall > 0:
                score.f1 = 2 * score.precision * score.recall / (score.precision + score.recall)
            else:
                score.f1 = 0.0

    elif eval_mode == "ranking" and candidates:
        # Find where the correct answer ranked
        correct_indication = normalize_indication(episode.action.indication)
        rankings = prediction.ranked_candidates

        for i, r in enumerate(rankings):
            r_ind = normalize_indication(r.get("indication", ""))
            is_match = (
                r_ind == correct_indication
                or correct_indication in r_ind
                or r_ind in correct_indication
            )
            if is_match:
                score.correct_rank = i + 1
                score.mrr = 1.0 / (i + 1)
                break

        if score.correct_rank is None:
            score.correct_rank = len(rankings) + 1
            score.mrr = 0.0

    elif eval_mode == "temporal":
        # Score temporal (set-of-trials) prediction
        predicted = prediction.predicted_trials
        actual_actions = episode.window_actions

        if not actual_actions:
            return score

        if not predicted:
            score.trial_recall = 0.0
            score.trial_precision = 0.0
            score.trial_f1 = 0.0
            score.novelty_weighted_recall = 0.0
            score.matched_trials = []
            score.missed_trials = [a.nct_id for a in actual_actions]
            score.novel_trials_recalled = 0
            return score

        # Match each predicted trial against actual trials
        # Use greedy 1-to-1 matching to avoid double-counting
        matched_actual_ids: list[str] = []
        unmatched_preds = 0

        actual_remaining = list(actual_actions)  # Copy for greedy matching

        for pred in predicted:
            pred_ind = pred.get("indication", "")

            best_match_idx = None
            best_sim = 0.0

            for idx, act in enumerate(actual_remaining):
                # Match against all labels (indication, brief_title, official_title)
                actuals_labels = [act.indication]
                if act.brief_title:
                    actuals_labels.append(act.brief_title)
                if act.official_title:
                    actuals_labels.append(act.official_title)

                for label in actuals_labels:
                    match, sim = score_indication_match(pred_ind, label)
                    if sim > best_sim:
                        best_sim = sim
                        if match:
                            best_match_idx = idx

            if best_match_idx is not None:
                matched_act = actual_remaining.pop(best_match_idx)
                matched_actual_ids.append(matched_act.nct_id)
            else:
                unmatched_preds += 1

        missed_ids = [a.nct_id for a in actual_remaining]

        n_matched = len(matched_actual_ids)
        n_predicted = len(predicted)
        n_actual = len(actual_actions)

        score.trial_precision = n_matched / n_predicted if n_predicted > 0 else 0.0
        score.trial_recall = n_matched / n_actual if n_actual > 0 else 0.0
        if score.trial_precision + score.trial_recall > 0:
            score.trial_f1 = (
                2 * score.trial_precision * score.trial_recall
                / (score.trial_precision + score.trial_recall)
            )
        else:
            score.trial_f1 = 0.0

        # Novelty-weighted recall: weight each actual trial by its novelty score
        total_novelty = sum(a.novelty_score for a in actual_actions)
        matched_novelty = sum(
            a.novelty_score for a in actual_actions if a.nct_id in matched_actual_ids
        )
        score.novelty_weighted_recall = (
            matched_novelty / total_novelty if total_novelty > 0 else 0.0
        )

        # Indication diversity: unique normalized indications / total predictions
        if predicted:
            unique_inds = {normalize_indication(p.get("indication", "")) for p in predicted}
            score.indication_diversity = len(unique_inds) / len(predicted)
        else:
            score.indication_diversity = 0.0

        score.matched_trials = matched_actual_ids
        score.missed_trials = missed_ids

        # Count novel trials that were correctly recalled
        novel_recalled = sum(
            1 for a in actual_actions
            if a.nct_id in matched_actual_ids and (a.is_novel_indication or a.is_novel_combination)
        )
        score.novel_trials_recalled = novel_recalled

        # Also compute wave-compatible P/R/F1 for backward compatibility
        score.precision = score.trial_precision
        score.recall = score.trial_recall
        score.f1 = score.trial_f1

    return score


def build_report(
    slug: str,
    mode: str,
    eval_mode: str,
    model: str,
    context_level: int,
    episodes: list[DecisionEpisode],
    scores: list[EpisodeScore],
) -> EvaluationReport:
    """Build aggregate evaluation report from individual scores."""
    report = EvaluationReport(
        slug=slug,
        mode=mode,
        eval_mode=eval_mode,
        model=model,
        context_level=context_level,
        episodes_total=len(episodes),
        episodes_evaluated=len(scores),
        episode_scores=scores,
    )

    if not scores:
        return report

    if eval_mode == "prediction":
        ind_matches = [s.indication_match for s in scores if s.indication_match is not None]
        phase_matches = [s.phase_match for s in scores if s.phase_match is not None]
        both_matches = [
            s.indication_and_phase_match
            for s in scores
            if s.indication_and_phase_match is not None
        ]
        sims = [s.indication_similarity for s in scores if s.indication_similarity is not None]

        if ind_matches:
            report.indication_match_rate = sum(ind_matches) / len(ind_matches)
        if phase_matches:
            report.phase_match_rate = sum(phase_matches) / len(phase_matches)
        if both_matches:
            report.indication_and_phase_match_rate = sum(both_matches) / len(both_matches)
        if sims:
            report.mean_indication_similarity = sum(sims) / len(sims)

        jaccards = [s.indication_jaccard for s in scores if s.indication_jaccard is not None]
        if jaccards:
            report.mean_indication_jaccard = sum(jaccards) / len(jaccards)
        embs = [
            s.indication_embedding_sim
            for s in scores
            if s.indication_embedding_sim is not None
        ]
        if embs:
            report.mean_indication_embedding_sim = sum(embs) / len(embs)

    elif eval_mode == "wave":
        precs = [s.precision for s in scores if s.precision is not None]
        recs = [s.recall for s in scores if s.recall is not None]
        f1s = [s.f1 for s in scores if s.f1 is not None]
        if precs:
            report.mean_precision = sum(precs) / len(precs)
        if recs:
            report.mean_recall = sum(recs) / len(recs)
        if f1s:
            report.mean_f1 = sum(f1s) / len(f1s)

    elif eval_mode == "ranking":
        mrrs = [s.mrr for s in scores if s.mrr is not None]
        ranks = [s.correct_rank for s in scores if s.correct_rank is not None]
        if mrrs:
            report.mean_mrr = sum(mrrs) / len(mrrs)
        if ranks:
            report.top1_accuracy = sum(1 for r in ranks if r == 1) / len(ranks)
            report.top2_accuracy = sum(1 for r in ranks if r <= 2) / len(ranks)

    elif eval_mode == "temporal":
        # Temporal mode metrics
        t_recalls = [s.trial_recall for s in scores if s.trial_recall is not None]
        t_precs = [s.trial_precision for s in scores if s.trial_precision is not None]
        t_f1s = [s.trial_f1 for s in scores if s.trial_f1 is not None]
        nw_recalls = [
            s.novelty_weighted_recall for s in scores
            if s.novelty_weighted_recall is not None
        ]
        diversities = [
            s.indication_diversity for s in scores
            if s.indication_diversity is not None
        ]

        if t_recalls:
            report.mean_trial_recall = sum(t_recalls) / len(t_recalls)
        if t_precs:
            report.mean_trial_precision = sum(t_precs) / len(t_precs)
        if t_f1s:
            report.mean_trial_f1 = sum(t_f1s) / len(t_f1s)
        if nw_recalls:
            report.mean_novelty_weighted_recall = sum(nw_recalls) / len(nw_recalls)
        if diversities:
            report.mean_indication_diversity = sum(diversities) / len(diversities)

        # Also fill wave-compatible metrics for backward compatibility
        if t_precs:
            report.mean_precision = sum(t_precs) / len(t_precs)
        if t_recalls:
            report.mean_recall = sum(t_recalls) / len(t_recalls)
        if t_f1s:
            report.mean_f1 = sum(t_f1s) / len(t_f1s)

        # Window size
        if episodes and episodes[0].window_months:
            report.window_months = episodes[0].window_months

    # Breakdowns by relationship type (skip for temporal — no edge types)
    by_type: dict[str, list[EpisodeScore]] = {}
    if eval_mode != "temporal":
        for ep, sc in zip(episodes, scores):
            rt = ep.action.relationship_type
            by_type.setdefault(rt, []).append(sc)

    for rt, type_scores in by_type.items():
        if eval_mode == "prediction":
            matches = [s.indication_match for s in type_scores if s.indication_match is not None]
            report.by_relationship_type[rt] = {
                "count": len(type_scores),
                "indication_match_rate": sum(matches) / len(matches) if matches else None,
            }
        elif eval_mode == "ranking":
            mrrs = [s.mrr for s in type_scores if s.mrr is not None]
            report.by_relationship_type[rt] = {
                "count": len(type_scores),
                "mean_mrr": sum(mrrs) / len(mrrs) if mrrs else None,
            }

    # Post-cutoff subset
    post_cutoff_episodes = [ep for ep in episodes if ep.is_post_cutoff]
    report.post_cutoff_episodes = len(post_cutoff_episodes)
    if post_cutoff_episodes:
        pc_ids = {ep.episode_id for ep in post_cutoff_episodes}
        pc_scores = [s for s in scores if s.episode_id in pc_ids]
        if eval_mode == "prediction":
            pc_matches = [s.indication_match for s in pc_scores if s.indication_match is not None]
            if pc_matches:
                report.post_cutoff_indication_match_rate = sum(pc_matches) / len(pc_matches)

    return report


# ── Blinding ──


def blind_episode(
    episode: DecisionEpisode,
    asset: Asset,
) -> tuple[DecisionEpisode, dict[str, str]]:
    """Blind drug/sponsor names with tokens. Returns (blinded_episode, mapping)."""
    mapping: dict[str, str] = {}

    # Drug names
    all_names = asset.get_all_names()
    for name in all_names:
        mapping[name] = "DRUG_X"
        mapping[name.lower()] = "drug_x"
        mapping[name.upper()] = "DRUG_X"

    # Sponsor
    mapping[asset.sponsor.name] = "SPONSOR_A"
    mapping[asset.sponsor.name.lower()] = "sponsor_a"
    for alias in asset.sponsor.aliases:
        mapping[alias] = "SPONSOR_A"

    # Serialize, replace, deserialize
    serialized = episode.model_dump_json()
    for original, replacement in sorted(mapping.items(), key=lambda x: -len(x[0])):
        serialized = serialized.replace(original, replacement)

    blinded = DecisionEpisode.model_validate_json(serialized)
    return blinded, mapping


# ── Training Data Export ──


def export_training_jsonl(
    episodes: list[DecisionEpisode],
    output_path: str,
    context_level: int = 2,
) -> int:
    """Export episodes as JSONL for SFT fine-tuning.

    Format: one JSON object per line with {messages: [{role, content}]}
    Compatible with OpenAI fine-tuning, axolotl, torchtune, etc.
    """
    from pathlib import Path

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output.open("w") as f:
        for ep in episodes:
            msgs = build_prediction_prompt(ep, context_level)

            # Build the target response (what we want the model to learn)
            # Use brief_title for specific indication when available
            specific_indication = ep.action.indication
            trial_summary = ""
            if hasattr(ep.action, 'brief_title') and ep.action.brief_title:
                trial_summary = ep.action.brief_title
            elif hasattr(ep.action, 'official_title') and ep.action.official_title:
                # Extract indication from official title (more specific than conditions)
                trial_summary = ep.action.official_title

            answer = {
                "indication": specific_indication,
                "phase": ep.action.phase,
                "treatment_setting": ep.action.treatment_setting,
                "reasoning": (
                    f"Based on the completed trials and competitive landscape, "
                    f"the sponsor should pursue {specific_indication} "
                    f"at {ep.action.phase}."
                ),
                "trial_summary": trial_summary,
            }
            msgs.append({
                "role": "assistant",
                "content": json.dumps(answer),
            })

            f.write(json.dumps({"messages": msgs}) + "\n")
            count += 1

    return count


# ── Main Entry Point ──


def run_evaluation(
    slug: str,
    layout: StorageLayout,
    mode: str = "edge",
    eval_mode: str = "prediction",
    model: str = "gpt-4o",
    context_level: int = 2,
    wave_window: int = 9,
    blind: bool = False,
    max_episodes: int | None = None,
    cutoff_date: date | None = None,
    episodes_only: bool = False,
) -> tuple[list[DecisionEpisode], EvaluationReport | None]:
    """Run the full evaluation pipeline.

    Returns (episodes, report). Report is None if episodes_only=True.
    """
    _load_dotenv()
    logger.info("Loading program data for %s...", slug)
    data = load_program_data(slug, layout)
    logger.info(
        "Loaded: %d trials (%d sponsor), %d edges, %d outcomes, %d snapshots",
        len(data.trials), len(data.sponsor_trials), len(data.edges),
        len(data.outcomes), len(data.snapshots),
    )

    # Build episodes
    logger.info("Building %s episodes...", mode)
    episodes = build_episodes(data, mode, context_level, cutoff_date, wave_window)
    logger.info("Built %d episodes", len(episodes))

    if max_episodes:
        episodes = episodes[:max_episodes]

    # Generate candidates for ranking mode
    if eval_mode == "ranking":
        for ep in episodes:
            ep.candidates = generate_candidates(ep, data, n=4)

    # Blinding
    if blind:
        blinded_episodes = []
        for ep in episodes:
            blinded_ep, _ = blind_episode(ep, data.asset)
            blinded_episodes.append(blinded_ep)
        episodes = blinded_episodes

    if episodes_only:
        return episodes, None

    # For temporal mode, override eval_mode
    if mode.startswith("temporal"):
        eval_mode = "temporal"

    # Run LLM evaluation
    logger.info("Evaluating %d episodes with %s (%s mode)...", len(episodes), model, eval_mode)
    scores: list[EpisodeScore] = []
    for i, ep in enumerate(episodes):
        logger.info("  Episode %d/%d: %s", i + 1, len(episodes), ep.episode_id)

        if context_level == 3:
            # L3: tool-augmented evaluation
            _, score = evaluate_episode_l3(ep, model, data, layout)
        else:
            candidates = ep.candidates if eval_mode == "ranking" else None
            if mode.startswith("temporal"):
                effective_mode = "temporal"
            elif mode == "wave":
                effective_mode = "wave"
            else:
                effective_mode = eval_mode
            _, score = evaluate_episode(
                ep, effective_mode, model, layout,
                context_level=context_level,
                candidates=candidates,
            )
        scores.append(score)

    # Build report
    report = build_report(slug, mode, eval_mode, model, context_level, episodes, scores)
    return episodes, report

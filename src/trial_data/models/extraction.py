"""LLM extraction result models."""

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from trial_data.models.provenance import SnippetOffset


class ExtractionModel(BaseModel):
    """Metadata about the LLM used for extraction."""

    provider: str  # e.g., "anthropic", "openai"
    model_id: str  # e.g., "claude-3-5-sonnet-20241022"
    temperature: float = 0.0
    max_tokens: int | None = None


class EndpointType(StrEnum):
    """Type of clinical endpoint."""

    PRIMARY_EFFICACY = "primary_efficacy"
    SECONDARY_EFFICACY = "secondary_efficacy"
    SAFETY = "safety"
    PHARMACOKINETIC = "pharmacokinetic"
    BIOMARKER = "biomarker"
    QUALITY_OF_LIFE = "quality_of_life"
    OTHER = "other"


class ExtractedOutcome(BaseModel):
    """
    Efficacy/safety endpoint extracted via LLM.

    Stored at: data/evidence/<slug>/<evidence_id>_outcomes.json
    """

    model_config = ConfigDict(extra="forbid")

    # Identity
    id: str
    evidence_id: str

    # Endpoint details
    endpoint_type: EndpointType
    endpoint_name: str
    endpoint_description: str | None = None

    # Results
    result_value: str | None = None
    result_unit: str | None = None
    comparator: str | None = None
    statistical_significance: str | None = None  # e.g., "p<0.001"
    confidence_interval: str | None = None

    # Context
    trial_nct_id: str | None = None
    trial_phase: str | None = None
    patient_population: str | None = None
    timepoint: str | None = None

    # Extraction provenance
    source_snippets: list[str] = Field(default_factory=list)
    snippet_offsets: list[SnippetOffset] = Field(default_factory=list)
    extraction_model: ExtractionModel
    extraction_confidence: float | None = None
    extracted_at: datetime = Field(default_factory=datetime.utcnow)

    # Schema version
    schema_version: str = "1.0.0"


class RationaleType(StrEnum):
    """Type of clinical development rationale/decision."""

    TRIAL_START = "trial_start"
    TRIAL_HALT = "trial_halt"
    DOSE_SELECTION = "dose_selection"
    INDICATION_EXPANSION = "indication_expansion"
    INDICATION_NARROWING = "indication_narrowing"
    REGULATORY_SUBMISSION = "regulatory_submission"
    PARTNERSHIP = "partnership"
    DISCONTINUATION = "discontinuation"
    ACCELERATION = "acceleration"
    OTHER = "other"


class ExtractedRationale(BaseModel):
    """
    Why a clinical development decision was made.

    Stored at: data/evidence/<slug>/<evidence_id>_rationales.json
    """

    model_config = ConfigDict(extra="forbid")

    # Identity
    id: str
    evidence_id: str

    # Rationale details
    rationale_type: RationaleType
    decision: str
    reasoning: str

    # Linked entities
    trial_nct_ids: list[str] = Field(default_factory=list)
    related_endpoints: list[str] = Field(default_factory=list)

    # Actors
    decision_maker: str | None = None  # e.g., "Sponsor", "FDA", "DSMB"

    # Temporal
    decision_date: datetime | None = None
    announced_date: datetime | None = None

    # Extraction provenance
    source_snippets: list[str] = Field(default_factory=list)
    snippet_offsets: list[SnippetOffset] = Field(default_factory=list)
    extraction_model: ExtractionModel
    extraction_confidence: float | None = None
    extracted_at: datetime = Field(default_factory=datetime.utcnow)

    # Schema version
    schema_version: str = "1.0.0"


class ContextualSnapshot(BaseModel):
    """
    Captures the drug/commercial/epidemiological landscape at a point in time.

    This represents what was known/happening when a trial started or an event occurred.
    Stored at: data/derived/<slug>/snapshots/<event_id>.json
    """

    model_config = ConfigDict(extra="forbid")

    # Identity
    id: str
    event_id: str  # The event this snapshot is for
    snapshot_date: datetime  # The point in time this represents

    # Drug Landscape
    drug_development_stage: str | None = None  # e.g., "Phase 2", "Approved for 1L NSCLC"
    prior_approvals: list[str] = Field(default_factory=list)  # Indications already approved
    ongoing_trials_count: int | None = None
    key_prior_results: list[str] = Field(default_factory=list)  # Summary of prior efficacy data

    # Same-indication competitive landscape
    competitors: list[dict] = Field(default_factory=list)  # [{name, stage, indication}]
    recent_competitor_events: list[str] = Field(default_factory=list)
    market_position: str | None = None  # e.g., "First-in-class", "Best-in-class candidate"

    # Cross-indication landscape (same drug, different indications)
    cross_indication_trials: list[dict] = Field(default_factory=list)
    # [{indication, phase, nct_id, status, enrollment}]

    # Drug class landscape (same mechanism/target, all indications)
    drug_class_landscape: list[dict] = Field(default_factory=list)
    # [{drug, sponsor, indication, phase, nct_id}]

    # Indication alternatives (other indications the sponsor could pursue)
    indication_alternatives: list[dict] = Field(default_factory=list)
    # [{indication, epi_stats, competitor_count, unmet_need_score}]

    # Epidemiological Context
    target_indication: str | None = None
    patient_population_size: str | None = None
    incidence_rate_per_100k: float | None = None
    mortality_rate_per_100k: float | None = None
    five_year_survival_pct: float | None = None
    unmet_need: str | None = None
    standard_of_care: str | None = None
    treatment_gaps: list[str] = Field(default_factory=list)
    epidemiology: dict | None = None  # Full CancerEpidemiology dict if available

    # Strategic Context (populated by LLM synthesis when --skip-llm not set)
    strategic_rationale: str | None = None  # Why this trial/decision at this time
    risk_factors: list[str] = Field(default_factory=list)
    opportunities: list[str] = Field(default_factory=list)

    # Extraction provenance
    source_evidence_ids: list[str] = Field(default_factory=list)
    source_snippets: list[str] = Field(default_factory=list)
    extraction_model: ExtractionModel | None = None
    extracted_at: datetime = Field(default_factory=datetime.utcnow)

    schema_version: str = "1.0.0"


class ProgramStrategy(BaseModel):
    """
    High-level summary of the development strategy for an asset.

    Stored at: data/derived/<slug>/strategy.json
    """

    model_config = ConfigDict(extra="forbid")

    asset_slug: str

    # Development phases
    discovery_to_clinic: str | None = None  # Summary of preclinical to Phase 1
    dose_finding_summary: str | None = None  # Phase 1/2 dose selection rationale
    pivotal_strategy: str | None = None  # Phase 3 design rationale
    regulatory_path: str | None = None  # Accelerated, breakthrough, standard

    # Indication strategy
    lead_indication: str | None = None
    indication_sequence: list[str] = Field(default_factory=list)  # Order of indications pursued
    indication_rationale: dict[str, str] = Field(default_factory=dict)  # {indication: why}

    # Key decision points
    major_pivots: list[dict] = Field(default_factory=list)  # [{date, decision, rationale}]
    acceleration_events: list[dict] = Field(default_factory=list)  # Breakthrough, fast track
    setbacks: list[dict] = Field(default_factory=list)  # Failed trials, safety signals

    # Competitive positioning
    differentiation_strategy: str | None = None
    target_population_refinement: list[str] = Field(default_factory=list)

    # Summary
    overall_narrative: str | None = None  # LLM-generated summary of the full journey

    # Metadata
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    extraction_model: ExtractionModel | None = None
    schema_version: str = "1.0.0"


class ExtractionCacheKey(BaseModel):
    """Deterministic cache key for extraction results."""

    evidence_hash: str  # Hash of input content
    prompt_hash: str  # Hash of prompt template + version
    model_id: str  # Full model identifier
    extraction_type: str  # "outcomes", "rationales", "snapshot", "lineage"

    def to_filename(self) -> str:
        """Convert to cache filename."""
        import hashlib

        combined = f"{self.evidence_hash}_{self.prompt_hash}_{self.model_id}"
        key_hash = hashlib.sha256(combined.encode()).hexdigest()[:16]
        return f"{key_hash}.json"


# ── External dataset models ──


class TrialOutcomeLabel(BaseModel):
    """Binary outcome label from external datasets (CTO, TrialBench).

    Stored at: data/derived/<slug>/trial_outcomes.json (as part of aggregated outcomes)
    """

    model_config = ConfigDict(extra="forbid")

    nct_id: str
    outcome: str  # "success", "failure", "terminated", "unknown"
    phase: str | None = None
    source: str  # "cto", "trialbench"
    confidence: float | None = None
    failure_reason: str | None = None
    stock_movement_pct: float | None = None  # % change around readout
    news_sentiment: float | None = None
    ingested_at: datetime = Field(default_factory=datetime.utcnow)


class AdverseEventEntry(BaseModel):
    """Safety signal from TrialPanorama or LLM extraction."""

    model_config = ConfigDict(extra="forbid")

    nct_id: str
    event_term: str
    soc_term: str | None = None  # System organ class (MedDRA)
    grade: str | None = None
    count: int | None = None
    frequency: float | None = None  # 0.0–1.0
    source: str = "trialpanorama"  # "trialpanorama", "llm_extraction", "ctgov"


class TrialOutcomeSummary(BaseModel):
    """Aggregated outcome for a single trial, merging all sources.

    Stored at: data/derived/<slug>/trial_outcomes.json
    """

    model_config = ConfigDict(extra="forbid")

    nct_id: str

    # Binary outcome
    primary_met: bool | None = None  # Did the primary endpoint meet statistical significance?
    overall_outcome: str | None = None  # "success", "failure", "terminated", "ongoing", "unknown"

    # Efficacy (from CT.gov results, TrialPanorama, LLM extraction)
    key_efficacy: list[dict] = Field(default_factory=list)
    # Each: {endpoint, value, unit, comparator, ci, p_value, source}

    # Safety
    safety_signals: list[AdverseEventEntry] = Field(default_factory=list)

    # Regulatory
    regulatory_outcome: str | None = None  # "approved", "rejected", "pending", "not_submitted"
    approval_date: date | None = None

    # Commercial (from CTO stock data, SEC extraction)
    stock_movement_pct: float | None = None
    news_sentiment: float | None = None

    # Provenance — which sources contributed
    sources: list[str] = Field(default_factory=list)  # ["cto", "trialpanorama", "ctgov", "llm"]
    source_agreement: bool | None = None  # Do dataset labels and LLM extraction agree?
    disagreement_notes: str | None = None

    schema_version: str = "1.0.0"


# ── Commercial/market models ──


class RevenueEntry(BaseModel):
    """Product-level revenue extracted from SEC filings via LLM.

    Stored at: data/derived/<slug>/revenue.json
    """

    model_config = ConfigDict(extra="forbid")

    product_name: str
    period: str  # "Q1 2024", "FY 2024"
    revenue_usd: float | None = None
    currency: str = "USD"
    growth_yoy: float | None = None  # Year-over-year growth as fraction
    geography: str | None = None  # "US", "global", "ex-US"
    source_snippet: str = ""
    evidence_id: str | None = None  # Link to SEC filing evidence
    extraction_model: ExtractionModel | None = None
    extracted_at: datetime = Field(default_factory=datetime.utcnow)


class StockPricePoint(BaseModel):
    """Daily stock price point."""

    date: date
    open: float | None = None
    close: float
    high: float | None = None
    low: float | None = None
    volume: int | None = None
    event_description: str | None = None  # If this date coincides with a known event


# ── Guideline models ──


class GuidelineEntry(BaseModel):
    """Structured clinical practice guideline recommendation.

    Stored at: data/derived/<slug>/guidelines.json
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    source: str  # "ESMO", "NCCN", "ASCO"
    indication: str  # e.g., "EGFR+ NSCLC, first-line"
    publication_date: date
    version: str | None = None
    recommended_regimens: list[dict] = Field(default_factory=list)
    # Each: {name, preference_level, evidence_level}
    changes_from_prior: list[str] = Field(default_factory=list)
    standard_of_care: str | None = None  # The current preferred regimen
    url: str | None = None
    evidence_id: str | None = None  # Link to stored guideline document
    extraction_model: ExtractionModel | None = None
    extracted_at: datetime = Field(default_factory=datetime.utcnow)

    schema_version: str = "1.0.0"


# ── Epidemiology models ──


class CancerEpidemiology(BaseModel):
    """Cancer epidemiology stats from SEER for a specific cancer type and year.

    Stored at: data/cache/seer/<cancer_site>_<year>.json
    """

    model_config = ConfigDict(extra="forbid")

    cancer_site: str  # SEER site name, e.g., "Lung and Bronchus"
    indication_mapped: str  # Our indication name mapped to this site
    year: int
    new_cases_us: int | None = None
    deaths_us: int | None = None
    incidence_rate_per_100k: float | None = None
    mortality_rate_per_100k: float | None = None
    five_year_survival_pct: float | None = None
    prevalence_us: int | None = None
    median_age_at_diagnosis: float | None = None
    stage_distribution: dict | None = None
    # e.g., {"localized": 0.17, "regional": 0.22, "distant": 0.57}
    source: str = "seer"

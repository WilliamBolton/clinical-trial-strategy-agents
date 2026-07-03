"""Derived data models for trial-centric graphs."""

from datetime import datetime

from pydantic import BaseModel, Field


class TrialEvent(BaseModel):
    """Lifecycle event within a trial, for zoom-in view."""

    event_type: str  # "trial_registered", "trial_started", etc.
    date: str
    title: str
    description: str | None = None


class TrialNode(BaseModel):
    """A trial node in the asset graph. One per NCT ID."""

    nct_id: str
    node_type: str = "trial"
    acronym: str | None = None
    phase: str  # Short label: "P1", "P2", "P3", "P4", "P1/2", etc.
    phase_value: float  # Numeric for layout/sorting
    title: str
    status: str
    lead_sponsor: str | None = None
    start_date: str | None = None
    completion_date: str | None = None
    enrollment: int | None = None
    primary_endpoint: str | None = None
    arm_count: int | None = None
    conditions: list[str] = Field(default_factory=list)
    drugs: list[str] = Field(default_factory=list)
    countries: list[str] = Field(default_factory=list)
    trial_roles: list[str] = Field(default_factory=list)
    is_sponsor_trial: bool | None = None  # True = primary sponsor, False = third-party
    # Zoom-in: lifecycle events for this trial
    events: list[TrialEvent] = Field(default_factory=list)


class MilestoneNode(BaseModel):
    """A regulatory or market milestone node."""

    id: str
    node_type: str  # "fda_approval", "ema_authorization", "publication", etc.
    title: str
    date: str | None = None
    url: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


class DocumentNode(BaseModel):
    """A source document visible in the graph."""

    id: str
    node_type: str  # "fda_review", "ema_epar", "sec_filing", "publication", etc.
    title: str
    date: str | None = None
    url: str | None = None
    evidence_type: str
    evidence_tier: str | None = None
    mentioned_trials: list[str] = Field(default_factory=list)
    has_text: bool = False
    metadata: dict[str, str] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    """Edge in the asset graph."""

    source_id: str
    target_id: str
    edge_type: str  # "phase_progression", "same_drug", "regulatory_reference"
    edge_category: str  # "strategic", "milestone", "document"
    confidence: float | None = None
    evidence_tier: str | None = None  # "tier_1", "tier_2", "tier_3"
    edge_tags: list[str] = Field(default_factory=list)  # multi-label types
    supporting_evidence: list[dict] = Field(
        default_factory=list
    )  # [{evidence_id, summary, quote, source_url}]
    rationale: str | None = None  # LLM or rule-generated explanation
    inferred_by: str | None = None  # "heuristic", "agentic_pipeline", etc.
    metadata: dict[str, str] = Field(default_factory=dict)


class AssetInfo(BaseModel):
    """Summary info about the drug asset, for display in the viz."""

    name: str
    slug: str
    synonyms: list[str] = Field(default_factory=list)
    sponsor_name: str | None = None
    sponsor_ticker: str | None = None
    indication: str | None = None
    fda_application_number: str | None = None
    ema_product_slug: str | None = None
    description: str | None = None


class AssetGraph(BaseModel):
    """
    Trial-centric graph for visualization.

    Stored at: data/derived/<slug>/graph.json

    Two zoom levels:
    - Top level: trial nodes + milestone nodes + edges
    - Zoom in: each trial node contains its lifecycle events
    """

    asset_slug: str
    asset_info: AssetInfo | None = None
    trial_nodes: dict[str, TrialNode] = Field(default_factory=dict)
    milestone_nodes: dict[str, MilestoneNode] = Field(default_factory=dict)
    document_nodes: dict[str, DocumentNode] = Field(default_factory=dict)
    edges: list[GraphEdge] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)

    # Statistics
    trial_count: int = 0
    milestone_count: int = 0
    edge_counts: dict[str, int] = Field(default_factory=dict)
    date_range_start: str | None = None
    date_range_end: str | None = None


class TimelineDiff(BaseModel):
    """
    Diff between two versions of an asset timeline.

    For change detection and offline RL training data.
    """

    asset_slug: str
    from_snapshot: str
    to_snapshot: str
    events_added: list[str] = Field(default_factory=list)
    events_removed: list[str] = Field(default_factory=list)
    events_modified: list[tuple[str, str]] = Field(default_factory=list)

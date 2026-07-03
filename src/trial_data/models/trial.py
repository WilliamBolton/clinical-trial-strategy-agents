"""Normalized trial data model from ClinicalTrials.gov."""

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from trial_data.models.provenance import Provenance


class TrialPhase(StrEnum):
    """Clinical trial phase."""

    EARLY_PHASE_1 = "Early Phase 1"
    PHASE_1 = "Phase 1"
    PHASE_1_2 = "Phase 1/Phase 2"
    PHASE_2 = "Phase 2"
    PHASE_2_3 = "Phase 2/Phase 3"
    PHASE_3 = "Phase 3"
    PHASE_4 = "Phase 4"
    NOT_APPLICABLE = "Not Applicable"


class TrialStatus(StrEnum):
    """Overall trial status."""

    NOT_YET_RECRUITING = "Not yet recruiting"
    RECRUITING = "Recruiting"
    ENROLLING_BY_INVITATION = "Enrolling by invitation"
    ACTIVE_NOT_RECRUITING = "Active, not recruiting"
    SUSPENDED = "Suspended"
    TERMINATED = "Terminated"
    COMPLETED = "Completed"
    WITHDRAWN = "Withdrawn"
    UNKNOWN = "Unknown status"


class StudyType(StrEnum):
    """Type of clinical study."""

    INTERVENTIONAL = "Interventional"
    OBSERVATIONAL = "Observational"
    EXPANDED_ACCESS = "Expanded Access"


class TrialRole(StrEnum):
    """Role of a trial in a development program.

    Multi-label: a trial can have multiple roles (e.g. efficacy + combination).
    Computed deterministically from ClinicalTrials.gov fields
    (study_type, primary_purpose, phase, title, design fields).
    """

    # Primary purpose roles
    EFFICACY = "efficacy"
    SAFETY = "safety"
    PK_ADME = "pk_adme"
    FORMULATION = "formulation"

    # Study type roles
    EXPANDED_ACCESS = "expanded_access"
    OBSERVATIONAL = "observational"

    # Design / strategy roles (multi-label additions)
    DOSE_FINDING = "dose_finding"
    COMBINATION = "combination"
    BIOMARKER = "biomarker"
    POST_MARKETING = "post_marketing"
    PREVENTION = "prevention"
    DIAGNOSTIC = "diagnostic"
    REAL_WORLD_EVIDENCE = "real_world_evidence"

    OTHER = "other"


class Enrollment(BaseModel):
    """Enrollment information."""

    count: int | None = None
    type: str | None = None  # "ACTUAL", "ANTICIPATED", "ESTIMATED", etc.


class OutcomeMeasure(BaseModel):
    """Primary or secondary outcome measure (protocol definition)."""

    measure: str
    description: str | None = None
    time_frame: str | None = None


class OutcomeResult(BaseModel):
    """A single result value within an outcome group."""

    value: str | None = None
    spread: str | None = None  # SD, SE, CI, IQR, etc.
    lower_limit: str | None = None
    upper_limit: str | None = None
    num_participants: int | None = None
    description: str | None = None


class OutcomeGroup(BaseModel):
    """A treatment group/arm in an outcome table."""

    group_id: str
    title: str
    description: str | None = None
    results: list[OutcomeResult] = Field(default_factory=list)


class StatisticalAnalysis(BaseModel):
    """Statistical analysis of an outcome measure."""

    group_ids: list[str] = Field(default_factory=list)
    method: str | None = None  # e.g., "Cox Proportional Hazards"
    param_type: str | None = None  # e.g., "Hazard Ratio"
    param_value: str | None = None  # e.g., "0.30"
    ci_lower: str | None = None
    ci_upper: str | None = None
    ci_pct: str | None = None  # e.g., "95"
    p_value: str | None = None
    estimation_comment: str | None = None


class OutcomeTable(BaseModel):
    """Structured result table from CT.gov resultsSection."""

    outcome_type: str  # "PRIMARY", "SECONDARY", "OTHER", "POST_HOC"
    measure: str
    description: str | None = None
    time_frame: str | None = None
    population: str | None = None  # Analysis population description
    groups: list[OutcomeGroup] = Field(default_factory=list)
    analyses: list[StatisticalAnalysis] = Field(default_factory=list)


class Arm(BaseModel):
    """Treatment arm in the trial."""

    label: str
    type: str | None = None  # e.g., "Experimental", "Placebo Comparator"
    description: str | None = None
    interventions: list[str] = Field(default_factory=list)


class Intervention(BaseModel):
    """Intervention/treatment in the trial."""

    type: str  # e.g., "Drug", "Biological", "Device"
    name: str
    description: str | None = None
    arm_group_labels: list[str] = Field(default_factory=list)


class Location(BaseModel):
    """Trial site location."""

    facility: str | None = None
    city: str | None = None
    state: str | None = None
    country: str | None = None
    status: str | None = None


class TrialNormalized(BaseModel):
    """
    Normalized trial data from ClinicalTrials.gov.

    Stored at: data/normalized/<slug>/trials/<nct_id>.json
    """

    model_config = ConfigDict(extra="forbid")

    # Identifiers
    nct_id: str = Field(..., pattern=r"^NCT\d{8}$")
    org_study_id: str | None = None
    secondary_ids: list[str] = Field(default_factory=list)

    # Titles
    brief_title: str
    official_title: str | None = None
    acronym: str | None = None

    # Status and dates
    overall_status: TrialStatus
    start_date: date | None = None
    primary_completion_date: date | None = None
    completion_date: date | None = None
    first_posted: date | None = None
    last_update_posted: date | None = None
    results_first_posted: date | None = None

    # Study design
    study_type: StudyType
    phases: list[TrialPhase] = Field(default_factory=list)
    enrollment: Enrollment | None = None
    allocation: str | None = None  # RANDOMIZED, NON_RANDOMIZED, NA
    intervention_model: str | None = None  # PARALLEL, SINGLE_GROUP, CROSSOVER, etc.
    masking: str | None = None  # NONE, SINGLE, DOUBLE, TRIPLE, QUADRUPLE
    primary_purpose: str | None = None  # TREATMENT, PREVENTION, DIAGNOSTIC, etc.

    # Regulatory and oversight
    has_dmc: bool | None = None  # Data monitoring committee
    is_fda_regulated: bool | None = None  # FDA-regulated drug or device

    # Description
    brief_summary: str | None = None  # Free-text study summary
    why_stopped: str | None = None  # Reason if terminated/withdrawn

    # Conditions and interventions
    conditions: list[str] = Field(default_factory=list)
    interventions: list[Intervention] = Field(default_factory=list)
    arms: list[Arm] = Field(default_factory=list)

    # Outcomes (protocol definitions)
    primary_outcomes: list[OutcomeMeasure] = Field(default_factory=list)
    secondary_outcomes: list[OutcomeMeasure] = Field(default_factory=list)

    # Results (actual outcome data from resultsSection)
    has_results: bool = False
    results_tables: list[OutcomeTable] = Field(default_factory=list)

    # Eligibility
    eligibility_criteria: str | None = None
    minimum_age: str | None = None
    maximum_age: str | None = None
    sex: str | None = None
    healthy_volunteers: bool | None = None

    # Sponsor and collaborators
    lead_sponsor: str | None = None
    lead_sponsor_class: str | None = None  # INDUSTRY, NIH, OTHER, etc.
    collaborators: list[str] = Field(default_factory=list)
    is_sponsor_trial: bool | None = None  # True = asset's primary sponsor, False = third-party

    # Computed classification (multi-label), set by builders/trial_role.py
    trial_roles: list[TrialRole] = Field(default_factory=list)

    # Locations
    locations: list[Location] = Field(default_factory=list)
    location_countries: list[str] = Field(default_factory=list)

    # References
    references: list[str] = Field(default_factory=list)  # PMIDs

    # Provenance
    provenance: Provenance
    normalized_at: datetime = Field(default_factory=datetime.utcnow)

    # Schema version
    schema_version: str = "1.0.0"

    def get_phase_str(self) -> str:
        """Get phases as a display string."""
        if not self.phases:
            return "Unknown"
        return ", ".join(p.value for p in self.phases)

    def is_completed(self) -> bool:
        """Check if trial is completed."""
        return self.overall_status == TrialStatus.COMPLETED

    def is_active(self) -> bool:
        """Check if trial is actively running."""
        return self.overall_status in [
            TrialStatus.RECRUITING,
            TrialStatus.ENROLLING_BY_INVITATION,
            TrialStatus.ACTIVE_NOT_RECRUITING,
        ]

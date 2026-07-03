"""Event and timeline models for event sourcing."""

from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from trial_data.models.provenance import SnippetOffset


class EventType(StrEnum):
    """Type of clinical development event."""

    # Trial lifecycle
    TRIAL_REGISTERED = "trial_registered"
    TRIAL_STARTED = "trial_started"
    TRIAL_ENROLLMENT_COMPLETED = "trial_enrollment_completed"
    TRIAL_PRIMARY_COMPLETED = "trial_primary_completed"
    TRIAL_COMPLETED = "trial_completed"
    TRIAL_SUSPENDED = "trial_suspended"
    TRIAL_TERMINATED = "trial_terminated"
    TRIAL_STATUS_CHANGED = "trial_status_changed"

    # Results and data
    TOPLINE_RESULTS = "topline_results"
    FULL_RESULTS_POSTED = "full_results_posted"
    PUBLICATION = "publication"
    CONFERENCE_PRESENTATION = "conference_presentation"

    # Regulatory
    IND_FILED = "ind_filed"
    IND_CLEARED = "ind_cleared"
    NDA_SUBMITTED = "nda_submitted"
    BLA_SUBMITTED = "bla_submitted"
    FDA_APPROVAL = "fda_approval"
    FDA_REJECTION = "fda_rejection"
    BREAKTHROUGH_DESIGNATION = "breakthrough_designation"
    FAST_TRACK_DESIGNATION = "fast_track_designation"
    ORPHAN_DESIGNATION = "orphan_designation"

    # Business
    PARTNERSHIP = "partnership"
    LICENSING_DEAL = "licensing_deal"
    ACQUISITION = "acquisition"
    FINANCING = "financing"

    # Corporate announcements
    PRESS_RELEASE = "press_release"
    SEC_FILING = "sec_filing"
    EARNINGS_CALL = "earnings_call"

    # Safety
    CLINICAL_HOLD = "clinical_hold"
    SAFETY_SIGNAL = "safety_signal"

    # Other
    OTHER = "other"


class EventSource(BaseModel):
    """Link to the evidence supporting this event."""

    evidence_id: str
    evidence_type: str
    url: str
    snippet: str | None = None
    snippet_offsets: list[SnippetOffset] | None = None


class Event(BaseModel):
    """
    A discrete event in the clinical development timeline.

    Stored at: data/events/<slug>/<event_id>.json

    Events are immutable. Corrections create new events with
    `supersedes` pointing to the incorrect event.
    """

    model_config = ConfigDict(extra="forbid")

    # Identity (content-addressed from type + date + description hash)
    id: str
    event_type: EventType

    # Temporal
    event_date: date
    event_date_precision: Literal["day", "month", "quarter", "year"] = "day"
    announced_date: date | None = None

    # Description
    title: str
    description: str

    # Linked entities
    asset_slug: str
    trial_nct_ids: list[str] = Field(default_factory=list)

    # Evidence
    sources: list[EventSource] = Field(default_factory=list)

    # Extracted data
    extracted_outcomes: list[str] = Field(default_factory=list)  # outcome IDs
    extracted_rationales: list[str] = Field(default_factory=list)  # rationale IDs

    # Event sourcing metadata
    created_at: datetime = Field(default_factory=datetime.utcnow)
    created_by: str = "system"  # or user identifier
    supersedes: str | None = None  # ID of event this corrects
    superseded_by: str | None = None  # ID of event that corrects this

    # Confidence
    confidence: float | None = None
    is_verified: bool = False

    # Schema version
    schema_version: str = "1.0.0"

    @classmethod
    def generate_id(
        cls,
        event_type: EventType,
        event_date: date,
        title: str,
    ) -> str:
        """Generate content-addressed event ID."""
        import hashlib

        content = f"{event_type.value}:{event_date.isoformat()}:{title}"
        return hashlib.sha256(content.encode()).hexdigest()[:12]


class EventLog(BaseModel):
    """
    Append-only log of all events for an asset.

    Used for event replay and audit trail.
    Stored at: data/events/<slug>/_log.json
    """

    asset_slug: str
    events: list[Event] = Field(default_factory=list)
    last_updated: datetime = Field(default_factory=datetime.utcnow)

    def append(self, event: Event) -> None:
        """Append event to log and update timestamp."""
        self.events.append(event)
        self.last_updated = datetime.utcnow()

    def get_events_by_type(self, event_type: EventType) -> list[Event]:
        """Get all events of a specific type."""
        return [e for e in self.events if e.event_type == event_type]

    def get_events_in_range(self, start: date, end: date) -> list[Event]:
        """Get events within a date range."""
        return [e for e in self.events if start <= e.event_date <= end]

    def get_events_for_trial(self, nct_id: str) -> list[Event]:
        """Get all events linked to a specific trial."""
        return [e for e in self.events if nct_id in e.trial_nct_ids]

    def get_sorted_events(self) -> list[Event]:
        """Get events sorted by date."""
        return sorted(self.events, key=lambda e: e.event_date)

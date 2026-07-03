"""Deterministic event extraction from trials and evidence."""

from __future__ import annotations

from datetime import date, datetime

from trial_data.models.event import Event, EventLog, EventSource, EventType
from trial_data.models.evidence import (
    DrugLabelMetadata,
    EMAMetadata,
    EvidenceItem,
    FDAMetadata,
    NewsMetadata,
    PatentMetadata,
    PublicationMetadata,
    SECMetadata,
)
from trial_data.models.trial import TrialNormalized, TrialStatus

_STARTED_STATUSES = {
    TrialStatus.RECRUITING,
    TrialStatus.ENROLLING_BY_INVITATION,
    TrialStatus.ACTIVE_NOT_RECRUITING,
    TrialStatus.COMPLETED,
    TrialStatus.TERMINATED,
    TrialStatus.SUSPENDED,
}

_PRIMARY_COMPLETED_STATUSES = {
    TrialStatus.ACTIVE_NOT_RECRUITING,
    TrialStatus.COMPLETED,
}

_DATE_FORMATS = [
    "%Y-%m-%d",
    "%Y%m%d",
    "%b %d, %Y",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%Y",
]


def _safe_parse_date(date_str: str | None) -> date | None:
    """Try multiple date formats, return None on failure."""
    if not date_str:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(date_str, fmt).date()
        except ValueError:
            continue
    return None


class EventBuilder:
    def __init__(self, asset_slug: str):
        self.asset_slug = asset_slug

    def build_event_log(
        self,
        trials: list[TrialNormalized],
        evidence: list[EvidenceItem],
    ) -> EventLog:
        seen_ids: set[str] = set()
        events: list[Event] = []

        for trial in trials:
            for event in self._events_from_trial(trial):
                if event.id not in seen_ids:
                    seen_ids.add(event.id)
                    events.append(event)

        for item in evidence:
            for event in self._events_from_evidence(item):
                if event.id not in seen_ids:
                    seen_ids.add(event.id)
                    events.append(event)

        events.sort(key=lambda e: e.event_date)

        log = EventLog(asset_slug=self.asset_slug)
        log.events = events
        return log

    # ------------------------------------------------------------------
    # Trial events
    # ------------------------------------------------------------------

    def _events_from_trial(
        self, trial: TrialNormalized
    ) -> list[Event]:
        events: list[Event] = []
        label = trial.acronym or trial.nct_id
        source = EventSource(
            evidence_id=trial.nct_id,
            evidence_type="clinicaltrials",
            url=trial.provenance.url,
        )
        desc = self._trial_description(trial)

        # TRIAL_REGISTERED
        if trial.first_posted:
            events.append(
                self._make_event(
                    EventType.TRIAL_REGISTERED,
                    trial.first_posted,
                    f"{label} registered",
                    desc,
                    trial.nct_id,
                    source,
                    confidence=1.0,
                )
            )

        # TRIAL_STARTED
        if (
            trial.start_date
            and trial.overall_status in _STARTED_STATUSES
        ):
            events.append(
                self._make_event(
                    EventType.TRIAL_STARTED,
                    trial.start_date,
                    f"{label} started",
                    desc,
                    trial.nct_id,
                    source,
                    confidence=0.95,
                )
            )

        # TRIAL_PRIMARY_COMPLETED
        if (
            trial.primary_completion_date
            and trial.overall_status in _PRIMARY_COMPLETED_STATUSES
        ):
            events.append(
                self._make_event(
                    EventType.TRIAL_PRIMARY_COMPLETED,
                    trial.primary_completion_date,
                    f"{label} primary endpoint completed",
                    desc,
                    trial.nct_id,
                    source,
                    confidence=0.9,
                )
            )

        # TRIAL_COMPLETED
        if (
            trial.completion_date
            and trial.overall_status == TrialStatus.COMPLETED
        ):
            events.append(
                self._make_event(
                    EventType.TRIAL_COMPLETED,
                    trial.completion_date,
                    f"{label} completed",
                    desc,
                    trial.nct_id,
                    source,
                    confidence=1.0,
                )
            )

        # TRIAL_TERMINATED
        if trial.overall_status == TrialStatus.TERMINATED:
            ev_date = trial.completion_date or trial.last_update_posted
            if ev_date:
                events.append(
                    self._make_event(
                        EventType.TRIAL_TERMINATED,
                        ev_date,
                        f"{label} terminated",
                        desc,
                        trial.nct_id,
                        source,
                        confidence=0.9,
                    )
                )

        # TRIAL_SUSPENDED
        if trial.overall_status == TrialStatus.SUSPENDED:
            ev_date = trial.last_update_posted
            if ev_date:
                events.append(
                    self._make_event(
                        EventType.TRIAL_SUSPENDED,
                        ev_date,
                        f"{label} suspended",
                        desc,
                        trial.nct_id,
                        source,
                        confidence=0.8,
                        precision="month",
                    )
                )

        # FULL_RESULTS_POSTED
        if trial.results_first_posted:
            events.append(
                self._make_event(
                    EventType.FULL_RESULTS_POSTED,
                    trial.results_first_posted,
                    f"{label} results posted",
                    desc,
                    trial.nct_id,
                    source,
                    confidence=1.0,
                )
            )

        return events

    # ------------------------------------------------------------------
    # Evidence events
    # ------------------------------------------------------------------

    def _events_from_evidence(
        self, item: EvidenceItem
    ) -> list[Event]:
        meta = item.metadata
        source = EventSource(
            evidence_id=item.id,
            evidence_type=item.evidence_type.value,
            url=item.url,
        )

        if isinstance(meta, PublicationMetadata):
            return self._pub_event(item, meta, source)
        if isinstance(meta, SECMetadata):
            return self._sec_event(item, meta, source)
        if isinstance(meta, FDAMetadata):
            return self._fda_event(item, meta, source)
        if isinstance(meta, DrugLabelMetadata):
            return self._drug_label_event(item, meta, source)
        if isinstance(meta, EMAMetadata):
            return self._ema_event(item, meta, source)
        if isinstance(meta, NewsMetadata):
            return self._news_event(item, meta, source)
        if isinstance(meta, PatentMetadata):
            return self._patent_event(item, meta, source)

        return []

    def _pub_event(
        self,
        item: EvidenceItem,
        meta: PublicationMetadata,
        source: EventSource,
    ) -> list[Event]:
        if not meta.publication_date:
            return []
        ev_date = meta.publication_date.date()
        nct_ids = list(meta.linked_nct_ids)
        return [
            self._make_event(
                EventType.PUBLICATION,
                ev_date,
                item.title,
                item.abstract or item.title,
                nct_ids,
                source,
            )
        ]

    def _sec_event(
        self,
        item: EvidenceItem,
        meta: SECMetadata,
        source: EventSource,
    ) -> list[Event]:
        ev_date = meta.filed_date.date()
        return [
            self._make_event(
                EventType.SEC_FILING,
                ev_date,
                item.title,
                item.abstract or item.title,
                [],
                source,
            )
        ]

    def _fda_event(
        self,
        item: EvidenceItem,
        meta: FDAMetadata,
        source: EventSource,
    ) -> list[Event]:
        ev_date = _safe_parse_date(meta.approval_date)
        if not ev_date:
            return []
        return [
            self._make_event(
                EventType.FDA_APPROVAL,
                ev_date,
                item.title,
                item.abstract or item.title,
                [],
                source,
            )
        ]

    def _drug_label_event(
        self,
        item: EvidenceItem,
        meta: DrugLabelMetadata,
        source: EventSource,
    ) -> list[Event]:
        ev_date = _safe_parse_date(meta.effective_date)
        if not ev_date:
            return []
        return [
            self._make_event(
                EventType.OTHER,
                ev_date,
                item.title,
                item.abstract or item.title,
                [],
                source,
            )
        ]

    def _ema_event(
        self,
        item: EvidenceItem,
        meta: EMAMetadata,
        source: EventSource,
    ) -> list[Event]:
        ev_date = _safe_parse_date(meta.authorization_date)
        if not ev_date:
            return []
        return [
            self._make_event(
                EventType.OTHER,
                ev_date,
                item.title,
                item.abstract or item.title,
                [],
                source,
            )
        ]

    def _news_event(
        self,
        item: EvidenceItem,
        meta: NewsMetadata,
        source: EventSource,
    ) -> list[Event]:
        if not meta.seendate:
            return []
        ev_date = meta.seendate.date()
        return [
            self._make_event(
                EventType.PRESS_RELEASE,
                ev_date,
                item.title,
                item.abstract or item.title,
                [],
                source,
            )
        ]

    def _patent_event(
        self,
        item: EvidenceItem,
        meta: PatentMetadata,
        source: EventSource,
    ) -> list[Event]:
        ev_date = _safe_parse_date(meta.grant_date)
        if not ev_date:
            return []
        return [
            self._make_event(
                EventType.OTHER,
                ev_date,
                item.title,
                item.abstract or item.title,
                [],
                source,
            )
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_event(
        self,
        event_type: EventType,
        event_date: date,
        title: str,
        description: str,
        trial_nct_ids: str | list[str],
        source: EventSource,
        confidence: float | None = None,
        precision: str = "day",
    ) -> Event:
        if isinstance(trial_nct_ids, str):
            trial_nct_ids = [trial_nct_ids]
        return Event(
            id=Event.generate_id(event_type, event_date, title),
            event_type=event_type,
            event_date=event_date,
            event_date_precision=precision,
            title=title,
            description=description,
            asset_slug=self.asset_slug,
            trial_nct_ids=trial_nct_ids,
            sources=[source],
            confidence=confidence,
        )

    @staticmethod
    def _trial_description(trial: TrialNormalized) -> str:
        parts = [f"{trial.get_phase_str()} trial"]
        if trial.enrollment and trial.enrollment.count:
            parts.append(f"N={trial.enrollment.count}")
        if trial.conditions:
            parts.append(", ".join(trial.conditions[:3]))
        return " | ".join(parts)

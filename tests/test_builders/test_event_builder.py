"""Tests for event_builder.py."""

from datetime import date

from trial_data.builders.event_builder import EventBuilder
from trial_data.models.event import EventType


class TestEventBuilderTrialEvents:
    """Test event extraction from trials."""

    def test_completed_trial_produces_all_lifecycle_events(self, trial_p3):
        builder = EventBuilder("tagrisso")
        log = builder.build_event_log([trial_p3], [])

        types = {e.event_type for e in log.events}
        assert EventType.TRIAL_REGISTERED in types
        assert EventType.TRIAL_STARTED in types
        assert EventType.TRIAL_COMPLETED in types
        assert EventType.FULL_RESULTS_POSTED in types

    def test_registered_event_uses_first_posted(self, trial_p1):
        builder = EventBuilder("tagrisso")
        log = builder.build_event_log([trial_p1], [])

        registered = [e for e in log.events if e.event_type == EventType.TRIAL_REGISTERED]
        assert len(registered) == 1
        assert registered[0].event_date == date(2013, 3, 4)

    def test_started_event_uses_start_date(self, trial_p3):
        builder = EventBuilder("tagrisso")
        log = builder.build_event_log([trial_p3], [])

        started = [e for e in log.events if e.event_type == EventType.TRIAL_STARTED]
        assert len(started) == 1
        assert started[0].event_date == date(2014, 8, 1)

    def test_terminated_trial_produces_terminated_event(self, trial_terminated):
        builder = EventBuilder("tagrisso")
        log = builder.build_event_log([trial_terminated], [])

        terminated = [e for e in log.events if e.event_type == EventType.TRIAL_TERMINATED]
        assert len(terminated) == 1
        assert terminated[0].event_date == date(2016, 6, 1)

    def test_terminated_trial_has_no_completed_event(self, trial_terminated):
        builder = EventBuilder("tagrisso")
        log = builder.build_event_log([trial_terminated], [])

        completed = [e for e in log.events if e.event_type == EventType.TRIAL_COMPLETED]
        assert len(completed) == 0

    def test_acronym_used_in_event_title(self, trial_p1):
        builder = EventBuilder("tagrisso")
        log = builder.build_event_log([trial_p1], [])

        registered = [e for e in log.events if e.event_type == EventType.TRIAL_REGISTERED]
        assert "AURA" in registered[0].title

    def test_nct_id_used_when_no_acronym(self, trial_terminated):
        builder = EventBuilder("tagrisso")
        log = builder.build_event_log([trial_terminated], [])

        registered = [e for e in log.events if e.event_type == EventType.TRIAL_REGISTERED]
        assert "NCT99999999" in registered[0].title

    def test_trial_nct_ids_linked(self, trial_p3):
        builder = EventBuilder("tagrisso")
        log = builder.build_event_log([trial_p3], [])

        for event in log.events:
            assert trial_p3.nct_id in event.trial_nct_ids

    def test_events_sorted_chronologically(self, trial_p3):
        builder = EventBuilder("tagrisso")
        log = builder.build_event_log([trial_p3], [])

        dates = [e.event_date for e in log.events]
        assert dates == sorted(dates)


class TestEventBuilderEvidenceEvents:
    """Test event extraction from evidence items."""

    def test_publication_event_from_evidence(self, publication_evidence):
        builder = EventBuilder("tagrisso")
        log = builder.build_event_log([], [publication_evidence])

        pubs = [e for e in log.events if e.event_type == EventType.PUBLICATION]
        assert len(pubs) == 1
        assert pubs[0].event_date == date(2018, 1, 11)
        assert "NCT02296125" in pubs[0].trial_nct_ids

    def test_fda_approval_event_from_evidence(self, fda_evidence):
        builder = EventBuilder("tagrisso")
        log = builder.build_event_log([], [fda_evidence])

        approvals = [e for e in log.events if e.event_type == EventType.FDA_APPROVAL]
        assert len(approvals) == 1
        assert approvals[0].event_date == date(2015, 11, 13)


class TestEventBuilderDeduplication:
    """Test event deduplication and combined output."""

    def test_duplicate_events_deduplicated(self, trial_p3):
        builder = EventBuilder("tagrisso")
        # Passing the same trial twice should not produce duplicates
        log = builder.build_event_log([trial_p3, trial_p3], [])

        ids = [e.id for e in log.events]
        assert len(ids) == len(set(ids))

    def test_content_addressed_ids_are_deterministic(self, trial_p3):
        builder = EventBuilder("tagrisso")
        log1 = builder.build_event_log([trial_p3], [])
        log2 = builder.build_event_log([trial_p3], [])

        ids1 = sorted(e.id for e in log1.events)
        ids2 = sorted(e.id for e in log2.events)
        assert ids1 == ids2

    def test_combined_trials_and_evidence(self, trial_p3, publication_evidence):
        builder = EventBuilder("tagrisso")
        log = builder.build_event_log([trial_p3], [publication_evidence])

        types = {e.event_type for e in log.events}
        assert EventType.TRIAL_REGISTERED in types
        assert EventType.PUBLICATION in types
        assert len(log.events) > 1

    def test_missing_date_fields_skipped(self, sample_provenance):
        """Trial with no dates should produce no events."""
        from trial_data.models.trial import StudyType, TrialNormalized, TrialStatus

        trial = TrialNormalized(
            nct_id="NCT00000001",
            brief_title="No Dates Trial",
            overall_status=TrialStatus.NOT_YET_RECRUITING,
            study_type=StudyType.INTERVENTIONAL,
            provenance=sample_provenance,
        )
        builder = EventBuilder("tagrisso")
        log = builder.build_event_log([trial], [])
        assert len(log.events) == 0

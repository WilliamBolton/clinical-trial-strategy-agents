"""Tests for the decision evaluator — episode construction, scoring, normalization."""

from datetime import date

import pytest

from trial_data.eval.decision_evaluator import (
    DecisionEpisode,
    EpisodeScore,
    IndicationAction,
    LLMPrediction,
    ProgramData,
    ProgramState,
    _extract_indication,
    _extract_phase,
    _parse_revenue_period,
    _score_episode,
    _strip_biomarkers,
    build_episodes,
    build_prediction_prompt,
    build_report,
    build_temporal_episodes,
    normalize_indication,
    score_indication_match,
)
from trial_data.models.asset import Asset, CompanyIdentifier
from trial_data.models.trial import TrialNormalized


# ── Fixtures ──


def _make_trial(
    nct_id: str,
    start_date: str | None = None,
    pcd: str | None = None,
    phases: list[str] | None = None,
    conditions: list[str] | None = None,
    acronym: str | None = None,
    enrollment: int | None = None,
    is_sponsor: bool = True,
    why_stopped: str | None = None,
) -> TrialNormalized:
    """Create a minimal TrialNormalized for testing."""
    from trial_data.models.provenance import Provenance

    return TrialNormalized(
        nct_id=nct_id,
        brief_title=f"Test Trial {nct_id}",
        overall_status="Completed" if pcd else "Recruiting",
        study_type="Interventional",
        start_date=date.fromisoformat(start_date) if start_date else None,
        primary_completion_date=date.fromisoformat(pcd) if pcd else None,
        phases=phases or ["Phase 2"],
        conditions=conditions or ["Non-Small Cell Lung Cancer"],
        acronym=acronym,
        enrollment={"count": enrollment, "type": "ACTUAL"} if enrollment else None,
        is_sponsor_trial=is_sponsor,
        why_stopped=why_stopped,
        provenance=Provenance.create(
            url="https://clinicaltrials.gov",
            content=b"test",
        ),
    )


def _make_asset() -> Asset:
    return Asset(
        slug="testdrug",
        name="TestDrug",
        synonyms=["TD-001"],
        sponsor=CompanyIdentifier(name="TestPharma", ticker="TST"),
        mechanism_of_action="test kinase inhibitor",
        drug_target="TEST",
        indication="NSCLC",
    )


def _make_program_data(
    trials: list[TrialNormalized] | None = None,
    outcomes: dict | None = None,
    snapshots: dict | None = None,
) -> ProgramData:
    if trials is None:
        trials = [
            _make_trial("NCT00000001", "2013-01-01", "2014-06-01", ["Phase 1"],
                        ["NSCLC"], "TRIAL_A", 50),
            _make_trial("NCT00000002", "2014-03-01", "2015-09-01", ["Phase 2"],
                        ["NSCLC"], "TRIAL_B", 200),
            _make_trial("NCT00000003", "2015-01-01", "2017-03-01", ["Phase 3"],
                        ["NSCLC"], "TRIAL_C", 500),
            _make_trial("NCT00000004", "2016-06-01", None, ["Phase 2"],
                        ["Breast Cancer"], "TRIAL_D", 100),
        ]

    trial_dict = {t.nct_id: t for t in trials}
    return ProgramData(
        slug="testdrug",
        asset=_make_asset(),
        trials=trial_dict,
        sponsor_trials={k: v for k, v in trial_dict.items() if v.is_sponsor_trial},
        outcomes=outcomes or {},
        snapshots=snapshots or {},
    )


# ── Indication Normalization Tests ──


class TestNormalizeIndication:
    def test_exact_alias(self):
        assert normalize_indication("NSCLC") == "non-small cell lung cancer"

    def test_case_insensitive(self):
        assert normalize_indication("nsclc") == "non-small cell lung cancer"

    def test_strip_prefix(self):
        result = normalize_indication("Advanced Non-Small Cell Lung Cancer")
        assert "non-small" in result

    def test_strip_metastatic(self):
        result = normalize_indication("Metastatic Breast Cancer")
        assert result == "breast cancer"

    def test_unknown_passthrough(self):
        assert normalize_indication("Rare Disease X") == "rare disease x"

    def test_compound_prefix(self):
        result = normalize_indication("Locally Advanced or Metastatic NSCLC")
        assert result == "non-small cell lung cancer"


class TestScoreIndicationMatch:
    def test_exact_match(self):
        match, sim = score_indication_match("NSCLC", "Non-Small Cell Lung Cancer")
        assert match is True
        assert sim == 1.0

    def test_substring_match(self):
        match, sim = score_indication_match(
            "non-small cell lung cancer",
            "egfr-positive non-small cell lung cancer",
        )
        assert match is True
        assert sim == 0.8

    def test_same_base_disease(self):
        match, sim = score_indication_match(
            "EGFR+ non-small cell lung cancer",
            "ALK-positive non-small cell lung cancer",
        )
        # After stripping biomarkers, both become "non-small cell lung cancer"
        assert sim == 0.5

    def test_no_match(self):
        match, sim = score_indication_match("Breast Cancer", "NSCLC")
        assert match is False
        assert sim == 0.0


class TestStripBiomarkers:
    def test_egfr(self):
        assert _strip_biomarkers("egfr-positive non-small cell lung cancer") == "non-small cell lung cancer"

    def test_no_biomarker(self):
        assert _strip_biomarkers("breast cancer") == "breast cancer"


# ── State Construction Tests ──


# ── Episode Construction Tests ──


class TestBuildTemporalEpisodes:
    def test_segments_program_into_windows(self):
        data = _make_program_data()
        episodes = build_temporal_episodes(data, window_months=12, context_level=1)
        # Every episode is a temporal window covering >=1 sponsor trial launch.
        assert episodes
        assert all(ep.mode == "temporal" for ep in episodes)
        assert all(ep.window_actions for ep in episodes)
        # Every launched sponsor trial appears in exactly one window.
        recalled = {a.nct_id for ep in episodes for a in ep.window_actions}
        assert recalled == set(data.sponsor_trials)

    def test_window_state_excludes_future_trials(self):
        data = _make_program_data()
        episodes = build_temporal_episodes(data, window_months=12, context_level=1)
        for ep in episodes:
            state_ids = (
                {t["nct_id"] for t in ep.state.completed_trials}
                | {t["nct_id"] for t in ep.state.ongoing_trials}
            )
            # A window's own launches must not leak into its state.
            assert not state_ids & {a.nct_id for a in ep.window_actions}

    def test_post_cutoff_tagging(self):
        data = _make_program_data()
        episodes = build_temporal_episodes(
            data, window_months=6, context_level=1, cutoff_date=date(2014, 12, 31)
        )
        assert any(ep.is_post_cutoff for ep in episodes)
        for ep in episodes:
            assert ep.is_post_cutoff == (ep.window_start > date(2014, 12, 31))


class TestBuildEpisodes:
    def test_temporal_mode_dispatch(self):
        data = _make_program_data()
        eps = build_episodes(data, mode="temporal_6")
        assert all(ep.mode == "temporal" for ep in eps)

    def test_non_temporal_mode_raises(self):
        data = _make_program_data()
        with pytest.raises(ValueError, match="Unknown episode mode"):
            build_episodes(data, mode="edge")


# ── Scoring Tests ──


class TestScoreEpisode:
    def test_prediction_exact_match(self):
        prediction = LLMPrediction(
            episode_id="test",
            predicted_indication="Non-Small Cell Lung Cancer",
            predicted_phase="Phase 2",
        )
        episode = DecisionEpisode(
            episode_id="test",
            mode="edge",
            slug="test",
            state=ProgramState(
                decision_date=date(2015, 1, 1),
                slug="test",
                drug_name="Test",
            ),
            action=IndicationAction(
                indication="NSCLC",
                phase="Phase 2",
                relationship_type="phase_progression",
                target_nct_id="NCT00000001",
            ),
            source_edge_ids=["e1"],
        )
        score = _score_episode(prediction, episode, "prediction")
        assert score.indication_match is True
        assert score.phase_match is True
        assert score.indication_and_phase_match is True

    def test_prediction_wrong_phase(self):
        prediction = LLMPrediction(
            episode_id="test",
            predicted_indication="NSCLC",
            predicted_phase="Phase 3",
        )
        episode = DecisionEpisode(
            episode_id="test",
            mode="edge",
            slug="test",
            state=ProgramState(
                decision_date=date(2015, 1, 1),
                slug="test",
                drug_name="Test",
            ),
            action=IndicationAction(
                indication="NSCLC",
                phase="Phase 2",
                relationship_type="phase_progression",
                target_nct_id="NCT00000001",
            ),
            source_edge_ids=["e1"],
        )
        score = _score_episode(prediction, episode, "prediction")
        assert score.indication_match is True
        assert score.phase_match is False
        assert score.indication_and_phase_match is False

# ── Report Tests ──


class TestBuildReport:
    def test_prediction_report(self):
        episodes = [
            DecisionEpisode(
                episode_id="ep1", mode="edge", slug="test",
                state=ProgramState(decision_date=date(2015, 1, 1), slug="test", drug_name="Test"),
                action=IndicationAction(indication="NSCLC", phase="Phase 2",
                                        relationship_type="phase_progression", target_nct_id="N1"),
                source_edge_ids=["e1"],
            ),
            DecisionEpisode(
                episode_id="ep2", mode="edge", slug="test",
                state=ProgramState(decision_date=date(2016, 1, 1), slug="test", drug_name="Test"),
                action=IndicationAction(indication="Breast", phase="Phase 3",
                                        relationship_type="indication_expansion", target_nct_id="N2"),
                source_edge_ids=["e2"],
            ),
        ]
        scores = [
            EpisodeScore(episode_id="ep1", indication_match=True, phase_match=True,
                         indication_and_phase_match=True, indication_similarity=1.0),
            EpisodeScore(episode_id="ep2", indication_match=False, phase_match=False,
                         indication_and_phase_match=False, indication_similarity=0.0),
        ]
        report = build_report("test", "edge", "prediction", "gpt-4o", 2, episodes, scores)
        assert report.indication_match_rate == 0.5
        assert report.phase_match_rate == 0.5
        assert report.indication_and_phase_match_rate == 0.5
        assert report.mean_indication_similarity == 0.5
        assert "phase_progression" in report.by_relationship_type
        assert "indication_expansion" in report.by_relationship_type


# ── Prompt Tests ──


class TestPromptConstruction:
    def test_prediction_prompt_l0_minimal(self):
        episode = DecisionEpisode(
            episode_id="test", mode="edge", slug="test",
            state=ProgramState(
                decision_date=date(2015, 1, 1),
                slug="test",
                drug_name="TestDrug",
                drug_mechanism="kinase inhibitor",
            ),
            action=IndicationAction(
                indication="NSCLC", phase="Phase 3",
                relationship_type="confirmatory", target_nct_id="NCT00000001",
            ),
            source_edge_ids=["e1"],
        )
        msgs = build_prediction_prompt(episode, context_level=0)
        assert len(msgs) == 2
        assert "TestDrug" in msgs[1]["content"]
        assert "Completed Trials" not in msgs[1]["content"]

    def test_prediction_prompt_l2_full(self):
        episode = DecisionEpisode(
            episode_id="test", mode="edge", slug="test",
            state=ProgramState(
                decision_date=date(2015, 1, 1),
                slug="test",
                drug_name="TestDrug",
                completed_trials=[{
                    "nct_id": "NCT00000001", "acronym": "TRIAL_A",
                    "phases": ["Phase 1"], "conditions": ["NSCLC"],
                    "enrollment": 50, "completion_date": "2014-06-01",
                    "outcome_data": {"outcome": "success"},
                }],
                epidemiology={"cancer_site": "Lung", "new_cases_us": 230000},
            ),
            action=IndicationAction(
                indication="NSCLC", phase="Phase 3",
                relationship_type="confirmatory", target_nct_id="NCT00000002",
            ),
            source_edge_ids=["e1"],
        )
        msgs = build_prediction_prompt(episode, context_level=2)
        content = msgs[1]["content"]
        assert "Completed Trials" in content
        assert "TRIAL_A" in content
        assert "success" in content
        assert "Epidemiological" in content

# ── Revenue Period Parsing ──


class TestParseRevenuePeriod:
    def test_quarter(self):
        assert _parse_revenue_period("Q1 2024") == date(2024, 3, 28)

    def test_fy(self):
        assert _parse_revenue_period("FY 2024") == date(2024, 12, 31)

    def test_invalid(self):
        assert _parse_revenue_period("invalid") is None

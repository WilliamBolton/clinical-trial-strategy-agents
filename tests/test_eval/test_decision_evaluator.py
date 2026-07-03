"""Tests for the decision evaluator — episode construction, scoring, normalization."""

from datetime import date

import pytest

from trial_data.eval.decision_evaluator import (
    DecisionEpisode,
    EpisodeOutcome,
    EpisodeScore,
    EvaluationReport,
    IndicationAction,
    LLMPrediction,
    ProgramData,
    ProgramState,
    _build_action,
    _build_outcome,
    _extract_indication,
    _extract_phase,
    _parse_revenue_period,
    _score_episode,
    _strip_biomarkers,
    build_edge_episodes,
    build_episodes,
    build_prediction_prompt,
    build_ranking_prompt,
    build_report,
    build_sequential_episodes,
    build_state,
    build_wave_episodes,
    generate_candidates,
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
    edges: list[dict] | None = None,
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
    if edges is None:
        edges = [
            {"source_nct_id": "NCT00000001", "target_nct_id": "NCT00000002",
             "relationship_type": "phase_progression"},
            {"source_nct_id": "NCT00000001", "target_nct_id": "NCT00000003",
             "relationship_type": "confirmatory"},
            {"source_nct_id": "NCT00000002", "target_nct_id": "NCT00000004",
             "relationship_type": "indication_expansion"},
        ]

    trial_dict = {t.nct_id: t for t in trials}
    return ProgramData(
        slug="testdrug",
        asset=_make_asset(),
        trials=trial_dict,
        sponsor_trials={k: v for k, v in trial_dict.items() if v.is_sponsor_trial},
        edges=edges,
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


class TestBuildState:
    def test_partitions_trials_correctly(self):
        data = _make_program_data()
        # Decision date: 2015-06-01
        # NCT00000001: completed (pcd 2014-06-01 < 2015-06-01)
        # NCT00000002: ongoing (started 2014-03-01, pcd 2015-09-01 > 2015-06-01)
        # NCT00000003: ongoing (started 2015-01-01, pcd 2017-03-01)
        # NCT00000004: future (started 2016-06-01 > 2015-06-01)
        state = build_state(
            data, date(2015, 6, 1), ["NCT00000001"], "NCT00000003",
            context_level=1,
        )
        # NCT00000003 is the target — excluded from state
        completed_ids = [t["nct_id"] for t in state.completed_trials]
        ongoing_ids = [t["nct_id"] for t in state.ongoing_trials]
        assert "NCT00000001" in completed_ids
        assert "NCT00000002" in ongoing_ids
        assert "NCT00000003" not in completed_ids and "NCT00000003" not in ongoing_ids
        assert "NCT00000004" not in completed_ids and "NCT00000004" not in ongoing_ids

    def test_context_level_0_empty(self):
        data = _make_program_data()
        state = build_state(data, date(2015, 6, 1), ["NCT00000001"], "NCT00000003", context_level=0)
        assert state.completed_trials == []
        assert state.ongoing_trials == []
        assert state.drug_name == "TestDrug"

    def test_context_level_2_includes_outcomes(self):
        outcomes = {
            "NCT00000001": {
                "overall_outcome": "success",
                "key_efficacy": [{"endpoint": "ORR", "value_OG000": "61%"}],
            }
        }
        data = _make_program_data(outcomes=outcomes)
        state = build_state(data, date(2015, 6, 1), ["NCT00000001"], "NCT00000003", context_level=2)
        completed = [t for t in state.completed_trials if t["nct_id"] == "NCT00000001"]
        assert len(completed) == 1
        assert "outcome_data" in completed[0]
        assert completed[0]["outcome_data"]["outcome"] == "success"

    def test_triggering_trial_included(self):
        data = _make_program_data()
        state = build_state(data, date(2015, 6, 1), ["NCT00000001"], "NCT00000003", context_level=1)
        assert len(state.triggering_trials) == 1
        assert state.triggering_trials[0]["nct_id"] == "NCT00000001"


# ── Episode Construction Tests ──


class TestBuildEdgeEpisodes:
    def test_builds_correct_count(self):
        data = _make_program_data()
        episodes = build_edge_episodes(data)
        assert len(episodes) == 3  # 3 edges

    def test_episode_structure(self):
        data = _make_program_data()
        episodes = build_edge_episodes(data)
        ep = episodes[0]
        assert ep.mode == "edge"
        assert ep.slug == "testdrug"
        assert ep.action.target_nct_id == "NCT00000002"
        assert ep.action.phase == "Phase 2"
        assert ep.action.relationship_type == "phase_progression"

    def test_post_cutoff_tagging(self):
        data = _make_program_data()
        cutoff = date(2014, 12, 31)
        episodes = build_edge_episodes(data, cutoff_date=cutoff)
        # NCT00000002 starts 2014-03-01 (before cutoff)
        # NCT00000003 starts 2015-01-01 (after cutoff)
        # NCT00000004 starts 2016-06-01 (after cutoff)
        post_cutoff = [ep for ep in episodes if ep.is_post_cutoff]
        assert len(post_cutoff) == 2

    def test_skips_trials_without_start_date(self):
        trials = [
            _make_trial("NCT00000001", "2013-01-01", "2014-06-01"),
            _make_trial("NCT00000002", None, None),  # No start date
        ]
        edges = [{"source_nct_id": "NCT00000001", "target_nct_id": "NCT00000002",
                   "relationship_type": "phase_progression"}]
        data = _make_program_data(trials=trials, edges=edges)
        episodes = build_edge_episodes(data)
        assert len(episodes) == 0


class TestBuildSequentialEpisodes:
    def test_filters_to_sequential(self):
        data = _make_program_data()
        episodes = build_sequential_episodes(data)
        # Edge NCT00000001→NCT00000002: NCT00000001 pcd=2014-06-01, NCT00000002 start=2014-03-01
        #   NOT sequential (target started before source completed)
        # Edge NCT00000001→NCT00000003: NCT00000001 pcd=2014-06-01, NCT00000003 start=2015-01-01
        #   IS sequential
        # Edge NCT00000002→NCT00000004: NCT00000002 pcd=2015-09-01, NCT00000004 start=2016-06-01
        #   IS sequential
        assert len(episodes) == 2
        target_ids = [ep.action.target_nct_id for ep in episodes]
        assert "NCT00000003" in target_ids
        assert "NCT00000004" in target_ids
        assert "NCT00000002" not in target_ids

    def test_mode_is_sequential(self):
        data = _make_program_data()
        episodes = build_sequential_episodes(data)
        for ep in episodes:
            assert ep.mode == "sequential"


class TestBuildWaveEpisodes:
    def test_clusters_concurrent_trials(self):
        # NCT00000002 starts 2014-03-01, NCT00000003 starts 2015-01-01
        # With 12-month window, they should be in same wave
        data = _make_program_data()
        episodes = build_wave_episodes(data, window_months=12)
        # NCT00000002 (2014-03) and NCT00000003 (2015-01) are within 12 months
        # NCT00000004 (2016-06) is more than 12 months later
        assert len(episodes) >= 1

    def test_small_window_separates(self):
        data = _make_program_data()
        episodes = build_wave_episodes(data, window_months=3)
        # 3-month window should separate most trials
        assert len(episodes) >= 2


class TestBuildEpisodes:
    def test_mode_dispatch(self):
        data = _make_program_data()
        edge_eps = build_episodes(data, mode="edge")
        seq_eps = build_episodes(data, mode="sequential")
        wave_eps = build_episodes(data, mode="wave")
        assert len(edge_eps) >= len(seq_eps)
        assert all(ep.mode == "edge" for ep in edge_eps)
        assert all(ep.mode == "sequential" for ep in seq_eps)
        assert all(ep.mode == "wave" for ep in wave_eps)

    def test_invalid_mode_raises(self):
        data = _make_program_data()
        with pytest.raises(ValueError, match="Unknown episode mode"):
            build_episodes(data, mode="invalid")


# ── Candidate Generation Tests ──


class TestGenerateCandidates:
    def test_includes_correct_answer(self):
        data = _make_program_data()
        episodes = build_edge_episodes(data)
        candidates = generate_candidates(episodes[0], data, n=4)
        correct = episodes[0].action
        assert any(
            c.target_nct_id == correct.target_nct_id for c in candidates
        )

    def test_respects_n(self):
        data = _make_program_data()
        episodes = build_edge_episodes(data)
        candidates = generate_candidates(episodes[0], data, n=3)
        assert len(candidates) <= 3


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

    def test_ranking_score(self):
        prediction = LLMPrediction(
            episode_id="test",
            predicted_indication="Breast Cancer",
            ranked_candidates=[
                {"indication": "breast cancer", "rank": 1},
                {"indication": "nsclc", "rank": 2},
                {"indication": "melanoma", "rank": 3},
            ],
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
                indication="Non-Small Cell Lung Cancer",
                phase="Phase 2",
                relationship_type="indication_expansion",
                target_nct_id="NCT00000001",
            ),
            source_edge_ids=["e1"],
        )
        candidates = [
            IndicationAction(indication="NSCLC", phase="Phase 2",
                             relationship_type="x", target_nct_id="NCT00000001"),
            IndicationAction(indication="Breast Cancer", phase="Phase 2",
                             relationship_type="x", target_nct_id="NCT00000002"),
        ]
        score = _score_episode(prediction, episode, "ranking", candidates)
        assert score.correct_rank == 2
        assert score.mrr == 0.5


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

    def test_ranking_prompt_includes_candidates(self):
        episode = DecisionEpisode(
            episode_id="test", mode="edge", slug="test",
            state=ProgramState(
                decision_date=date(2015, 1, 1), slug="test", drug_name="TestDrug",
            ),
            action=IndicationAction(
                indication="NSCLC", phase="Phase 3",
                relationship_type="confirmatory", target_nct_id="NCT00000001",
            ),
            source_edge_ids=["e1"],
        )
        candidates = [
            IndicationAction(indication="NSCLC", phase="Phase 3",
                             relationship_type="x", target_nct_id="NCT00000001"),
            IndicationAction(indication="Breast Cancer", phase="Phase 2",
                             relationship_type="x", target_nct_id="NCT00000002"),
        ]
        msgs = build_ranking_prompt(episode, candidates, context_level=0)
        content = msgs[1]["content"]
        assert "NSCLC" in content
        assert "Breast Cancer" in content
        assert "Rank" in content


# ── Revenue Period Parsing ──


class TestParseRevenuePeriod:
    def test_quarter(self):
        assert _parse_revenue_period("Q1 2024") == date(2024, 3, 28)

    def test_fy(self):
        assert _parse_revenue_period("FY 2024") == date(2024, 12, 31)

    def test_invalid(self):
        assert _parse_revenue_period("invalid") is None

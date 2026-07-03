"""Tests for CTO evaluator — multi-slice existence scoring."""

from datetime import datetime

from trial_data.eval.cto_evaluator import CTOEvaluator, _compute_existence
from trial_data.eval.cto_loader import CTOEdge
from trial_data.models.extraction import TrialLineage, TrialLineageType


def _make_lineage(source: str, target: str, ltype: TrialLineageType) -> TrialLineage:
    return TrialLineage(
        source_nct_id=source,
        target_nct_id=target,
        lineage_type=ltype,
        confidence=0.8,
        inferred_by="heuristic",
        inference_date=datetime(2026, 1, 1),
    )


def _make_cto(source: str, target: str, strong: bool = True) -> CTOEdge:
    return CTOEdge(
        source_nct_id=source,
        target_nct_id=target,
        cross_encoder_score=0.5 if strong else None,
        is_strong=strong,
    )


class TestComputeExistence:
    def test_perfect_overlap(self):
        pred = {("A", "B"), ("C", "D")}
        gt = {("A", "B"), ("C", "D")}
        score = _compute_existence("test", pred, gt)
        assert score.precision == 1.0
        assert score.recall == 1.0
        assert score.f1 == 1.0
        assert score.true_positives == 2
        assert score.false_positives == 0
        assert score.false_negatives == 0

    def test_no_overlap(self):
        pred = {("A", "B")}
        gt = {("C", "D")}
        score = _compute_existence("test", pred, gt)
        assert score.precision == 0.0
        assert score.recall == 0.0
        assert score.f1 == 0.0
        assert score.true_positives == 0
        assert score.false_positives == 1
        assert score.false_negatives == 1

    def test_partial_overlap(self):
        pred = {("A", "B"), ("C", "D"), ("E", "F")}
        gt = {("A", "B"), ("G", "H")}
        score = _compute_existence("test", pred, gt)
        assert score.true_positives == 1
        assert score.false_positives == 2
        assert score.false_negatives == 1
        assert score.precision == 1 / 3
        assert score.recall == 1 / 2

    def test_empty_predicted(self):
        score = _compute_existence("test", set(), {("A", "B")})
        assert score.precision == 0.0
        assert score.recall == 0.0
        assert score.f1 == 0.0

    def test_empty_ground_truth(self):
        score = _compute_existence("test", {("A", "B")}, set())
        assert score.precision == 0.0
        assert score.recall == 0.0
        assert score.f1 == 0.0
        assert score.false_positives == 1

    def test_both_empty(self):
        score = _compute_existence("test", set(), set())
        assert score.precision == 0.0
        assert score.recall == 0.0
        assert score.f1 == 0.0


class TestCTOEvaluator:
    def test_four_slices_returned(self):
        predicted = [
            _make_lineage("A", "B", TrialLineageType.PHASE_PROGRESSION),
        ]
        cto = [_make_cto("A", "B", strong=True)]

        result = CTOEvaluator().evaluate(predicted, cto, slug="test")
        assert len(result.slices) == 4
        names = {s.slice_name for s in result.slices}
        assert names == {
            "all_vs_strong", "all_vs_all",
            "phase_prog_vs_strong", "phase_prog_vs_all",
        }

    def test_strong_vs_all_distinction(self):
        """Adding weak links to CTO changes the all_vs_all score."""
        predicted = [
            _make_lineage("A", "B", TrialLineageType.PHASE_PROGRESSION),
        ]
        cto = [
            _make_cto("A", "B", strong=True),
            _make_cto("C", "D", strong=False),  # weak link not in predicted
        ]

        result = CTOEvaluator().evaluate(predicted, cto, slug="test")
        strong_slice = next(s for s in result.slices if s.slice_name == "all_vs_strong")
        all_slice = next(s for s in result.slices if s.slice_name == "all_vs_all")

        # vs strong only: P=1, R=1
        assert strong_slice.recall == 1.0
        # vs all: P=1, R=0.5 (missed weak C→D)
        assert all_slice.recall == 0.5

    def test_phase_progression_filter(self):
        """Only PHASE_PROGRESSION edges in phase_prog slices."""
        predicted = [
            _make_lineage("A", "B", TrialLineageType.PHASE_PROGRESSION),
            _make_lineage("C", "D", TrialLineageType.NEW_INDICATION),
        ]
        cto = [
            _make_cto("A", "B", strong=True),
            _make_cto("C", "D", strong=True),
        ]

        result = CTOEvaluator().evaluate(predicted, cto, slug="test")
        all_slice = next(s for s in result.slices if s.slice_name == "all_vs_strong")
        pp_slice = next(s for s in result.slices if s.slice_name == "phase_prog_vs_strong")

        # all: 2 predicted, 2 ground truth, 2 TP
        assert all_slice.true_positives == 2
        assert all_slice.predicted_count == 2

        # phase_prog: 1 predicted (only A→B), 2 ground truth, 1 TP
        assert pp_slice.predicted_count == 1
        assert pp_slice.true_positives == 1

    def test_empty_cto_edges(self):
        predicted = [
            _make_lineage("A", "B", TrialLineageType.PHASE_PROGRESSION),
        ]
        result = CTOEvaluator().evaluate(predicted, [], slug="test")

        for s in result.slices:
            assert s.ground_truth_count == 0
            assert s.true_positives == 0

    def test_cto_coverage(self):
        """Coverage counts how many of our edge NCT IDs appear in CTO."""
        predicted = [
            _make_lineage("A", "B", TrialLineageType.PHASE_PROGRESSION),
            _make_lineage("C", "D", TrialLineageType.NEW_INDICATION),
        ]
        # CTO only has A and B
        cto = [_make_cto("A", "B", strong=True)]

        result = CTOEvaluator().evaluate(
            predicted, cto, slug="test", our_trial_count=10,
        )
        # A and B are in CTO, C and D are not
        assert result.cto_coverage == 2
        assert result.our_trial_count == 10

    def test_counts(self):
        cto = [
            _make_cto("A", "B", strong=True),
            _make_cto("C", "D", strong=False),
            _make_cto("E", "F", strong=False),
        ]
        result = CTOEvaluator().evaluate([], cto, slug="test")
        assert result.cto_strong_count == 1
        assert result.cto_weak_count == 2

"""Evaluate predicted lineage edges against CTO dataset linkage.

CTO edges have no type — only edge existence can be evaluated (P/R/F1).
We run 4 slices to compare from different angles:
  1. All predicted vs CTO strong links
  2. All predicted vs CTO strong + weak links
  3. Phase-progression predicted vs CTO strong links
  4. Phase-progression predicted vs CTO strong + weak links
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from trial_data.eval.cto_loader import CTOEdge, to_edge_set
from trial_data.models.extraction import TrialLineage, TrialLineageType


class ExistenceScore(BaseModel):
    """Edge existence P/R/F1 for a single evaluation slice."""

    model_config = ConfigDict(extra="forbid")

    slice_name: str
    predicted_count: int
    ground_truth_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    matched_pairs: list[list[str]] = Field(default_factory=list)
    missing_pairs: list[list[str]] = Field(default_factory=list)
    extra_pairs: list[list[str]] = Field(default_factory=list)


class CTOEvalResult(BaseModel):
    """Complete CTO evaluation across all slices."""

    model_config = ConfigDict(extra="forbid")

    slug: str
    our_trial_count: int
    cto_coverage: int  # How many of our trials appear in CTO edges
    cto_strong_count: int
    cto_weak_count: int
    slices: list[ExistenceScore]


def _compute_existence(
    slice_name: str,
    pred_set: set[tuple[str, str]],
    gt_set: set[tuple[str, str]],
) -> ExistenceScore:
    """Compute P/R/F1 for edge existence between two sets of (source, target) pairs."""
    tp_keys = pred_set & gt_set
    fp_keys = pred_set - gt_set
    fn_keys = gt_set - pred_set

    tp = len(tp_keys)
    fp = len(fp_keys)
    fn = len(fn_keys)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return ExistenceScore(
        slice_name=slice_name,
        predicted_count=len(pred_set),
        ground_truth_count=len(gt_set),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        matched_pairs=sorted([list(k) for k in tp_keys]),
        missing_pairs=sorted([list(k) for k in fn_keys]),
        extra_pairs=sorted([list(k) for k in fp_keys]),
    )


class CTOEvaluator:
    """Compare predicted lineage edges against CTO linkage data."""

    def evaluate(
        self,
        predicted: list[TrialLineage],
        cto_edges: list[CTOEdge],
        slug: str = "",
        our_trial_count: int = 0,
    ) -> CTOEvalResult:
        """Run multi-slice evaluation.

        Parameters
        ----------
        predicted:
            Our heuristic lineage edges.
        cto_edges:
            CTO edges filtered to our drug's trials.
        slug:
            Asset slug for reporting.
        our_trial_count:
            Total number of trials in our dataset.
        """
        # Build edge sets
        all_pred: set[tuple[str, str]] = {
            (e.source_nct_id, e.target_nct_id) for e in predicted
        }
        phase_prog_pred: set[tuple[str, str]] = {
            (e.source_nct_id, e.target_nct_id)
            for e in predicted
            if e.lineage_type == TrialLineageType.PHASE_PROGRESSION
        }

        strong_edges = [e for e in cto_edges if e.is_strong]
        weak_edges = [e for e in cto_edges if not e.is_strong]
        strong_set = to_edge_set(strong_edges)
        all_cto_set = to_edge_set(cto_edges)

        # Coverage: how many of our trial NCT IDs appear in CTO edges
        cto_nct_ids: set[str] = set()
        for e in cto_edges:
            cto_nct_ids.add(e.source_nct_id)
            cto_nct_ids.add(e.target_nct_id)

        # Collect all our trial NCT IDs from predicted edges
        our_nct_ids: set[str] = set()
        for e in predicted:
            our_nct_ids.add(e.source_nct_id)
            our_nct_ids.add(e.target_nct_id)

        cto_coverage = len(our_nct_ids & cto_nct_ids)

        # Run 4 slices
        slices = [
            _compute_existence("all_vs_strong", all_pred, strong_set),
            _compute_existence("all_vs_all", all_pred, all_cto_set),
            _compute_existence("phase_prog_vs_strong", phase_prog_pred, strong_set),
            _compute_existence("phase_prog_vs_all", phase_prog_pred, all_cto_set),
        ]

        return CTOEvalResult(
            slug=slug,
            our_trial_count=our_trial_count,
            cto_coverage=cto_coverage,
            cto_strong_count=len(strong_edges),
            cto_weak_count=len(weak_edges),
            slices=slices,
        )

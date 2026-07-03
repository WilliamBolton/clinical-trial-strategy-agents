"""Evaluation framework for lineage inference quality and decision prediction."""

from trial_data.eval.cto_evaluator import CTOEvalResult, CTOEvaluator, ExistenceScore
from trial_data.eval.cto_loader import CTOEdge, CTOLinkageCache, load_cto_edges
from trial_data.eval.decision_evaluator import (
    DecisionEpisode,
    EpisodeScore,
    EvaluationReport,
    ProgramData,
    TemporalAction,
    build_temporal_episodes,
    run_evaluation,
)

__all__ = [
    "CTOEdge",
    "CTOEvalResult",
    "CTOEvaluator",
    "CTOLinkageCache",
    "DecisionEpisode",
    "EpisodeScore",
    "EvaluationReport",
    "ExistenceScore",
    "ProgramData",
    "TemporalAction",
    "build_temporal_episodes",
    "load_cto_edges",
    "run_evaluation",
]

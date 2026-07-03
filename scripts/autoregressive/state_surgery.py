"""Surgically modify a ProgramState so the model sees:
  - real history at the FIRST test window (frozen)
  - + its own past predictions, treated as "ongoing trials"
  - + competitors at the current window (kept exogenous, time-varying)
  - NO prior_approvals, revenue_at_date, beneficiaries (causally downstream of trials)

This is the core of the autoregressive eval: replace own-trial history with
self-generated history while keeping the rest of the world exogenous.
"""

from __future__ import annotations

from datetime import date, timedelta
from copy import deepcopy
from typing import Any


def _enrollment_from_bucket(bucket: str | None) -> int | None:
    return {"small": 50, "mid": 250, "large": 1200}.get(bucket or "")


def predicted_trial_to_state_entry(
    pred_trial: dict,
    drug_slug: str,
    window_idx: int,
    trial_idx: int,
    decision_date: date,
) -> dict:
    """Convert a predicted-trial dict (the 14-field LLM output) into the
    state-trial dict format used by build_prediction_prompt's renderer.

    All predicted trials are marked status="ongoing" — we don't fabricate
    outcomes since the simulator has no outcome model.
    """
    indication = pred_trial.get("indication") or "predicted"
    return {
        "nct_id": f"PRED-{drug_slug}-w{window_idx}-{trial_idx}",
        "acronym": None,
        "phases": [pred_trial.get("phase", "Phase 2")],
        "status": "ongoing",
        "start_date": str(decision_date),
        "completion_date": None,
        "enrollment": _enrollment_from_bucket(pred_trial.get("enrollment_bucket")),
        "conditions": [indication],
        "drugs": [drug_slug] + list(pred_trial.get("combo_partners") or []),
        "primary_purpose": "TREATMENT",
        "study_type": pred_trial.get("study_type", "interventional"),
        "allocation": pred_trial.get("allocation", "randomized"),
        "masking": pred_trial.get("masking", "open_label"),
        "n_arms_bucket": pred_trial.get("n_arms_bucket", "2"),
        "region": pred_trial.get("region", "single_country"),
        "primary_endpoint_type": pred_trial.get("primary_endpoint_type", "other"),
    }


def make_autoregressive_state(
    base_episode: Any,
    real_history_state: Any,
    predicted_history: list[tuple[int, list[dict]]],
    drug_slug: str,
) -> Any:
    """Build a new state for the current window in autoregressive mode.

    Parameters
    ----------
    base_episode : DecisionEpisode
        The original episode for THIS window (provides decision_date, drug
        metadata, competitors, indication_alternatives, cross_indication_trials,
        epidemiology — all kept).
    real_history_state : ProgramState
        State at the FIRST test window. Its completed_trials + ongoing_trials
        are taken as the frozen pre-rollout real history.
    predicted_history : list of (window_idx, list[predicted_trial_dict])
        Model's predictions in earlier test windows. These become "ongoing
        trials" in the new state.
    drug_slug : str
        For synthesizing NCT IDs on predicted trials.

    Returns
    -------
    A copy of base_episode with a mutated .state.
    """
    new_episode = deepcopy(base_episode)
    s = new_episode.state

    # Frozen real history (own-drug trials) from the first test window.
    real_completed = list(real_history_state.completed_trials or [])
    real_ongoing = list(real_history_state.ongoing_trials or [])

    # Convert predicted past trials to ongoing-trial entries.
    pred_ongoing: list[dict] = []
    for w_idx, pred_trials in predicted_history:
        for t_idx, pt in enumerate(pred_trials):
            entry = predicted_trial_to_state_entry(
                pt, drug_slug, w_idx, t_idx, s.decision_date
            )
            pred_ongoing.append(entry)

    # Replace own-trial history.
    s.completed_trials = real_completed
    s.ongoing_trials = real_ongoing + pred_ongoing

    # Drop downstream observations.
    s.prior_approvals = []
    s.revenue_at_date = []

    # KEEP: competitors, indication_alternatives, cross_indication_trials,
    # epidemiology, market_position, drug metadata, decision_date.

    # triggering_trials reference real GT trials we're being asked to predict —
    # remove in autoregressive mode (would leak the answer).
    s.triggering_trials = []

    return new_episode


def chronologically_sort_episodes(episodes: list[Any]) -> list[Any]:
    """Order test episodes by their decision_date."""
    return sorted(episodes, key=lambda ep: ep.state.decision_date)


def _trial_type_label(action: Any) -> str:
    """Human-readable strategy label for a TemporalAction in the revealed block."""
    if getattr(action, "is_novel_indication", False):
        return "indication_expansion"
    if getattr(action, "is_novel_combination", False):
        return "combination"
    return "confirmatory"


def build_revealed_history_block(
    past_episodes: list[Any],
    outcomes: dict[str, dict],
) -> str:
    """Render the GROUND-TRUTH (state, action, outcome) of earlier windows.

    This is the core of the ONLINE-ADAPTATION probe and the key distinction
    from the autoregressive rollout: instead of feeding the model's OWN past
    predictions forward (compounding error), we reveal what the sponsor ACTUALLY
    did in each past window and how those trials actually resolved. Appending
    this to the prompt lets the model adapt IN CONTEXT (no weight updates); the
    baseline arm omits this block.

    `outcomes` maps nct_id -> {overall_outcome, ...} (data.outcomes). Returns ""
    when there is no revealed history yet (t=0 == the baseline / static eval).
    """
    if not past_episodes:
        return ""

    lines = [
        "",
        "## Revealed Outcomes From Earlier Windows",
        "Ground-truth results of the sponsor's earlier decisions — use them to "
        "adapt your next move:",
    ]
    for ep in past_episodes:
        decision_date = ep.state.decision_date
        items: list[str] = []
        for a in getattr(ep, "window_actions", []) or []:
            outcome = (outcomes.get(a.nct_id) or {}).get("overall_outcome") or "ongoing/unknown"
            phase = a.phase or "Phase ?"
            items.append(
                f"{a.indication} [{phase}, {_trial_type_label(a)}] → {outcome}"
            )
        if items:
            lines.append(f"- {decision_date}: " + "; ".join(items))
    return "\n".join(lines)


def append_revealed_history(messages: list[dict], revealed_block: str) -> list[dict]:
    """Append the revealed-history block to the user turn of a prompt.

    Returns a NEW message list (does not mutate the input). A no-op when the
    block is empty, so the t=0 adaptation prompt equals the baseline prompt.
    """
    if not revealed_block:
        return list(messages)
    out = [dict(m) for m in messages]
    for m in out:
        if m.get("role") == "user":
            m["content"] = m["content"] + "\n" + revealed_block
            break
    return out

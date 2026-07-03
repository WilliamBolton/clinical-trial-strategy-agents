"""Reward computation for offline RL training.

Computes per-window rewards from real-world outcomes:
1. Approval reward — trials from this window cited in FDA approvals
2. Revenue reward — revenue growth after trials reach completion
3. Patient reach — CMS prescribing data for approved indications
4. Failure penalty — trials that failed/terminated

Used to weight the SFT training loss (advantage-weighted behavioral cloning).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import date

from trial_data.eval.approval_linker import ApprovalRecord

logger = logging.getLogger(__name__)


@dataclass
class WindowReward:
    """Computed reward for a single temporal window."""

    window_id: str
    window_start: date
    window_end: date

    # Components
    approval_reward: float = 0.0
    revenue_reward: float = 0.0
    patient_reach_reward: float = 0.0
    failure_penalty: float = 0.0

    # Detail
    n_approvals_linked: int = 0
    n_failed_trials: int = 0
    n_successful_trials: int = 0
    linked_approval_dates: list[str] = field(default_factory=list)

    @property
    def total_reward(self) -> float:
        return (
            self.approval_reward
            + self.revenue_reward
            + self.patient_reach_reward
            - self.failure_penalty
        )

    @property
    def normalized_weight(self) -> float:
        """Reward weight for training, clamped to [0.1, 3.0]."""
        return max(0.1, min(3.0, 0.5 + self.total_reward))

    def configured_total(self, config: RewardConfig) -> float:
        """Total reward under an ablation/sensitivity config.

        Each component can be toggled off (leave-one-out ablation) or scaled
        (sensitivity analysis). Default config reproduces ``total_reward``.
        """
        return (
            config.approval_scale * self.approval_reward * config.use_approval
            + config.revenue_scale * self.revenue_reward * config.use_revenue
            + config.patient_scale
            * self.patient_reach_reward
            * config.use_patient_reach
            - config.failure_scale * self.failure_penalty * config.use_failure_penalty
        )


@dataclass
class RewardConfig:
    """Configuration for reward shaping ablations.

    Defaults reproduce the as-built reward exactly, so existing behaviour is
    unchanged unless a knob is set. Used for:
    - leave-one-out ablations: set a ``use_*`` flag to False
    - coefficient sensitivity: set a ``*_scale`` (e.g. 0.5 / 1.5)
    - causal-confound mitigation: ``normalize_per_drug`` z-scores the configured
      total across one drug's own windows, isolating within-program decision
      quality from drug-level (molecule/market) quality.
    """

    use_approval: bool = True
    use_revenue: bool = True
    use_patient_reach: bool = True
    use_failure_penalty: bool = True

    approval_scale: float = 1.0
    revenue_scale: float = 1.0
    patient_scale: float = 1.0
    failure_scale: float = 1.0

    normalize_per_drug: bool = False

    # Censoring-aware weighting (off by default). A window is RIGHT-CENSORED when
    # its decision date is too recent for outcomes to have resolved by the data
    # cutoff: the reward looks ~censor_years forward (revenue horizon, future
    # approvals), so a window whose window_end falls within censor_years of
    # censor_cutoff has had no time to earn reward — its low value is MISSING
    # DATA, not a bad decision. When censor_cutoff is set, such windows are
    # multiplied by censor_weight (< 1) so they contribute less to training.
    censor_cutoff: date | None = None
    censor_years: float = 3.0
    censor_weight: float = 0.3

    def is_right_censored(self, window_end: date) -> bool:
        """True if window_end is within censor_years of the data cutoff."""
        if self.censor_cutoff is None:
            return False
        horizon = date(
            self.censor_cutoff.year - int(self.censor_years),
            self.censor_cutoff.month,
            min(self.censor_cutoff.day, 28),
        )
        return window_end > horizon

    @property
    def label(self) -> str:
        """Short slug describing this config, for run/output naming."""
        if self.censor_cutoff is not None:
            base = f"censor{self.censor_years:g}y"
        elif self.normalize_per_drug:
            base = "perdrug_norm"
        else:
            off = [
                name
                for name, on in [
                    ("approval", self.use_approval),
                    ("revenue", self.use_revenue),
                    ("patient", self.use_patient_reach),
                    ("failure", self.use_failure_penalty),
                ]
                if not on
            ]
            scaled = [
                f"{name}x{scale:g}"
                for name, scale in [
                    ("approval", self.approval_scale),
                    ("revenue", self.revenue_scale),
                    ("patient", self.patient_scale),
                    ("failure", self.failure_scale),
                ]
                if scale != 1.0
            ]
            parts = [f"no_{n}" for n in off] + scaled
            base = "_".join(parts) if parts else "baseline"
        return base


def compute_weights(
    rewards: list[WindowReward], config: RewardConfig | None = None
) -> list[float]:
    """Map a drug's window rewards to RW-BC training weights under ``config``.

    Pass ``rewards`` for a SINGLE drug program (the granularity at which
    ``normalize_per_drug`` is meaningful). Returns one weight per window,
    clipped to [0.1, 3.0] like ``normalized_weight``.
    """
    config = config or RewardConfig()
    totals = [wr.configured_total(config) for wr in rewards]

    if config.normalize_per_drug and len(totals) > 1:
        mean = sum(totals) / len(totals)
        var = sum((t - mean) ** 2 for t in totals) / len(totals)
        std = math.sqrt(var)
        if std > 0:
            totals = [(t - mean) / std for t in totals]

    weights = [max(0.1, min(3.0, 0.5 + t)) for t in totals]

    # Down-weight right-censored windows (low reward == missing data, not a bad
    # decision). Applied after clipping; the result is re-floored at 0.1.
    if config.censor_cutoff is not None:
        weights = [
            max(0.1, w * config.censor_weight) if config.is_right_censored(wr.window_end) else w
            for w, wr in zip(weights, rewards)
        ]

    return weights


def leave_one_out_configs() -> list[RewardConfig]:
    """The four leave-one-out ablation configs (one component dropped each)."""
    return [
        RewardConfig(use_approval=False),
        RewardConfig(use_revenue=False),
        RewardConfig(use_patient_reach=False),
        RewardConfig(use_failure_penalty=False),
    ]


def sensitivity_configs(delta: float = 0.5) -> list[RewardConfig]:
    """±delta coefficient-sensitivity configs, one per component scaled up/down.

    With ``delta=0.5`` this yields each component at 0.5x and 1.5x while the
    others stay at 1.0 — eight configs total. Used to report how stable the
    hand reward is to its hand-set coefficients.
    """
    lo, hi = 1.0 - delta, 1.0 + delta
    out: list[RewardConfig] = []
    for scale in (lo, hi):
        out.append(RewardConfig(approval_scale=scale))
        out.append(RewardConfig(revenue_scale=scale))
        out.append(RewardConfig(patient_scale=scale))
        out.append(RewardConfig(failure_scale=scale))
    return out


def _window_reward_from_dict(d: dict) -> WindowReward:
    """Reconstruct a ``WindowReward`` from a ``temporal_rewards.json`` entry.

    Only the four component fields (plus window id/dates) are needed to
    recompute weights under any :class:`RewardConfig`; outcome counts are
    informational and restored when present.
    """
    return WindowReward(
        window_id=d["window_id"],
        window_start=date.fromisoformat(d["window_start"]),
        window_end=date.fromisoformat(d["window_end"]),
        approval_reward=d.get("approval_reward", 0.0),
        revenue_reward=d.get("revenue_reward", 0.0),
        patient_reach_reward=d.get("patient_reach_reward", 0.0),
        failure_penalty=d.get("failure_penalty", 0.0),
        n_failed_trials=d.get("n_failed_trials", 0),
        n_successful_trials=d.get("n_successful_trials", 0),
        n_approvals_linked=d.get("n_approvals_linked", 0),
    )


def load_window_rewards(slug: str, layout) -> list[WindowReward]:
    """Load a drug's saved per-window rewards (``temporal_rewards.json``).

    Returns an empty list if the file is missing (the drug has no computed
    rewards yet). Windows are returned in file order, which is the
    chronological order :func:`compute_window_rewards` wrote them in.
    """
    path = layout.derived_slug_dir(slug) / "temporal_rewards.json"
    if not path.exists():
        return []
    return [_window_reward_from_dict(d) for d in json.loads(path.read_text())]


def build_reward_weights(
    layout,
    slugs: list[str],
    config: RewardConfig | None = None,
) -> dict[str, float]:
    """Build the ``{window_id: weight}`` dict export_jsonl consumes, under ``config``.

    This is THE integration seam: every hand-reward variant produces a dict of
    this shape so it is swappable in the same training pipeline. ``compute_weights``
    is applied PER DRUG (one drug's windows at a time), which is the only
    granularity at which ``config.normalize_per_drug`` is meaningful — a drug's
    windows are z-scored against each other, never pooled across drugs.

    Drugs without a ``temporal_rewards.json`` are skipped (no windows contributed).
    """
    config = config or RewardConfig()
    weights: dict[str, float] = {}
    for slug in slugs:
        windows = load_window_rewards(slug, layout)
        if not windows:
            continue
        for wr, w in zip(windows, compute_weights(windows, config)):
            weights[wr.window_id] = w
    return weights


def compute_window_rewards(
    episodes: list,
    approvals: list[ApprovalRecord],
    outcomes: dict[str, dict],
    revenue: list[dict],
    cms_data: dict[str, dict] | None = None,
) -> list[WindowReward]:
    """Compute rewards for all temporal windows in a drug program.

    Args:
        episodes: List of DecisionEpisode (temporal mode).
        approvals: FDA approval records with pivotal_nct_ids.
        outcomes: Trial outcomes {nct_id: {overall_outcome, ...}}.
        revenue: Quarterly revenue entries [{period, revenue_usd, ...}].
        cms_data: CMS prescribing data {year: {beneficiaries, claims, ...}}.

    Returns:
        List of WindowReward, one per episode.
    """
    rewards = []

    for ep in episodes:
        if not ep.window_actions:
            continue

        wr = WindowReward(
            window_id=ep.episode_id,
            window_start=ep.window_start,
            window_end=ep.window_end,
        )

        # NCT IDs in this window
        window_ncts = {a.nct_id for a in ep.window_actions}

        # 1. Approval reward: two components
        #    a) Direct: trials from this window cited in FDA approval (strong signal)
        #    b) Indirect: any future approval for this drug after this window (weaker signal)
        for approval in approvals:
            if window_ncts & set(approval.pivotal_nct_ids):
                wr.n_approvals_linked += 1
                wr.linked_approval_dates.append(approval.approval_date.isoformat())

        # Direct reward (pivotal trial cited in approval)
        direct_reward = wr.n_approvals_linked * 2.0

        # Indirect reward: future approval in a RELATED indication
        # Uses approved_indication extracted from FDA review text
        indirect_reward = 0.0
        if ep.window_end and not wr.n_approvals_linked:
            from trial_data.eval.decision_evaluator import (
                normalize_indication,
                score_indication_match,
            )

            window_indications = {
                normalize_indication(a.indication) for a in ep.window_actions
            }
            for approval in approvals:
                if approval.approval_date <= ep.window_end:
                    continue
                if not approval.approved_indication:
                    if wr.n_failed_trials == 0:
                        indirect_reward = max(indirect_reward, 0.2)
                    continue
                approved_norm = normalize_indication(approval.approved_indication)
                for wind in window_indications:
                    match, sim = score_indication_match(wind, approved_norm)
                    if match:
                        indirect_reward = max(indirect_reward, 0.5)
                        break
                    elif sim >= 0.3:
                        indirect_reward = max(indirect_reward, 0.3)
                if indirect_reward >= 0.5:
                    break

        wr.approval_reward = direct_reward + indirect_reward

        # 2. Revenue reward: log growth in revenue after this window's trials complete
        #    Uses SEC revenue if available, falls back to CMS spending as proxy
        if revenue and ep.window_end:
            rev_before = _mean_revenue_around(revenue, ep.window_start, before=True)
            future_date = date(
                ep.window_end.year + 3,
                min(ep.window_end.month, 12),
                min(ep.window_end.day, 28),
            )
            rev_after = _mean_revenue_around(revenue, future_date, before=True)
            if rev_after > rev_before and rev_before > 0:
                wr.revenue_reward = math.log(1 + (rev_after - rev_before) / rev_before)
            elif rev_after > 0 and rev_before == 0:
                wr.revenue_reward = math.log(1 + rev_after / 1e6)

        # Fall back to CMS spending as revenue proxy if no SEC revenue
        if wr.revenue_reward == 0.0 and cms_data and ep.window_end:
            # Compare CMS spending before vs after window
            yr_before = str(ep.window_start.year)
            yr_after = str(min(ep.window_end.year + 2, 2023))  # CMS data goes to 2023
            spend_before = cms_data.get(yr_before, {}).get("total_spending", 0)
            spend_after = cms_data.get(yr_after, {}).get("total_spending", 0)
            if spend_after > spend_before and spend_before > 0:
                wr.revenue_reward = math.log(1 + (spend_after - spend_before) / spend_before) * 0.5
            elif spend_after > 0 and spend_before == 0:
                wr.revenue_reward = math.log(1 + spend_after / 1e6) * 0.5

        # 3. Patient reach (CMS): beneficiaries for approved indications after this window
        if cms_data and ep.window_end:
            for year_offset in range(1, 4):
                year = str(ep.window_end.year + year_offset)
                if year in cms_data:
                    beneficiaries = cms_data[year].get("total_beneficiaries", 0)
                    if beneficiaries > 0:
                        wr.patient_reach_reward += (
                            math.log(1 + beneficiaries) * 0.5 / 3
                        )

        # 4. Trial outcome reward/penalty
        for action in ep.window_actions:
            outcome = outcomes.get(action.nct_id, {})
            overall = (outcome.get("overall_outcome") or "").lower()
            if overall in ("success", "completed"):
                wr.n_successful_trials += 1
            elif overall in ("failure", "terminated"):
                wr.n_failed_trials += 1
                wr.failure_penalty += 0.3

        rewards.append(wr)

    return rewards


def _mean_revenue_around(
    revenue: list[dict],
    target_date: date,
    before: bool = True,
    window_quarters: int = 4,
) -> float:
    """Get mean quarterly revenue around a target date."""
    from trial_data.eval.decision_evaluator import _parse_revenue_period

    relevant = []
    for entry in revenue:
        rev_date = _parse_revenue_period(entry.get("period", ""))
        if rev_date is None:
            continue
        if before and rev_date > target_date:
            continue
        if not before and rev_date < target_date:
            continue
        relevant.append((rev_date, entry.get("revenue_usd") or 0))

    if not relevant:
        return 0.0

    # Sort and take the closest N quarters
    relevant.sort(key=lambda x: abs((x[0] - target_date).days))
    values = [v for _, v in relevant[:window_quarters]]
    return sum(values) / len(values) if values else 0.0


def compute_and_save_rewards(
    slug: str,
    layout,
    approvals: list[ApprovalRecord],
    cms_data: dict[str, dict] | None = None,
) -> list[WindowReward]:
    """Compute rewards for a drug and save to disk.

    Convenience function that loads program data, builds temporal episodes,
    computes rewards, and saves the result.
    """
    from trial_data.eval.decision_evaluator import (
        build_temporal_episodes,
        load_program_data,
    )

    data = load_program_data(slug, layout)
    episodes = build_temporal_episodes(data, window_months=6)

    rewards = compute_window_rewards(
        episodes=episodes,
        approvals=approvals,
        outcomes=data.outcomes,
        revenue=data.revenue,
        cms_data=cms_data,
    )

    # Save
    derived_dir = layout.derived_slug_dir(slug)
    derived_dir.mkdir(parents=True, exist_ok=True)
    out_path = derived_dir / "temporal_rewards.json"

    reward_data = []
    for wr in rewards:
        reward_data.append({
            "window_id": wr.window_id,
            "window_start": wr.window_start.isoformat(),
            "window_end": wr.window_end.isoformat(),
            "total_reward": wr.total_reward,
            "normalized_weight": wr.normalized_weight,
            "approval_reward": wr.approval_reward,
            "revenue_reward": wr.revenue_reward,
            "patient_reach_reward": wr.patient_reach_reward,
            "failure_penalty": wr.failure_penalty,
            "n_approvals_linked": wr.n_approvals_linked,
            "n_failed_trials": wr.n_failed_trials,
            "n_successful_trials": wr.n_successful_trials,
            "linked_approval_dates": wr.linked_approval_dates,
        })

    out_path.write_text(json.dumps(reward_data, indent=2))
    logger.info("Saved rewards for %s: %d windows, %s", slug, len(rewards), out_path)

    return rewards

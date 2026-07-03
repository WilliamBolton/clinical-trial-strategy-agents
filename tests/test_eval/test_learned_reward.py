"""Tests for the learned-reward expansion (Tasks 1-5).

Covers:
- per-drug normalization matches a hand calculation (reward.compute_weights)
- leave-one-out / censoring config behaviour
- regression-reward loss decreases on toy data (irl_reward, numpy path)
- IQL advantage shape + sign sanity and bandit recoverability (offline_rl)

All deterministic and CPU-only (numpy fallback paths where training is asserted).
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np

from trial_data.eval.irl_reward import SA_DIM, STATE_DIM, IRLConfig, IRLRewardModel
from trial_data.eval.offline_rl import (
    ACTION_DIM,
    IQLConfig,
    IQLModel,
    Transition,
    build_drug_transitions,
)
from trial_data.eval.reward import (
    RewardConfig,
    WindowReward,
    compute_weights,
    leave_one_out_configs,
    sensitivity_configs,
)


def _wr(window_id: str, approval=0.0, revenue=0.0, patient=0.0, failure=0.0,
        end=date(2018, 1, 1)) -> WindowReward:
    return WindowReward(
        window_id=window_id,
        window_start=date(end.year - 1, end.month, 1),
        window_end=end,
        approval_reward=approval,
        revenue_reward=revenue,
        patient_reach_reward=patient,
        failure_penalty=failure,
    )


# ---------------------------------------------------------------------------
# Task 1 — RewardConfig / compute_weights
# ---------------------------------------------------------------------------
def test_default_config_reproduces_normalized_weight():
    wr = _wr("w", approval=4.0, failure=1.0)  # total = 3.0
    assert compute_weights([wr], RewardConfig())[0] == wr.normalized_weight
    # clipped at 3.0
    assert compute_weights([wr], RewardConfig())[0] == 3.0


def test_leave_one_out_drops_component():
    wr = _wr("w", revenue=2.0)  # baseline total 2.0 -> weight 2.5
    assert compute_weights([wr], RewardConfig())[0] == 2.5
    no_rev = next(c for c in leave_one_out_configs() if not c.use_revenue)
    assert compute_weights([wr], no_rev)[0] == 0.5  # revenue removed -> total 0


def test_sensitivity_scales_component():
    wr = _wr("w", approval=2.0)  # baseline total 2.0
    cfgs = {c.label: c for c in sensitivity_configs(0.5)}
    # approval x1.5 -> total 3.0 -> weight clip(0.5+3)=3.0; x0.5 -> total 1.0 -> 1.5
    assert compute_weights([wr], cfgs["approvalx1.5"])[0] == 3.0
    assert compute_weights([wr], cfgs["approvalx0.5"])[0] == 1.5


def test_per_drug_normalization_matches_hand_calc():
    # totals 0, 1, 2 (one drug's windows); z-score then 0.5 + z, clipped.
    ws = [_wr("a", approval=0.0), _wr("b", approval=1.0), _wr("c", approval=2.0)]
    got = compute_weights(ws, RewardConfig(normalize_per_drug=True))

    totals = [0.0, 1.0, 2.0]
    mean = sum(totals) / 3
    std = math.sqrt(sum((t - mean) ** 2 for t in totals) / 3)
    want = [max(0.1, min(3.0, 0.5 + (t - mean) / std)) for t in totals]
    assert got == want


def test_per_drug_normalization_is_per_drug_not_pooled():
    # A single-window "drug" can't be normalized (std=0); weight stays baseline.
    one = compute_weights([_wr("solo", approval=5.0)], RewardConfig(normalize_per_drug=True))
    assert one == [3.0]  # unchanged (clipped baseline), not z-scored to 0


# ---------------------------------------------------------------------------
# Task 5 — censoring-aware weighting
# ---------------------------------------------------------------------------
def test_censoring_downweights_recent_windows_only():
    cutoff = date(2024, 9, 1)
    old = _wr("old", revenue=2.0, end=date(2015, 7, 1))      # total 2 -> 2.5
    recent = _wr("recent", revenue=2.0, end=date(2023, 7, 1))  # within 3y of cutoff
    cfg = RewardConfig(censor_cutoff=cutoff)
    assert not cfg.is_right_censored(old.window_end)
    assert cfg.is_right_censored(recent.window_end)
    w_old, w_recent = compute_weights([old, recent], cfg)
    assert w_old == 2.5  # untouched
    assert w_recent == max(0.1, 2.5 * cfg.censor_weight)  # downweighted


def test_censoring_disabled_by_default():
    recent = _wr("recent", revenue=2.0, end=date(2023, 7, 1))
    assert compute_weights([recent], RewardConfig()) == [2.5]


# ---------------------------------------------------------------------------
# Task 2 — regression-reward loss decreases on toy data (numpy path)
# ---------------------------------------------------------------------------
def test_regression_loss_decreases_on_toy_data():
    rng = np.random.default_rng(0)
    n = 200
    feats = rng.standard_normal((n, SA_DIM)).astype(np.float32)
    true_w = rng.standard_normal(SA_DIM).astype(np.float32)
    # Learnable linear target in a reward-like range.
    y = np.clip(0.5 + feats @ true_w * 0.1, 0.1, 3.0).astype(np.float32)

    model = IRLRewardModel(IRLConfig(loss="regression", epochs=300, lr=1e-2))
    losses = model._train_regression_numpy(feats, y)
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.5 * losses[0]  # clear, not marginal, decrease


# ---------------------------------------------------------------------------
# Task 3/4 — IQL advantage shape/sign + bandit recoverability
# ---------------------------------------------------------------------------
def _toy_transitions(n=120, seed=0) -> list[Transition]:
    """Transitions where reward is driven by one state feature, so a fitted
    value model should give higher advantage to higher-reward (s,a)."""
    rng = np.random.default_rng(seed)
    trs = []
    for i in range(n):
        s = rng.standard_normal(STATE_DIM).astype(np.float32)
        a = rng.standard_normal(ACTION_DIM).astype(np.float32)
        r = float(s[0] * 2.0 + rng.standard_normal() * 0.1)  # reward ~ s[0]
        nxt = rng.standard_normal(STATE_DIM).astype(np.float32) if i % 10 else None
        trs.append(Transition(f"ep{i}", "toy", s, a, r, nxt))
    return trs


def test_iql_advantage_shape_and_weight_keys():
    trs = _toy_transitions()
    model = IQLModel(IQLConfig(epochs=200))
    model._fit_numpy(trs)
    adv = model.advantages(trs)
    assert adv.shape == (len(trs),)
    weights = model.compute_reward_weights(trs)
    assert set(weights) == {t.episode_id for t in trs}
    lo, hi = model.config.weight_clip
    assert all(lo <= w <= hi for w in weights.values())


def test_iql_advantage_sign_tracks_reward_bandit():
    # Bandit (gamma=0): Q regresses onto r, V is a state baseline -> advantage
    # should correlate positively with reward.
    trs = _toy_transitions(n=200)
    model = IQLModel(IQLConfig.bandit(epochs=400, lr=3e-3))
    model._fit_numpy(trs)
    adv = model.advantages(trs)
    rewards = np.array([t.reward for t in trs])
    corr = float(np.corrcoef(adv, rewards)[0, 1])
    assert corr > 0.3  # advantage meaningfully tracks reward


def test_bandit_config_sets_gamma_zero():
    assert IQLConfig.bandit().gamma == 0.0
    assert IQLConfig().gamma > 0.0  # sequential default differs


def test_build_drug_transitions_terminal_and_linkage():
    class _State:
        def __init__(self, seed):
            self._d = {"completed_trials": [{"phases": ["Phase 2"]}] * seed}

        def model_dump(self):
            return self._d

    class _Action:
        def __init__(self):
            self.phase = "Phase 2"
            self.indication = "NSCLC"
            self.is_novel_indication = False
            self.is_novel_combination = False

    class _Ep:
        def __init__(self, i):
            self.episode_id = f"temporal_201{i}-01-01_6m"
            self.slug = "toy"
            self.state = _State(i + 1)
            self.window_actions = [_Action()]

    eps = [_Ep(i) for i in range(3)]
    reward_by_id = {eps[1].episode_id: 1.5}
    trs = build_drug_transitions(eps, reward_by_id)
    assert len(trs) == 3
    assert trs[-1].next_state is None  # last window terminal
    assert all(t.next_state is not None for t in trs[:-1])  # earlier linked
    assert trs[1].reward == 1.5  # reward looked up by episode_id
    assert trs[0].reward == 0.0  # missing -> 0
    assert trs[0].state.shape == (STATE_DIM,)
    assert trs[0].action.shape == (ACTION_DIM,)

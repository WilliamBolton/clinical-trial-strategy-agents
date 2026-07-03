"""Feature-based offline RL (IQL / AWR) for clinical-trial portfolio strategy.

KEY FRAMING
-----------
RW-BC (the hand-reward baseline) already IS advantage-weighted regression: it
oversamples high-reward windows when cloning the sponsor's behaviour. The only
thing hand-specified is the *advantage* — a per-window scalar built from a fixed
3-year revenue horizon and 0.5/0.3/0.2 indirect-credit constants. This module
swaps that hand advantage for a LEARNED one.

We fit a value function V(s) and an action-value Q(s,a) on the existing 31-dim
state-action features (reused from irl_reward.py) via offline temporal-difference
learning, IQL-style (Kostrikov et al. 2021):

  - Q regresses toward the TD target   r + gamma * V(s')   (Bellman backup).
  - V regresses toward Q(s,a) with an EXPECTILE loss (tau > 0.5). The expectile
    objective lets V approximate a soft max over in-dataset actions WITHOUT ever
    querying Q at out-of-distribution actions a' — the failure mode that breaks
    naive offline Q-learning.

The learned advantage  A(s,a) = Q(s,a) - V(s)  becomes the AWR weight on the LLM
policy:  w = clip(exp(A / beta), 0.1, 3.0)  — the same {episode_id: weight} dict
every reward variant emits, so it is swappable in the same training pipeline.

WHY THIS, NOT RUDDER/TVT: a single swept discount gamma replaces the fixed
horizon and lets the value function learn phase/time discounting automatically.
That is far more data-efficient than learned/attention credit transport at our
scale (~880 windows). See docs/reward_mechanics_and_open_questions.md.

SEQUENTIAL vs BANDIT (Task 4): the TD backup r + gamma*V(s') IS the sequential
return. Setting gamma = 0 (IQLConfig.bandit() / gamma=0.0) recovers the
per-window bandit case — Q regresses onto r alone — for direct comparison
against the hand per-window reward.

Small, CPU-trainable, inspectable. Uses PyTorch when available, with a numpy
linear-model fallback like irl_reward.py.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trial_data.eval.irl_reward import (
    ACTION_DIM,
    SA_DIM,
    STATE_DIM,
    featurize_action,
    featurize_state,
)
from trial_data.eval.reward import load_window_rewards

logger = logging.getLogger(__name__)


@dataclass
class IQLConfig:
    """Configuration for the offline IQL/AWR learned-advantage model."""

    gamma: float = 0.95  # discount; 0.0 == bandit / per-window (Task 4)
    # IQL V expectile. tau=0.5 == behaviour-policy value (AWR/AWAC baseline) and
    # is the principled default HERE: each state is visited exactly once (one
    # window action per state), so IQL's tau>0.5 optimism has no alternative
    # actions to be optimistic over — it only destabilises the bootstrap
    # (empirically the TD loss grows monotonically for tau>=0.6). Raise tau for
    # IQL-style control only if action diversity is added.
    expectile: float = 0.5
    beta: float = 1.0  # AWR temperature on the advantage
    normalize_advantage: bool = True  # z-score advantages before exp (stability)
    weight_clip: tuple[float, float] = (0.1, 3.0)

    hidden_dim: int = 64
    n_layers: int = 2
    lr: float = 3e-4
    epochs: int = 300
    batch_size: int = 64
    dropout: float = 0.0
    polyak: float = 0.01  # target-Q soft-update rate (stabilises the TD bootstrap)
    grad_clip: float = 1.0
    seed: int = 42

    @classmethod
    def bandit(cls, **kwargs) -> IQLConfig:
        """Per-window bandit config (gamma=0): Q regresses onto r alone."""
        kwargs.setdefault("gamma", 0.0)
        return cls(**kwargs)


@dataclass
class Transition:
    """A single MDP transition (s_t, a_t, r_t, s_{t+1}) for one drug window."""

    episode_id: str
    slug: str
    state: np.ndarray  # [STATE_DIM]
    action: np.ndarray  # [ACTION_DIM]
    reward: float
    next_state: np.ndarray | None  # None at the last window of a drug (terminal)


def _action_to_dicts(window_actions: list) -> list[dict]:
    """Convert TemporalAction objects to the dicts featurize_action reads.

    Maps the novelty flags to the trial_type vocabulary featurize_action scores
    (indication_expansion > combination > confirmatory).
    """
    out: list[dict] = []
    for a in window_actions:
        if getattr(a, "is_novel_indication", False):
            trial_type = "indication_expansion"
        elif getattr(a, "is_novel_combination", False):
            trial_type = "combination"
        else:
            trial_type = "confirmatory"
        out.append(
            {
                "phase": a.phase or "",
                "trial_type": trial_type,
                "indication": a.indication or "",
            }
        )
    return out


def build_drug_transitions(
    episodes: list, reward_by_id: dict[str, float], pure_terminal: bool = False
) -> list[Transition]:
    """Build ordered transitions for ONE drug from its temporal episodes.

    Episodes must be in chronological order (build_temporal_episodes returns
    them that way). Only episodes with window_actions are kept. Reward is the
    window's total_reward (looked up by episode_id); missing -> 0.0. The last
    kept window of the drug is terminal (next_state=None).

    pure_terminal: if True, the per-step reward is ZERO for every window except
        the drug's final (terminal) window, which receives the SUM of the drug's
        per-window rewards (its realised cumulative outcome). The discount gamma
        alone then assigns credit to each earlier decision by its distance to the
        outcome — the cleanest "let gamma do ALL the horizon work" / "defensible
        floor = terminal facts only" formulation (no hand-set intermediate reward).
    """
    usable = [ep for ep in episodes if getattr(ep, "window_actions", None)]
    states = [featurize_state(ep.state.model_dump()) for ep in usable]
    rewards = [float(reward_by_id.get(ep.episode_id, 0.0)) for ep in usable]
    if pure_terminal and rewards:
        total = sum(rewards)
        rewards = [0.0] * len(rewards)
        rewards[-1] = total
    transitions: list[Transition] = []
    for i, ep in enumerate(usable):
        action = featurize_action(_action_to_dicts(ep.window_actions))
        next_state = states[i + 1] if i + 1 < len(usable) else None
        transitions.append(
            Transition(
                episode_id=ep.episode_id,
                slug=getattr(ep, "slug", "") or "",
                state=states[i],
                action=action,
                reward=rewards[i],
                next_state=next_state,
            )
        )
    return transitions


def load_transitions(
    layout, slugs: list[str], reward_config=None, pure_terminal: bool = False
) -> list[Transition]:
    """Load MDP transitions across drugs from ordered windows + saved rewards.

    Reuses compute_window_rewards' saved output (temporal_rewards.json) for r,
    and build_temporal_episodes for the ordered states/actions. Drugs without
    saved rewards still contribute transitions (reward defaults to 0.0); drugs
    that fail to load are skipped with a warning.

    reward_config: optional RewardConfig shaping the PER-STEP reward via
        WindowReward.configured_total. The intended use is "let gamma do the
        horizon work": pass RewardConfig(use_revenue=False, use_patient_reach=
        False) to strip the forward-looking 3-yr revenue/patient lookahead so the
        per-step reward is event-localized (approval/failure) and the discount —
        not a hand-set horizon — propagates value across windows. None -> the
        as-built total_reward (which bakes in the 3-yr horizon).
    """
    from trial_data.eval.decision_evaluator import (
        build_temporal_episodes,
        load_program_data,
    )

    def _r(wr):
        return wr.configured_total(reward_config) if reward_config is not None else wr.total_reward

    transitions: list[Transition] = []
    for slug in slugs:
        try:
            data = load_program_data(slug, layout)
            episodes = build_temporal_episodes(data, window_months=6, context_level=2)
        except Exception as e:  # noqa: BLE001 — best-effort per drug
            logger.warning("offline_rl: skipping %s (%s)", slug, e)
            continue
        reward_by_id = {wr.window_id: _r(wr) for wr in load_window_rewards(slug, layout)}
        transitions.extend(
            build_drug_transitions(episodes, reward_by_id, pure_terminal=pure_terminal)
        )
    logger.info("offline_rl: %d transitions across %d drugs", len(transitions), len(slugs))
    return transitions


def _expectile_loss_np(diff: np.ndarray, tau: float) -> np.ndarray:
    """Asymmetric L2 (expectile) loss weights: |tau - 1{diff<0}|."""
    return np.where(diff > 0, tau, 1.0 - tau)


class IQLModel:
    """Offline IQL value/advantage model with torch + numpy-linear fallback."""

    def __init__(self, config: IQLConfig | None = None):
        self.config = config or IQLConfig()
        self._use_torch = False
        self._v = None
        self._q = None
        # numpy linear fallback parameters
        rng = np.random.default_rng(self.config.seed)
        self.w_v = (rng.standard_normal(STATE_DIM) * 0.01).astype(np.float32)
        self.b_v = 0.0
        self.w_q = (rng.standard_normal(SA_DIM) * 0.01).astype(np.float32)
        self.b_q = 0.0

    # ---- torch setup -----------------------------------------------------
    def _init_torch(self) -> bool:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            logger.info("offline_rl falling back to numpy linear model (no torch)")
            return False

        def mlp(in_dim: int):
            dims = [in_dim] + [self.config.hidden_dim] * self.config.n_layers + [1]
            layers: list = []
            for i in range(len(dims) - 1):
                layers.append(nn.Linear(dims[i], dims[i + 1]))
                if i < len(dims) - 2:
                    layers.append(nn.ReLU())
                    if self.config.dropout > 0:
                        layers.append(nn.Dropout(self.config.dropout))
            return nn.Sequential(*layers)

        torch.manual_seed(self.config.seed)
        self._v = mlp(STATE_DIM)
        self._q = mlp(SA_DIM)
        self._use_torch = True
        return True

    # ---- prediction ------------------------------------------------------
    def _value(self, states: np.ndarray) -> np.ndarray:
        if self._use_torch and self._v is not None:
            import torch

            with torch.no_grad():
                return self._v(torch.tensor(states, dtype=torch.float32)).squeeze(-1).numpy()
        return states @ self.w_v + self.b_v

    def _qvalue(self, sa: np.ndarray) -> np.ndarray:
        if self._use_torch and self._q is not None:
            import torch

            with torch.no_grad():
                return self._q(torch.tensor(sa, dtype=torch.float32)).squeeze(-1).numpy()
        return sa @ self.w_q + self.b_q

    # ---- training --------------------------------------------------------
    def fit(self, transitions: list[Transition]) -> list[float]:
        if not transitions:
            raise ValueError("No transitions to fit.")
        if self._init_torch():
            return self._fit_torch(transitions)
        return self._fit_numpy(transitions)

    def _arrays(self, transitions: list[Transition]):
        s = np.stack([t.state for t in transitions]).astype(np.float32)
        a = np.stack([t.action for t in transitions]).astype(np.float32)
        sa = np.concatenate([s, a], axis=1)
        r = np.array([t.reward for t in transitions], dtype=np.float32)
        # Standardise rewards: with gamma>0 the raw scale (rewards up to ~8)
        # makes value targets ~r/(1-gamma) and the TD MSE explode. AWR only
        # uses the *relative* advantage (which we z-score), so rescaling r is
        # free and keeps the bootstrap numerically stable.
        r_std = float(np.std(r))
        if r_std > 1e-8:
            r = (r - float(np.mean(r))) / r_std
        # Terminal transitions have no next state; use a zero row + 0 mask.
        nonterminal = np.array([t.next_state is not None for t in transitions], dtype=np.float32)
        s_next = np.stack(
            [t.next_state if t.next_state is not None else np.zeros(STATE_DIM, np.float32)
             for t in transitions]
        ).astype(np.float32)
        return s, sa, r, s_next, nonterminal

    def _fit_torch(self, transitions: list[Transition]) -> list[float]:
        import copy

        import torch
        import torch.nn.functional as functional

        cfg = self.config
        s, sa, r, s_next, nonterm = self._arrays(transitions)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._v, self._q = self._v.to(device), self._q.to(device)
        # Target-Q network (Polyak) — its slow drift is what stops V and Q from
        # chasing each other into divergence under the gamma>0 TD bootstrap.
        q_target = copy.deepcopy(self._q).to(device)
        for p in q_target.parameters():
            p.requires_grad_(False)

        s_t = torch.tensor(s, device=device)
        sa_t = torch.tensor(sa, device=device)
        r_t = torch.tensor(r, device=device)
        sn_t = torch.tensor(s_next, device=device)
        nt_t = torch.tensor(nonterm, device=device)

        opt = torch.optim.Adam(
            list(self._v.parameters()) + list(self._q.parameters()),
            lr=cfg.lr, weight_decay=0.01,
        )
        n = len(transitions)
        losses: list[float] = []
        for epoch in range(cfg.epochs):
            idx = torch.randperm(n, device=device)
            epoch_loss, nb = 0.0, 0
            for start in range(0, n, cfg.batch_size):
                b = idx[start : start + cfg.batch_size]
                # Q toward TD target r + gamma * V(s') (V detached, masked at terminals).
                with torch.no_grad():
                    v_next = self._v(sn_t[b]).squeeze(-1) * nt_t[b]
                    q_td = r_t[b] + cfg.gamma * v_next
                q_pred = self._q(sa_t[b]).squeeze(-1)
                loss_q = functional.mse_loss(q_pred, q_td)
                # V toward TARGET-Q(s,a) with expectile loss (no OOD action query).
                with torch.no_grad():
                    q_sa = q_target(sa_t[b]).squeeze(-1)
                v_pred = self._v(s_t[b]).squeeze(-1)
                diff = q_sa - v_pred
                w = torch.where(diff > 0, cfg.expectile, 1.0 - cfg.expectile)
                loss_v = torch.mean(w * diff**2)
                loss = loss_q + loss_v
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self._v.parameters()) + list(self._q.parameters()), cfg.grad_clip
                )
                opt.step()
                # Polyak update of target Q.
                with torch.no_grad():
                    for tp, p in zip(q_target.parameters(), self._q.parameters()):
                        tp.mul_(1 - cfg.polyak).add_(cfg.polyak * p)
                epoch_loss += float(loss.item())
                nb += 1
            losses.append(epoch_loss / max(nb, 1))
            if epoch % 50 == 0:
                logger.info("IQL epoch %d: loss=%.4f", epoch, losses[-1])
        self._v, self._q = self._v.cpu(), self._q.cpu()
        return losses

    def _fit_numpy(self, transitions: list[Transition]) -> list[float]:
        cfg = self.config
        s, sa, r, s_next, nonterm = self._arrays(transitions)
        n = len(transitions)
        losses: list[float] = []
        rng = np.random.default_rng(cfg.seed)
        # Linear TD tolerates a far smaller step than the MLP before the
        # bootstrap drifts (Baird's counterexample), so the fallback uses 0.1x
        # the configured lr — verified stable where 1x slowly diverges.
        lr = cfg.lr * 0.1
        # Polyak target-Q params (mirror the torch path).
        w_q_t, b_q_t = self.w_q.copy(), self.b_q

        def _clip(grad: np.ndarray) -> np.ndarray:
            norm = float(np.linalg.norm(grad))
            return grad * (cfg.grad_clip / norm) if norm > cfg.grad_clip else grad

        for epoch in range(cfg.epochs):
            order = rng.permutation(n)
            epoch_loss, nb = 0.0, 0
            for start in range(0, n, cfg.batch_size):
                b = order[start : start + cfg.batch_size]
                sb, sab, rb = s[b], sa[b], r[b]
                snb, ntb = s_next[b], nonterm[b]
                # Q regression toward TD target r + gamma * V(s').
                v_next = (snb @ self.w_v + self.b_v) * ntb
                q_td = rb + cfg.gamma * v_next
                q_pred = sab @ self.w_q + self.b_q
                q_err = q_pred - q_td
                self.w_q -= lr * _clip((sab.T @ q_err) / len(sab) + 0.01 * self.w_q)
                self.b_q -= lr * float(np.mean(q_err))
                # V expectile regression toward TARGET-Q.
                q_sa = sab @ w_q_t + b_q_t
                v_pred = sb @ self.w_v + self.b_v
                diff = q_sa - v_pred
                ew = _expectile_loss_np(diff, cfg.expectile)
                v_grad = -2.0 * ew * diff  # d/dv of ew*(q-v)^2
                self.w_v -= lr * _clip((sb.T @ v_grad) / len(sb) + 0.01 * self.w_v)
                self.b_v -= lr * float(np.mean(v_grad))
                # Polyak update of target Q.
                w_q_t = (1 - cfg.polyak) * w_q_t + cfg.polyak * self.w_q
                b_q_t = (1 - cfg.polyak) * b_q_t + cfg.polyak * self.b_q
                epoch_loss += float(np.mean(q_err**2) + np.mean(ew * diff**2))
                nb += 1
            losses.append(epoch_loss / max(nb, 1))
            if epoch % 50 == 0:
                logger.info("IQL epoch %d (numpy): loss=%.4f", epoch, losses[-1])
        return losses

    # ---- advantage / weights --------------------------------------------
    def advantages(self, transitions: list[Transition]) -> np.ndarray:
        s = np.stack([t.state for t in transitions]).astype(np.float32)
        a = np.stack([t.action for t in transitions]).astype(np.float32)
        sa = np.concatenate([s, a], axis=1)
        return self._qvalue(sa) - self._value(s)

    def compute_reward_weights(self, transitions: list[Transition]) -> dict[str, float]:
        """AWR weights {episode_id: clip(exp(A/beta), lo, hi)} from learned advantage."""
        if not transitions:
            return {}
        adv = self.advantages(transitions)
        if self.config.normalize_advantage:
            std = float(np.std(adv))
            adv = (adv - float(np.mean(adv))) / (std if std > 1e-8 else 1.0)
        lo, hi = self.config.weight_clip
        w = np.clip(np.exp(adv / self.config.beta), lo, hi)
        return {t.episode_id: float(wi) for t, wi in zip(transitions, w)}

    # ---- persistence -----------------------------------------------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "gamma": self.config.gamma,
            "expectile": self.config.expectile,
            "beta": self.config.beta,
            "state_dim": STATE_DIM,
            "action_dim": ACTION_DIM,
        }
        if self._use_torch and self._v is not None:
            import torch

            torch.save(
                {"v": self._v.state_dict(), "q": self._q.state_dict()},
                str(path).replace(".json", ".pt"),
            )
            meta["type"] = "torch"
        else:
            meta.update(
                type="numpy",
                w_v=self.w_v.tolist(), b_v=float(self.b_v),
                w_q=self.w_q.tolist(), b_q=float(self.b_q),
            )
        path.write_text(json.dumps(meta, indent=2))


def train_offline_rl(
    layout,
    slugs: list[str],
    output_path: Path,
    config: IQLConfig | None = None,
    reward_config=None,
    pure_terminal: bool = False,
) -> tuple[IQLModel, dict[str, float]]:
    """Train the IQL model over `slugs` transitions and return (model, weights).

    The weights dict {episode_id: AWR weight} is the integration seam consumed
    by finetune.export_jsonl (reward_weights=...).

    reward_config: optional RewardConfig shaping the per-step reward (see
        load_transitions). Use RewardConfig(use_revenue=False,
        use_patient_reach=False) to let the discount gamma — not the hand-set
        3-yr revenue horizon — do the temporal credit assignment.
    """
    config = config or IQLConfig()
    transitions = load_transitions(
        layout, slugs, reward_config=reward_config, pure_terminal=pure_terminal
    )
    model = IQLModel(config)
    losses = model.fit(transitions)
    logger.info("offline_rl training done (gamma=%.2f). Final loss=%.4f",
                config.gamma, losses[-1] if losses else 0.0)
    weights = model.compute_reward_weights(transitions)
    model.save(output_path)
    return model, weights

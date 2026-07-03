"""Inverse Reinforcement Learning reward model for clinical trial strategy.

Learns a reward function r(state, action) from observed sponsor decisions,
under the assumption that sponsors are approximately optimal decision-makers.

Uses Maximum Entropy IRL (Ziebart et al. 2008): the learned reward explains
observed behavior while maximizing entropy over unobserved choices.

Architecture follows the product_simulation IRL implementation.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class IRLConfig:
    """Configuration for IRL reward learning.

    ``loss`` selects the training objective:
    - ``"margin"`` (default): pairwise margin ranking over high/low-outcome
      windows — ordinal, the as-built LR-BC objective.
    - ``"regression"``: regress the reward MLP DIRECTLY onto the cardinal
      target (entry["reward_weight"] in the JSONL) with a Huber loss. The
      outcomes are measured cardinal quantities, so regressing onto them
      preserves magnitude information the preference pairs throw away, and
      learns all reward signals jointly in one head.
    """

    hidden_dim: int = 128
    n_layers: int = 2
    lr: float = 1e-3
    epochs: int = 200
    batch_size: int = 32
    dropout: float = 0.1
    n_negative_samples: int = 5  # Random actions per positive example
    seed: int = 42
    loss: str = "margin"  # "margin" (pairwise ranking) | "regression" (cardinal)
    huber_delta: float = 1.0  # transition point for the regression Huber loss


def featurize_state(state_dict: dict) -> np.ndarray:
    """Convert a ProgramState dict to a numerical feature vector.

    Features capture program maturity, competitive pressure, outcomes,
    and commercial context at the decision point.

    Returns ~30-dimensional feature vector.
    """
    completed = state_dict.get("completed_trials", [])
    ongoing = state_dict.get("ongoing_trials", [])
    competitors = state_dict.get("competitors", [])
    approvals = state_dict.get("prior_approvals", [])
    epi = state_dict.get("epidemiology") or {}
    revenue = state_dict.get("revenue_at_date", [])

    # Phase distribution of completed trials
    n_p1 = sum(1 for t in completed if "Phase 1" in str(t.get("phases", [])))
    n_p2 = sum(1 for t in completed if "Phase 2" in str(t.get("phases", [])))
    n_p3 = sum(1 for t in completed if "Phase 3" in str(t.get("phases", [])))

    # Outcome signals from completed trials
    n_success = sum(
        1 for t in completed
        if t.get("outcome_data", {}).get("outcome", "").lower() in ("success", "completed")
    )
    n_failed = sum(
        1 for t in completed
        if t.get("outcome_data", {}).get("outcome", "").lower() in ("failure", "terminated")
    )

    # Unique indications explored
    all_conditions = []
    for t in completed + ongoing:
        all_conditions.extend(t.get("conditions", []))
    n_unique_indications = len(set(all_conditions))

    # Revenue
    latest_rev = 0
    rev_growth = 0
    if revenue:
        latest_rev = revenue[-1].get("revenue_usd") or 0
        if len(revenue) >= 2:
            prev = revenue[-2].get("revenue_usd") or 0
            if prev > 0:
                rev_growth = (latest_rev - prev) / prev

    features = np.array([
        # Program maturity (6)
        len(completed),
        len(ongoing),
        len(approvals),
        n_p1,
        n_p2,
        n_p3,
        # Indication breadth (2)
        n_unique_indications,
        n_unique_indications / max(len(completed) + len(ongoing), 1),
        # Competitive pressure (2)
        len(competitors),
        sum(1 for c in competitors if "Phase 3" in str(c.get("phase", ""))),
        # Epidemiology (3)
        math.log(1 + (epi.get("new_cases_us") or 0)),
        (epi.get("five_year_survival_pct") or 50) / 100,
        math.log(1 + (epi.get("incidence_rate_per_100k") or 0)),
        # Commercial (3)
        math.log(1 + latest_rev),
        rev_growth,
        1.0 if approvals else 0.0,
        # Outcome signals (3)
        n_success,
        n_failed,
        n_success / max(n_success + n_failed, 1),
        # Temporal (2)
        len(completed) + len(ongoing),  # Program velocity proxy
        n_p3 / max(len(completed), 1),  # Phase 3 ratio
    ], dtype=np.float32)

    return features


def featurize_action(trials: list[dict]) -> np.ndarray:
    """Convert a list of trial dicts (window actions) to a feature vector.

    Captures the portfolio-level characteristics of the decision.
    """
    if not trials:
        return np.zeros(10, dtype=np.float32)

    n_trials = len(trials)
    n_p1 = sum(1 for t in trials if "Phase 1" in t.get("phase", ""))
    n_p2 = sum(1 for t in trials if "Phase 2" in t.get("phase", ""))
    n_p3 = sum(1 for t in trials if "Phase 3" in t.get("phase", ""))
    n_novel = sum(1 for t in trials if t.get("trial_type") == "indication_expansion")
    n_combo = sum(1 for t in trials if t.get("trial_type") == "combination")
    n_confirm = sum(1 for t in trials if t.get("trial_type") == "confirmatory")

    # Indication diversity
    indications = set(t.get("indication", "") for t in trials)
    diversity = len(indications) / max(n_trials, 1)

    # Mean novelty
    type_scores = {"indication_expansion": 1.0, "combination": 0.7, "confirmatory": 0.1}
    mean_novelty = np.mean([type_scores.get(t.get("trial_type", ""), 0.1) for t in trials])

    return np.array([
        n_trials,
        n_p1, n_p2, n_p3,
        n_novel, n_combo, n_confirm,
        diversity,
        mean_novelty,
        n_p3 / max(n_trials, 1),  # Phase 3 fraction
    ], dtype=np.float32)


STATE_DIM = 21  # from featurize_state
ACTION_DIM = 10  # from featurize_action
SA_DIM = STATE_DIM + ACTION_DIM  # Combined state-action features


def _extract_state_from_prompt(user_msg: str) -> dict:
    """Extract approximate state features from the user prompt text.

    Parses the structured sections (Completed Trials, Ongoing, Competitors, etc.)
    to build a numerical state representation.
    """
    import re

    state = {
        "completed_trials": [],
        "ongoing_trials": [],
        "competitors": [],
        "prior_approvals": [],
        "epidemiology": {},
        "revenue_at_date": [],
    }

    # Count completed trials
    completed_section = re.findall(
        r"## Completed Trials\n(.*?)(?=\n## |\n\n## |$)", user_msg, re.DOTALL
    )
    if completed_section:
        state["completed_trials"] = [
            {"phases": ["Phase 3"] if "Phase 3" in line else
             ["Phase 2"] if "Phase 2" in line else
             ["Phase 1"] if "Phase 1" in line else [],
             "conditions": [],
             "outcome_data": {"outcome": "success"} if "success" in line.lower() or "→" in line else {}}
            for line in completed_section[0].split("\n") if line.strip().startswith("-")
        ]

    # Count ongoing
    ongoing_section = re.findall(
        r"## Ongoing Trials.*?\n(.*?)(?=\n## |\n\n## |$)", user_msg, re.DOTALL
    )
    if ongoing_section:
        state["ongoing_trials"] = [
            {} for line in ongoing_section[0].split("\n") if line.strip().startswith("-")
        ]

    # Count competitors
    comp_section = re.findall(
        r"## Competitive Landscape.*?\n(.*?)(?=\n## |\n\n## |$)", user_msg, re.DOTALL
    )
    if comp_section:
        state["competitors"] = [
            {"phase": "Phase 3" if "Phase 3" in line else "Phase 2"}
            for line in comp_section[0].split("\n") if line.strip().startswith("-")
        ]

    # Epidemiology
    cases_match = re.search(r"new cases/year:\s*([\d,]+)", user_msg)
    survival_match = re.search(r"5-year survival:\s*([\d.]+)%", user_msg)
    if cases_match:
        state["epidemiology"]["new_cases_us"] = int(cases_match.group(1).replace(",", ""))
    if survival_match:
        state["epidemiology"]["five_year_survival_pct"] = float(survival_match.group(1))

    # Revenue
    rev_matches = re.findall(r"\$([0-9,.]+)M", user_msg)
    for r in rev_matches[-4:]:
        try:
            state["revenue_at_date"].append({"revenue_usd": float(r.replace(",", ""))})
        except ValueError:
            pass

    # Approvals
    if "Prior Approvals" in user_msg:
        state["prior_approvals"] = ["approved"]

    return state


def _generate_counterfactual_action(
    positive_trials: list[dict],
    all_examples: list[list[dict]],
    rng: "np.random.Generator",
) -> list[dict]:
    """Generate a counterfactual negative action.

    Creates plausible alternatives the sponsor COULD have taken but didn't:
    - Different number of trials (more or fewer)
    - Different trial type mix (swap confirmatory ↔ expansion)
    - Different phase distribution
    """
    strategy = rng.choice(["swap_types", "change_size", "other_program", "mutate"])

    if strategy == "swap_types":
        # Swap trial types: confirmatory ↔ indication_expansion
        swapped = []
        type_swap = {
            "confirmatory": "indication_expansion",
            "indication_expansion": "confirmatory",
            "combination": "indication_expansion",
        }
        for t in positive_trials:
            new_t = dict(t)
            old_type = t.get("trial_type", "confirmatory")
            new_t["trial_type"] = type_swap.get(old_type, old_type)
            swapped.append(new_t)
        return swapped

    elif strategy == "change_size":
        # Different portfolio size
        n = len(positive_trials)
        if n > 1 and rng.random() > 0.5:
            # Fewer trials
            k = max(1, rng.integers(1, n))
            return list(rng.choice(positive_trials, size=k, replace=False))
        else:
            # More trials — duplicate some
            extra = list(rng.choice(positive_trials, size=min(3, n), replace=True))
            return positive_trials + extra

    elif strategy == "other_program":
        # Use action from a different program entirely
        idx = rng.integers(0, len(all_examples))
        return all_examples[idx]

    else:  # mutate
        # Change phases
        phase_swap = {"Phase 1": "Phase 3", "Phase 2": "Phase 1", "Phase 3": "Phase 2"}
        mutated = []
        for t in positive_trials:
            new_t = dict(t)
            new_t["phase"] = phase_swap.get(t.get("phase", ""), t.get("phase", ""))
            mutated.append(new_t)
        return mutated


def build_irl_dataset(
    episodes_jsonl: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build IRL training dataset from real outcome pairs.

    Instead of synthetic counterfactuals, pairs REAL decisions ranked by
    actual outcomes: windows that led to approvals/revenue/patients (high
    reward_weight) vs windows with failures/stagnation (low reward_weight).

    Returns (positive_sa, negative_sa, pair_weights).
    - positive_sa: state-action features from high-outcome windows
    - negative_sa: state-action features from low-outcome windows
    - pair_weights: importance weight per pair
    """
    rng = np.random.default_rng(42)

    # Load all examples with their outcome weights
    examples = []  # (state_action_features, outcome_weight)

    for line in episodes_jsonl.read_text().strip().split("\n"):
        entry = json.loads(line)
        msgs = entry.get("messages", [])
        if len(msgs) < 3:
            continue

        outcome_weight = entry.get("reward_weight", 0.5)
        user_msg = msgs[1]["content"]
        state_dict = _extract_state_from_prompt(user_msg)
        state_features = featurize_state(state_dict)

        gt = json.loads(msgs[2]["content"])
        trials = gt.get("trials", [])
        if trials:
            sa = np.concatenate([state_features, featurize_action(trials)])
            examples.append((sa, outcome_weight))

    if not examples:
        raise ValueError("No examples found in JSONL")

    # Split into high-outcome and low-outcome groups
    # High = above median outcome weight (successful decisions)
    # Low = below median (unsuccessful or neutral decisions)
    all_weights = [w for _, w in examples]
    median_weight = float(np.median(all_weights))

    high = [(sa, w) for sa, w in examples if w > median_weight]
    low = [(sa, w) for sa, w in examples if w <= median_weight]

    if not high or not low:
        # Fall back: split at mean
        mean_weight = float(np.mean(all_weights))
        high = [(sa, w) for sa, w in examples if w > mean_weight]
        low = [(sa, w) for sa, w in examples if w <= mean_weight]

    logger.info(
        "Outcome pairs: %d high (weight>%.2f), %d low",
        len(high), median_weight, len(low),
    )

    # Create pairs: each high-outcome example paired with a random low-outcome example
    n_pairs = min(len(high), len(low)) * 2  # Oversample for coverage
    positive_sa = []
    negative_sa = []
    pair_weights = []

    for i in range(n_pairs):
        h_idx = rng.integers(0, len(high))
        l_idx = rng.integers(0, len(low))

        positive_sa.append(high[h_idx][0])
        negative_sa.append(low[l_idx][0])
        # Weight the pair by how different the outcomes are
        weight_diff = high[h_idx][1] - low[l_idx][1]
        pair_weights.append(max(0.1, weight_diff))

    return (
        np.array(positive_sa),
        np.array(negative_sa),
        np.array(pair_weights, dtype=np.float32),
    )


def build_regression_dataset(
    episodes_jsonl: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (state_action_features, cardinal_target) for regression training.

    The cardinal target is ``entry["reward_weight"]`` — the per-window reward
    weight already written into the JSONL (the hand reward's normalized_weight,
    or any other reward dict that was exported). Unlike build_irl_dataset, this
    keeps the magnitude of every example rather than collapsing to high/low
    preference pairs.

    Returns (features [N, SA_DIM], targets [N]). Examples without trials or a
    reward_weight are skipped.
    """
    features: list[np.ndarray] = []
    targets: list[float] = []

    for line in episodes_jsonl.read_text().strip().split("\n"):
        if not line:
            continue
        entry = json.loads(line)
        msgs = entry.get("messages", [])
        if len(msgs) < 3 or "reward_weight" not in entry:
            continue
        state_dict = _extract_state_from_prompt(msgs[1]["content"])
        state_features = featurize_state(state_dict)
        gt = json.loads(msgs[2]["content"])
        trials = gt.get("trials", [])
        if not trials:
            continue
        sa = np.concatenate([state_features, featurize_action(trials)])
        features.append(sa)
        targets.append(float(entry["reward_weight"]))

    if not features:
        raise ValueError(
            "No regression examples found — JSONL needs reward_weight fields "
            "(export with a RewardConfig / RL split first)."
        )

    return np.array(features, dtype=np.float32), np.array(targets, dtype=np.float32)


class IRLRewardModel:
    """MLP reward model: r(state, action) → scalar.

    Uses PyTorch when available (GPU, proper autograd), falls back to
    numpy linear model. Captures state-action interactions:
    "diversity is good WHEN you have strong Phase 2 data."

    Outcome-weighted training prioritizes learning from successful decisions.
    """

    def __init__(self, config: IRLConfig | None = None):
        self.config = config or IRLConfig()
        self._use_torch = False
        self._model = None  # PyTorch model (if available)
        # Numpy fallback
        np.random.seed(self.config.seed)
        self.w: np.ndarray = np.random.randn(SA_DIM).astype(np.float32) * 0.01
        self.b: float = 0.0

    def _init_torch(self):
        """Try to initialize PyTorch MLP."""
        try:
            import torch
            import torch.nn as nn

            class RewardMLP(nn.Module):
                def __init__(self, input_dim, hidden_dim, n_layers, dropout):
                    super().__init__()
                    layers = []
                    dims = [input_dim] + [hidden_dim] * n_layers + [1]
                    for i in range(len(dims) - 1):
                        layers.append(nn.Linear(dims[i], dims[i + 1]))
                        if i < len(dims) - 2:
                            layers.append(nn.ReLU())
                            layers.append(nn.Dropout(dropout))
                    self.net = nn.Sequential(*layers)

                def forward(self, x):
                    return self.net(x).squeeze(-1)

            self._model = RewardMLP(
                SA_DIM, self.config.hidden_dim, self.config.n_layers, self.config.dropout
            )
            self._use_torch = True
            logger.info("IRL using PyTorch MLP (%d params)", sum(p.numel() for p in self._model.parameters()))
            return True
        except ImportError:
            logger.info("IRL falling back to numpy linear model (no torch)")
            return False

    def predict(self, features: np.ndarray) -> float:
        if self._use_torch and self._model is not None:
            import torch
            with torch.no_grad():
                x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
                return float(self._model(x).item())
        return float(features @ self.w + self.b)

    def predict_batch(self, features: np.ndarray) -> np.ndarray:
        if self._use_torch and self._model is not None:
            import torch
            with torch.no_grad():
                x = torch.tensor(features, dtype=torch.float32)
                return self._model(x).numpy()
        return features @ self.w + self.b

    def train(
        self,
        positive_actions: np.ndarray,
        negative_actions: np.ndarray,
        outcome_weights: np.ndarray | None = None,
    ) -> list[float]:
        """Train with outcome-weighted pairwise ranking loss.

        Uses PyTorch autograd when available (fast, captures interactions).
        Falls back to numpy analytical gradient (linear model only).
        """
        if outcome_weights is None:
            outcome_weights = np.ones(len(positive_actions), dtype=np.float32)

        # Try PyTorch first
        if self._init_torch():
            return self._train_torch(positive_actions, negative_actions, outcome_weights)
        return self._train_numpy(positive_actions, negative_actions, outcome_weights)

    def _train_torch(self, pos: np.ndarray, neg: np.ndarray, wts: np.ndarray) -> list[float]:
        """Train with PyTorch — proper autograd, captures interactions."""
        import torch
        import torch.nn.functional as F

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = self._model.to(device)

        pos_t = torch.tensor(pos, dtype=torch.float32, device=device)
        neg_t = torch.tensor(neg, dtype=torch.float32, device=device)
        wts_t = torch.tensor(wts, dtype=torch.float32, device=device)

        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.config.lr, weight_decay=0.01)
        n = len(pos)
        margin = 1.0
        losses = []

        for epoch in range(self.config.epochs):
            idx = torch.randperm(n, device=device)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n, self.config.batch_size):
                batch_idx = idx[start : start + self.config.batch_size]

                r_pos = self._model(pos_t[batch_idx])
                r_neg = self._model(neg_t[batch_idx])
                w = wts_t[batch_idx]

                # Outcome-weighted pairwise margin loss
                loss = torch.mean(w * F.relu(margin - r_pos + r_neg))

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            losses.append(avg_loss)

            if epoch % 50 == 0:
                with torch.no_grad():
                    r_p = self._model(pos_t).mean().item()
                    r_n = self._model(neg_t).mean().item()
                logger.info(
                    "Epoch %d: loss=%.4f r_pos=%.3f r_neg=%.3f gap=%.3f",
                    epoch, avg_loss, r_p, r_n, r_p - r_n,
                )

        self._model = self._model.cpu()
        return losses

    def _train_numpy(self, pos: np.ndarray, neg: np.ndarray, wts: np.ndarray) -> list[float]:
        """Fallback: numpy linear model with analytical gradient."""
        losses = []
        n = len(pos)
        margin = 1.0

        for epoch in range(self.config.epochs):
            idx = np.random.permutation(n)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n, self.config.batch_size):
                batch_idx = idx[start : start + self.config.batch_size]
                p, ne, w = pos[batch_idx], neg[batch_idx], wts[batch_idx]

                r_pos = p @ self.w + self.b
                r_neg = ne @ self.w + self.b

                diff = margin - r_pos + r_neg
                violation = (diff > 0).astype(np.float32)
                loss = np.mean(w * np.maximum(0, diff))

                wv = (w * violation)[:, None]
                self.w -= self.config.lr * (np.mean(wv * (ne - p), axis=0) + 0.01 * self.w)
                self.b -= self.config.lr * np.mean(w * violation * (-1))

                epoch_loss += loss
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            losses.append(avg_loss)

            if epoch % 50 == 0:
                r_p = np.mean(pos @ self.w + self.b)
                r_n = np.mean(neg @ self.w + self.b)
                logger.info("Epoch %d: loss=%.4f gap=%.3f", epoch, avg_loss, r_p - r_n)

        return losses

    def train_regression(
        self,
        features: np.ndarray,
        targets: np.ndarray,
    ) -> list[float]:
        """Train the reward MLP to REGRESS onto cardinal targets (Huber loss).

        Drop-in alternative to the pairwise-margin ``train``; uses PyTorch
        autograd when available, falls back to a numpy linear model.
        """
        if self._init_torch():
            return self._train_regression_torch(features, targets)
        return self._train_regression_numpy(features, targets)

    def _train_regression_torch(self, feats: np.ndarray, targets: np.ndarray) -> list[float]:
        """Regression training with PyTorch + Huber (smooth L1) loss."""
        import torch
        from torch.nn.functional import huber_loss

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = self._model.to(device)

        x = torch.tensor(feats, dtype=torch.float32, device=device)
        y = torch.tensor(targets, dtype=torch.float32, device=device)

        optimizer = torch.optim.Adam(
            self._model.parameters(), lr=self.config.lr, weight_decay=0.01
        )
        n = len(feats)
        losses = []

        for epoch in range(self.config.epochs):
            idx = torch.randperm(n, device=device)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n, self.config.batch_size):
                batch_idx = idx[start : start + self.config.batch_size]
                pred = self._model(x[batch_idx])
                loss = huber_loss(pred, y[batch_idx], delta=self.config.huber_delta)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1
            avg_loss = epoch_loss / max(n_batches, 1)
            losses.append(avg_loss)
            if epoch % 50 == 0:
                logger.info("Regression epoch %d: huber=%.4f", epoch, avg_loss)

        self._model = self._model.cpu()
        return losses

    def _train_regression_numpy(self, feats: np.ndarray, targets: np.ndarray) -> list[float]:
        """Fallback: numpy linear model regressed with a Huber objective."""
        losses = []
        n = len(feats)
        delta = self.config.huber_delta

        for epoch in range(self.config.epochs):
            idx = np.random.permutation(n)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n, self.config.batch_size):
                batch_idx = idx[start : start + self.config.batch_size]
                xb, yb = feats[batch_idx], targets[batch_idx]
                pred = xb @ self.w + self.b
                err = pred - yb
                # Huber loss + its gradient w.r.t. prediction.
                small = np.abs(err) <= delta
                loss = np.mean(
                    np.where(small, 0.5 * err**2, delta * (np.abs(err) - 0.5 * delta))
                )
                grad_pred = np.where(small, err, delta * np.sign(err))
                self.w -= self.config.lr * (
                    (xb.T @ grad_pred) / len(xb) + 0.01 * self.w
                )
                self.b -= self.config.lr * float(np.mean(grad_pred))
                epoch_loss += loss
                n_batches += 1
            avg_loss = epoch_loss / max(n_batches, 1)
            losses.append(avg_loss)
            if epoch % 50 == 0:
                logger.info("Regression epoch %d (numpy): huber=%.4f", epoch, avg_loss)

        return losses

    def get_feature_importance(self) -> dict[str, float]:
        """Return feature importance for interpretability.

        For linear model: weight magnitudes.
        For MLP: first-layer weight norms (approximate importance).
        """
        state_names = [
            "n_completed", "n_ongoing", "n_approvals",
            "n_p1", "n_p2", "n_p3",
            "n_indications", "indication_diversity",
            "n_competitors", "n_competitor_p3",
            "log_cases", "survival", "log_incidence",
            "log_revenue", "rev_growth", "has_approval",
            "n_success", "n_failed", "success_rate",
            "program_size", "p3_ratio",
        ]
        action_names = [
            "n_trials", "a_p1", "a_p2", "a_p3",
            "a_novel", "a_combo", "a_confirm",
            "a_diversity", "a_novelty_score", "a_p3_frac",
        ]
        names = state_names + action_names

        if self._use_torch and self._model is not None:
            # First layer weight norms as importance
            import torch
            first_layer = list(self._model.net.children())[0]
            with torch.no_grad():
                importance = first_layer.weight.abs().mean(dim=0).numpy()
            return {name: float(importance[i]) for i, name in enumerate(names)}

        return {name: float(self.w[i]) for i, name in enumerate(names)}

    def compute_reward_weights(
        self,
        episodes_jsonl: Path,
    ) -> dict[str, float]:
        """Compute IRL-based reward weights for training episodes.

        Returns {episode_index: weight} where weight is proportional
        to the learned reward for that episode's action.
        """
        weights = {}
        lines = episodes_jsonl.read_text().strip().split("\n")

        rewards = []
        for line in lines:
            entry = json.loads(line)
            msgs = entry.get("messages", [])
            if len(msgs) < 3:
                rewards.append(0.0)
                continue
            # Extract state from prompt
            user_msg = msgs[1]["content"]
            state_dict = _extract_state_from_prompt(user_msg)
            state_features = featurize_state(state_dict)
            # Extract action from target
            gt = json.loads(msgs[2]["content"])
            trials = gt.get("trials", [])
            if trials:
                sa_features = np.concatenate([state_features, featurize_action(trials)])
                r = self.predict(sa_features)
                rewards.append(r)
            else:
                rewards.append(0.0)

        # Normalize using softmax-style weighting for smoother distribution
        # This avoids the extreme skew of linear normalization
        if rewards:
            r_arr = np.array(rewards)
            # Center and scale
            r_centered = r_arr - np.mean(r_arr)
            r_std = np.std(r_centered) if np.std(r_centered) > 0 else 1.0
            r_scaled = r_centered / r_std
            # Softmax with temperature
            temperature = 1.0
            exp_r = np.exp(r_scaled / temperature)
            softmax_w = exp_r / np.mean(exp_r)
            # Clamp to [0.3, 3.0] — less extreme than [0.1, 3.0]
            for i, w in enumerate(softmax_w):
                weights[str(i)] = float(np.clip(w, 0.3, 3.0))

        return weights

    def save(self, path: Path):
        """Save model weights."""
        path.parent.mkdir(parents=True, exist_ok=True)
        if self._use_torch and self._model is not None:
            import torch
            torch.save(self._model.state_dict(), str(path).replace(".json", ".pt"))
            data = {
                "type": "torch",
                "config": {"hidden_dim": self.config.hidden_dim, "n_layers": self.config.n_layers},
                "feature_importance": self.get_feature_importance(),
            }
        else:
            data = {
                "type": "numpy",
                "w": self.w.tolist(),
                "b": float(self.b),
                "feature_importance": self.get_feature_importance(),
            }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> IRLRewardModel:
        """Load model weights."""
        data = json.loads(path.read_text())
        model = cls()
        if data.get("type") == "torch":
            config = IRLConfig(
                hidden_dim=data["config"]["hidden_dim"],
                n_layers=data["config"]["n_layers"],
            )
            model.config = config
            model._init_torch()
            import torch
            pt_path = str(path).replace(".json", ".pt")
            model._model.load_state_dict(torch.load(pt_path, weights_only=True))
        else:
            model.w = np.array(data["w"], dtype=np.float32)
            model.b = data.get("b", 0.0)
        return model


def train_irl_reward(
    train_jsonl: Path,
    output_path: Path,
    config: IRLConfig | None = None,
) -> IRLRewardModel:
    """Train IRL reward model from training JSONL and save it.

    Returns the trained model.
    """
    config = config or IRLConfig()
    model = IRLRewardModel(config)

    if config.loss == "regression":
        logger.info("Building regression dataset (cardinal targets) from %s", train_jsonl)
        features, targets = build_regression_dataset(train_jsonl)
        logger.info(
            "Regression dataset: %d examples (dim=%d), "
            "targets: mean=%.2f min=%.2f max=%.2f",
            len(features), features.shape[1],
            float(np.mean(targets)), float(np.min(targets)), float(np.max(targets)),
        )
        losses = model.train_regression(features, targets)
    else:
        logger.info("Building IRL dataset (pairwise margin) from %s", train_jsonl)
        positive_actions, negative_actions, outcome_weights = build_irl_dataset(train_jsonl)
        logger.info(
            "IRL dataset: %d positive, %d negative (dim=%d), "
            "outcome weights: mean=%.2f min=%.2f max=%.2f",
            len(positive_actions), len(negative_actions), positive_actions.shape[1],
            np.mean(outcome_weights), np.min(outcome_weights), np.max(outcome_weights),
        )
        losses = model.train(positive_actions, negative_actions, outcome_weights)

    logger.info("Training complete (%s). Final loss: %.4f",
                config.loss, losses[-1] if losses else 0)

    model.save(output_path)
    logger.info("Saved IRL model to %s", output_path)

    return model

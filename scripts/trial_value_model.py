#!/usr/bin/env python3
"""Per-TRIAL value model + decision-quality estimator (CPU; no LLM retrain).

The window-level offline-RL has one action per state -> the IQL improvement operator
has nothing to be optimistic over (degenerates to SARSA-style value estimation).
Treating EACH TRIAL as an action restores within-state action diversity (the successful
vs failed trials launched in the same window), so the expectile (tau>0.5) operator is
meaningful again.

We fit IQL V/Q across ALL drugs (so V(s) is the FIELD-wide expected value, not one
sponsor's), then score every real decision by its advantage:
    A(s, trial) = Q(s, trial) - V(s)
= "did this decision beat what the average program does from a comparable state?"
A becomes a retrospective DECISION-QUALITY score. Validation: known-bad decisions
(CheckMate-026, all-comers 1L NSCLC) should rank LOW; known-good (KEYNOTE-024,
PD-L1-selected 1L NSCLC) should rank HIGH.

Reward = per-trial outcome (+1 success/completed, -1 failure/terminated, 0 unknown);
gamma propagates it. Derived-only (no raw dependency).
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

import numpy as np

from trial_data.eval.approval_linker import build_acronym_map, extract_approvals_from_raw
from trial_data.eval.decision_evaluator import build_temporal_episodes, load_program_data
from trial_data.eval.offline_rl import (
    IQLConfig,
    IQLModel,
    Transition,
    _action_to_dicts,
    featurize_action,
    featurize_state,
)
from trial_data.storage.layout import StorageLayout

KNOWN = {  # nct -> (label, expected)
    "NCT02041533": ("CheckMate-026 (opdivo all-comers 1L NSCLC) — FAILED", "low"),
    "NCT02142738": ("KEYNOTE-024 (keytruda PD-L1-selected 1L NSCLC) — WON", "high"),
}


REWARD = os.environ.get("VM_REWARD", "outcome")  # "outcome" | "spec" (approval+fail+revenue)


def _revenue_credit(slug, d, approvals):
    appr = [a for a in approvals if a.pivotal_nct_ids]
    if not appr:
        return {}
    names = {d.asset.name.lower()} | {s.lower() for s in (d.asset.synonyms or [])}
    by_year = {}
    for r in d.revenue or []:
        if not any(n and n in str(r.get("product_name", "")).lower() for n in names):
            continue
        m = re.search(r"(20\d\d)", str(r.get("period", "")))
        if m:
            by_year[m.group(1)] = by_year.get(m.group(1), 0.0) + float(r.get("revenue_usd") or 0)
    peak = max(by_year.values()) if by_year else 0.0
    if peak <= 0:
        return {}
    appr_s = sorted(appr, key=lambda a: a.approval_date)
    ws = list(range(1, len(appr_s) + 1))
    credit = {}
    for a, w in zip(appr_s, ws):
        per = peak * w / sum(ws) / len(a.pivotal_nct_ids)
        for nct in a.pivotal_nct_ids:
            credit[nct] = credit.get(nct, 0.0) + per
    return {nct: math.log1p(v) for nct, v in credit.items()}


def build_trial_transitions(slugs, layout):
    trans, meta = [], []  # meta[i] = (slug, nct)
    for slug in slugs:
        try:
            d = load_program_data(slug, layout)
            eps = build_temporal_episodes(d, window_months=6, context_level=2)
        except Exception:
            continue
        approved, rev_credit = set(), {}
        if REWARD == "spec":
            raw = Path("data/raw") / slug
            if raw.exists():
                appr = extract_approvals_from_raw(raw, build_acronym_map(d.trials))
                approved = {n for a in appr for n in a.pivotal_nct_ids}
                rev_credit = _revenue_credit(slug, d, appr)
        states, acts = [], []
        for ep in eps:
            st = ep.state.model_dump() if hasattr(ep.state, "model_dump") else ep.state
            states.append(featurize_state(st))
            acts.append(list(getattr(ep, "window_actions", []) or []))
        for i, ep in enumerate(eps):
            nxt = states[i + 1] if i + 1 < len(states) else None
            for a in acts[i]:
                o = (d.outcomes.get(a.nct_id, {}).get("overall_outcome") or "").lower()
                if REWARD == "spec":
                    r = (2.0 if a.nct_id in approved else 0.0) \
                        - (1.0 if o in ("failure", "terminated") else 0.0) \
                        + rev_credit.get(a.nct_id, 0.0)
                elif o in ("success", "completed"):
                    r = 1.0
                elif o in ("failure", "terminated"):
                    r = -1.0
                else:
                    r = 0.0
                af = featurize_action([_action_to_dicts([a])[0]])
                trans.append(Transition(episode_id=f"{ep.episode_id}#{a.nct_id}", slug=slug,
                                         state=states[i], action=af, reward=r, next_state=nxt))
                meta.append((slug, a.nct_id))
    return trans, meta


def main() -> None:
    layout = StorageLayout()
    slugs = sorted(d for d in os.listdir("assets") if (Path("assets") / d).is_dir())
    trans, meta = build_trial_transitions(slugs, layout)
    print(f"per-trial transitions: {len(trans)} across {len(set(m[0] for m in meta))} drugs")

    model = IQLModel(IQLConfig(gamma=0.95, expectile=0.7, beta=0.5))
    model.fit(trans)
    adv = np.asarray(model.advantages(trans))
    # rank/percentile
    order = adv.argsort()  # ascending
    rank = np.empty_like(order)
    rank[order] = np.arange(len(adv))
    pct = 100.0 * rank / max(1, len(adv) - 1)

    # per-drug z-scored advantage (controls for drug-level scale; "best/worst WITHIN program")
    adv_pd = adv.copy()
    slugs_arr = [m[0] for m in meta]
    for s in set(slugs_arr):
        idx = [i for i, m in enumerate(meta) if m[0] == s]
        v = adv[idx]
        if len(v) > 1 and v.std() > 1e-6:
            adv_pd[idx] = (v - v.mean()) / v.std()
    order_pd = adv_pd.argsort()

    # population sanity check: do succeeded trials score above failed? (reward is built in,
    # so this is a sanity check, not an independent claim — the field-relative + gamma parts
    # are what make A a *decision-quality* signal beyond the raw outcome.)
    succ = [adv[i] for i, t in enumerate(trans) if t.reward > 0]
    fail = [adv[i] for i, t in enumerate(trans) if t.reward < 0]
    print(f"sanity: mean advantage  succeeded={np.mean(succ):+.3f} (n={len(succ)})  "
          f"failed={np.mean(fail):+.3f} (n={len(fail)})")

    by_nct = {}
    for i, (slug, nct) in enumerate(meta):
        by_nct.setdefault(nct, []).append((adv[i], pct[i], slug))

    print(f"\nadvantage: mean={adv.mean():+.3f} sd={adv.std():.3f}  "
          f"(higher = better-than-field decision)\n")
    print("=== KNOWN decisions (validation) ===")
    for nct, (label, exp) in KNOWN.items():
        if nct in by_nct:
            a, p, slug = by_nct[nct][0]
            print(f"  {label}\n    advantage={a:+.3f}  percentile={p:4.0f}%  (expected {exp})")
        else:
            print(f"  {label}: NCT {nct} not found in transitions")

    print("\n=== ACROSS-DRUG: bottom-6 / top-6 (global advantage) ===")
    for i in order[:6]:
        print(f"  worst A={adv[i]:+.3f} pct={pct[i]:3.0f}%  {meta[i][0]:12} {meta[i][1]}")
    for i in order[::-1][:6]:
        print(f"  best  A={adv[i]:+.3f} pct={pct[i]:3.0f}%  {meta[i][0]:12} {meta[i][1]}")
    print("\n=== PER-DRUG-NORMALISED: bottom-6 / top-6 (best/worst WITHIN each program) ===")
    for i in order_pd[:6]:
        print(f"  worst z={adv_pd[i]:+.2f}  {meta[i][0]:12} {meta[i][1]}")
    for i in order_pd[::-1][:6]:
        print(f"  best  z={adv_pd[i]:+.2f}  {meta[i][0]:12} {meta[i][1]}")
    Path("results").mkdir(exist_ok=True)
    import json
    json.dump({n: float(v[0][0]) for n, v in by_nct.items()},
              open("results/trial_decision_advantages.json", "w"))
    print("\n-> results/trial_decision_advantages.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Autoregressive rollout for the agent (GPT-5.4 L3 with tools).

At each test window, the agent sees:
  - real sponsor trials launched BEFORE the rollout boundary (frozen pre-roll history)
  - + its own prior-window predictions (treated as ongoing trials in tool returns)
  - real competitors / approvals / epidemiology / documents (exogenous, date-gated)
  - NO real sponsor trials launched in rollout windows 1..N (would be answer leakage)

The agent's tool calls are date-gated and exclude window-N's GT actions, same as
the static L3 eval. Only difference: real sponsor trials within the rollout
period are masked out, and the agent's predicted-trial history is grafted in.

Usage:
    DRUGS=tagrisso uv run python scripts/autoregressive/rollout_agent.py
"""

from __future__ import annotations

import json
import os
import sys
from copy import deepcopy
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "autoregressive"))

from state_surgery import predicted_trial_to_state_entry  # noqa: E402

DRUGS = ["tagrisso", "gleevec", "imbruvica", "keytruda", "opdivo"]
MODEL = "gpt-5.4"
RESULTS_DIR = Path("data/derived/eval_autoregressive")


def _trial_dict_to_normalized(synth: dict, decision_date: date):
    """Convert the synthetic state-trial dict produced by
    predicted_trial_to_state_entry into a *NormalizedTrial-shaped* object that
    the L3 tool handlers (which iterate data.sponsor_trials.values()) can use.
    We use a SimpleNamespace because the actual NormalizedTrial pydantic model
    has stricter validation than we need for synthetic stubs.
    """
    from types import SimpleNamespace
    from datetime import date as _date

    def _parse(d):
        if d is None: return None
        if isinstance(d, _date): return d
        try: return _date.fromisoformat(str(d))
        except Exception: return None

    return SimpleNamespace(
        nct_id=synth["nct_id"],
        acronym=synth.get("acronym"),
        brief_title=synth.get("conditions", ["predicted"])[0],
        official_title=None,
        phases=[type("P", (), {"value": p})() for p in (synth.get("phases") or [])],
        overall_status=synth.get("status", "ongoing"),
        start_date=_parse(synth.get("start_date")) or decision_date,
        primary_completion_date=_parse(synth.get("completion_date")),
        completion_date=_parse(synth.get("completion_date")),
        enrollment=type("E", (), {"count": synth.get("enrollment")})()
                   if synth.get("enrollment") else None,
        conditions=synth.get("conditions") or [],
        arms=[],
        primary_outcomes=[],
        eligibility_criteria=None,
        sponsor=None,
    )


def _make_rollout_data(data, drug_slug: str, predicted_history, rollout_start_date: date):
    """Clone ProgramData and:
    1. Mask sponsor_trials starting on/after rollout_start (set _ar_masked=True)
    2. Inject synthetic NormalizedTrial-shaped objects from predicted history.
    """
    cloned = deepcopy(data)

    # Mask real rollout-period trials so the L3 tools don't surface them
    masked_ids = set()
    for nct_id, trial in list(cloned.sponsor_trials.items()):
        if trial.start_date and trial.start_date >= rollout_start_date:
            masked_ids.add(nct_id)
            del cloned.sponsor_trials[nct_id]

    # Inject predicted trials as ongoing synthetic trials
    for window_idx, trial_idx, pred in predicted_history:
        synth = predicted_trial_to_state_entry(
            pred, drug_slug, window_idx, trial_idx, rollout_start_date
        )
        cloned.sponsor_trials[synth["nct_id"]] = _trial_dict_to_normalized(
            synth, rollout_start_date
        )
    return cloned, masked_ids


def get_test_pairs(drug: str):
    from trial_data.eval.decision_evaluator import (
        load_program_data, build_temporal_episodes,
    )
    from trial_data.storage.layout import StorageLayout
    import re

    layout = StorageLayout()
    data = load_program_data(drug, layout)
    episodes = build_temporal_episodes(data, window_months=6, context_level=2)

    test_path = Path(f"data/finetuning/temporal_6_holdout_{drug}/test.jsonl")
    gt_by_date = {}
    for line in test_path.read_text().strip().split("\n"):
        d = json.loads(line)
        msgs = d.get("messages", [])
        user = next((m for m in msgs if m["role"] == "user"), None)
        assistant = next((m for m in msgs if m["role"] == "assistant"), None)
        if not user or not assistant: continue
        m = re.match(r"^It is (\d{4}-\d{2}-\d{2})\.", user["content"])
        if not m: continue
        try:
            gt = json.loads(assistant["content"])
        except json.JSONDecodeError:
            continue
        gt_by_date[m.group(1)] = gt.get("trials") or []

    pairs = []
    for ep in episodes:
        ds = str(ep.state.decision_date)
        if ds in gt_by_date:
            pairs.append((ep, gt_by_date[ds]))
    pairs.sort(key=lambda p: p[0].state.decision_date)
    return data, pairs, layout


def rollout_one(drug: str) -> list[dict]:
    from trial_data.eval.decision_evaluator import evaluate_episode_l3, _load_dotenv
    _load_dotenv()

    data, pairs, layout = get_test_pairs(drug)
    if not pairs:
        return []
    rollout_start = pairs[0][0].state.decision_date
    print(f"  {drug} × agent: {len(pairs)} windows, rollout from {rollout_start}", flush=True)

    predicted_history: list = []  # (window_idx, trial_idx, pred_trial_dict)
    rows = []
    for w_idx, (ep, gt_trials) in enumerate(pairs):
        # Build a mutated data clone for this window
        cloned_data, masked_ids = _make_rollout_data(
            data, drug, predicted_history, rollout_start,
        )

        # Run agent on this episode using the cloned data — note we pass
        # a flag bypass to skip cache so AR rollouts don't pull from
        # static-eval cache (state hash differs anyway because of mutated data).
        try:
            # bypass_cache so each window gets a fresh agent run against the
            # mutated rollout data (cache key only hashes episode.state, which
            # doesn't reflect our data mutations).
            pred, _ = evaluate_episode_l3(
                ep, MODEL, cloned_data, layout, bypass_cache=True,
            )
            pred_trials = pred.predicted_trials or []
        except Exception as e:
            print(f"    window {w_idx}: agent failed {e}", flush=True)
            pred_trials = []

        rows.append({
            "drug": drug,
            "method": f"{MODEL}_agent_AR",
            "window_idx": w_idx,
            "decision_date": str(ep.state.decision_date),
            "predicted": {"trials": pred_trials},
            "ground_truth": {"trials": gt_trials},
        })
        for ti, pt in enumerate(pred_trials):
            predicted_history.append((w_idx, ti, pt))

        print(f"    w{w_idx} {ep.state.decision_date}: pred {len(pred_trials)} trials, "
              f"history now {len(predicted_history)} predicted trials", flush=True)

    return rows


def main() -> None:
    drugs_filter = os.environ.get("DRUGS", "").strip()
    selected = [d for d in DRUGS if not drugs_filter or d in drugs_filter.split(",")]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for drug in selected:
        out_path = RESULTS_DIR / f"gpt5-agent__{drug}__rollout.jsonl"
        if out_path.exists() and os.environ.get("RESUME", "0") == "1":
            print(f"  SKIP {drug}: exists")
            continue
        rows = rollout_one(drug)
        out_path.write_text("\n".join(json.dumps(r) for r in rows))
        print(f"  → {out_path} ({len(rows)} windows)", flush=True)


if __name__ == "__main__":
    main()

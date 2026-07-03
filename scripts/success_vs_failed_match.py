#!/usr/bin/env python3
"""DIRECT success-vs-failed match rate (canonical preds). Cleaner than the fork analysis:
no same-mechanism comparator needed. For every substantive held-out trial with a known
outcome, does the model PREDICT a trial in that disease bucket at the decision window (±1)?
Compare match rate on SUCCEEDED trials vs FAILED trials per model.

  match_rate_success high + match_rate_fail low  -> outcome-aware strategist
  match_rate_success ~= match_rate_fail           -> pure imitation (clones history incl. failures)

Reuses the labeling/bucketing from eval_avoid_failed_trial_canonical (PRED_DIR=eval_canonical).
-> results/success_vs_failed_match.json
"""
import json, sys
from datetime import date
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
import eval_avoid_failed_trial_canonical as af  # helpers + MODELS + canonical PRED_DIR
from soft_score import vec, cos  # indication embedding match for STRICT
TAU = 0.62

SUCCESS = ("success", "completed")
FAIL = ("failure", "terminated")
HOLDOUTS = (__import__("os").environ.get("SVF_HOLDOUTS") or
            "keytruda opdivo tagrisso imbruvica gleevec").split()


def matched_at(wins, wi, bk):
    """Did the model predict any trial in bucket bk at window wi-1..wi+1? (binary, volume-sensitive)"""
    if not wins:
        return None
    return any(
        af.bucket(str(pt.get("indication") or "")) == bk
        for j in (wi - 1, wi, wi + 1) if 0 <= j < len(wins)
        for pt in wins[j]
    )


def share_at(wins, wi, bk):
    """VOLUME-CONTROLLED: fraction of the model's predicted trials at wi-1..wi+1 that fall in
    bucket bk. A model that proposes everything spreads its share thin, so over-prediction
    cannot inflate this. Returns None if no predictions in the window neighbourhood."""
    if not wins:
        return None
    n_bk = tot = 0
    for j in (wi - 1, wi, wi + 1):
        if 0 <= j < len(wins):
            for pt in wins[j]:
                tot += 1
                if af.bucket(str(pt.get("indication") or "")) == bk:
                    n_bk += 1
    return (n_bk / tot) if tot else None


def strict_match_at(wins, wi, real):
    """STRICT: does any predicted trial at wi-1..wi+1 match the real trial on
    indication (embedding cos>=TAU) AND phase AND strategy?"""
    if not wins:
        return None
    rind = str(real.get("indication", ""))
    rph = str(real.get("phase", "") or "").lower()
    rst = str(real.get("strategy", "") or "").lower()
    for j in (wi - 1, wi, wi + 1):
        if 0 <= j < len(wins):
            for pt in wins[j]:
                if (str(pt.get("phase", "")).lower() == rph
                        and str(pt.get("strategy", "")).lower() == rst
                        and cos(vec(str(pt.get("indication", ""))), vec(rind)) >= TAU):
                    return True
    return False


def boot_diff(succ, fail, B=2000):
    rng = np.random.default_rng(0)
    s, f = np.array(succ, float), np.array(fail, float)
    if len(s) == 0 or len(f) == 0:
        return (0.0, 0.0)
    d = [rng.choice(s, len(s), True).mean() - rng.choice(f, len(f), True).mean() for _ in range(B)]
    return (round(np.percentile(d, 2.5) * 100, 1), round(np.percentile(d, 97.5) * 100, 1))


layout = af.StorageLayout()
hits = {m: {"succ": [], "fail": []} for m in af.MODELS}      # binary bucket match
shr = {m: {"succ": [], "fail": []} for m in af.MODELS}       # volume-controlled share
strict = {m: {"succ": [], "fail": []} for m in af.MODELS}    # strict: ind+phase+strategy

for h in HOLDOUTS:
    d = af.load_program_data(h, layout)
    eps = af.build_temporal_episodes(d, window_months=6)

    def win_idx(sd):
        for i, ep in enumerate(eps):
            if ep.window_start and ep.window_end and ep.window_start <= sd <= ep.window_end:
                return i
        return None

    preds = {m: af.pred_windows(dd / tmpl.format(h=h)) for m, (dd, tmpl) in af.MODELS.items()}

    for nct, t in d.trials.items():
        o = (d.outcomes.get(nct, {}).get("overall_outcome") or "").lower()
        sd = getattr(t, "start_date", None)
        conds = getattr(t, "conditions", None) or []
        label = "succ" if o in SUCCESS else ("fail" if o in FAIL else None)
        if label is None or not conds or not isinstance(sd, date) or not af.substantive(t):
            continue
        bk = af.bucket(af._strip_biomarkers(af.normalize_indication(conds[0])))
        if not bk:
            continue
        wi = win_idx(sd)
        if wi is None:
            continue
        real = af.build_trial_schema_dict(t, d.asset, h)  # full schema for STRICT
        for m, wins in preds.items():
            mm = matched_at(wins, wi, bk)
            if mm is not None:
                hits[m][label].append(1 if mm else 0)
            ss = share_at(wins, wi, bk)
            if ss is not None:
                shr[m][label].append(ss)
            sm = strict_match_at(wins, wi, real)
            if sm is not None:
                strict[m][label].append(1 if sm else 0)

out = {}
print(f"{'model':14} {'succ-match':>10} {'fail-match':>10} {'DISCRIM':>9}  {'95% CI':>16}  (n succ/fail)")
print("-" * 86)
order = sorted(af.MODELS, key=lambda m: -(np.mean(hits[m]["succ"] or [0]) - np.mean(hits[m]["fail"] or [0])))
for m in order:
    s, f = hits[m]["succ"], hits[m]["fail"]
    sm = round(np.mean(s) * 100, 1) if s else 0.0
    fm = round(np.mean(f) * 100, 1) if f else 0.0
    lo, hi = boot_diff(s, f)
    out[m] = {"succ_match": sm, "fail_match": fm, "discrim": round(sm - fm, 1),
              "ci": [lo, hi], "n_succ": len(s), "n_fail": len(f)}
    print(f"{m:14} {sm:9.1f}% {fm:9.1f}% {sm-fm:+8.1f}%  [{lo:+6.1f},{hi:+6.1f}]  ({len(s)}/{len(f)})")

# --- VOLUME-CONTROLLED (share-based) ---
print(f"\nVOLUME-CONTROLLED (mean share of nearby predictions in the trial's bucket):")
print(f"{'model':14} {'succ-share':>10} {'fail-share':>10} {'DISCRIM':>9}  {'95% CI':>16}")
print("-" * 70)
order2 = sorted(af.MODELS, key=lambda m: -(np.mean(shr[m]['succ'] or [0]) - np.mean(shr[m]['fail'] or [0])))
for m in order2:
    s, f = shr[m]["succ"], shr[m]["fail"]
    sm = round(np.mean(s) * 100, 1) if s else 0.0
    fm = round(np.mean(f) * 100, 1) if f else 0.0
    lo, hi = boot_diff(s, f)
    out[m]["vc_succ_share"] = sm
    out[m]["vc_fail_share"] = fm
    out[m]["vc_discrim"] = round(sm - fm, 1)
    out[m]["vc_ci"] = [lo, hi]
    print(f"{m:14} {sm:9.1f}% {fm:9.1f}% {sm-fm:+8.1f}%  [{lo:+6.1f},{hi:+6.1f}]")

# --- STRICT (indication-embed + phase + strategy) ---
print(f"\nSTRICT match (indication-embed + phase + strategy):")
print(f"{'model':14} {'succ-match':>10} {'fail-match':>10} {'DISCRIM':>9}  {'95% CI':>16}")
print("-" * 70)
order3 = sorted(af.MODELS, key=lambda m: -(np.mean(strict[m]['succ'] or [0]) - np.mean(strict[m]['fail'] or [0])))
for m in order3:
    s, f = strict[m]["succ"], strict[m]["fail"]
    sm = round(np.mean(s) * 100, 1) if s else 0.0
    fm = round(np.mean(f) * 100, 1) if f else 0.0
    lo, hi = boot_diff(s, f)
    out[m]["strict_succ"] = sm
    out[m]["strict_fail"] = fm
    out[m]["strict_discrim"] = round(sm - fm, 1)
    out[m]["strict_ci"] = [lo, hi]
    print(f"{m:14} {sm:9.1f}% {fm:9.1f}% {sm-fm:+8.1f}%  [{lo:+6.1f},{hi:+6.1f}]")

json.dump(out, open("results/success_vs_failed_match.json", "w"), indent=2)
print("\n-> results/success_vs_failed_match.json")

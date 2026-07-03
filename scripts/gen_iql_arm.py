#!/usr/bin/env python3
"""Generate PT-IQL enriched training splits: per-trial IQL *advantages* (A=Q-V) -> window weights.
Reuses the per-trial value model (trial_value_model.build_trial_transitions + offline_rl.IQLModel).
BIO_ENRICH=1 enriches prompts+targets like the other arms. Output: temporal_6_bioiql_holdout_<split>."""
import json, os, sys
from pathlib import Path
os.environ.setdefault("BIO_ENRICH", "1")
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trial_value_model import build_trial_transitions
from trial_data.eval.offline_rl import IQLModel, IQLConfig
from trial_data.eval.finetune import build_all_episodes, split_episodes, export_jsonl
from gen_reward_arm import split_config, TARGET_MEAN, SPREAD, SINGLE, SPONSOR_HOLDOUTS, MODE
from trial_data.storage.layout import StorageLayout

def window_weights(train_slugs, layout):
    trans, _ = build_trial_transitions(train_slugs, layout)
    if not trans: return {}
    model = IQLModel(IQLConfig(gamma=0.95, expectile=0.7, beta=0.5))
    model.fit(trans)
    adv = np.asarray(model.advantages(trans))
    # aggregate per-trial advantages -> window (episode_id before '#')
    by_win = {}
    for t, a in zip(trans, adv):
        w = t.episode_id.split("#")[0]
        by_win.setdefault(w, []).append(float(a))
    raw = {w: sum(v)/len(v) for w, v in by_win.items()}
    vals = list(raw.values()); mu = sum(vals)/len(vals)
    sd = (sum((v-mu)**2 for v in vals)/len(vals))**0.5 or 1.0
    return {w: max(0.1, min(3.0, TARGET_MEAN + SPREAD*(r-mu)/sd)) for w, r in raw.items()}

def main():
    layout = StorageLayout()
    slugs = sorted(d for d in os.listdir("assets") if (Path("assets")/d).is_dir())
    splits = SINGLE + list(SPONSOR_HOLDOUTS) + ["temporal_split"]
    episodes = build_all_episodes(slugs, layout, mode=MODE, context_level=2)
    for split in splits:
        sp = split_episodes(episodes, split_config(split, slugs))
        weights = window_weights(sp.train_slugs, layout)
        out = Path(f"data/finetuning/temporal_6_bioiql_holdout_{split}")
        out.mkdir(parents=True, exist_ok=True)
        nt = export_jsonl(sp.train, out/"train.jsonl", context_level=2, reward_weights=weights)
        ne = export_jsonl(sp.test, out/"test.jsonl", context_level=2)
        wv = [weights[e.episode_id] for e in sp.train if e.episode_id in weights]
        print(f"[{split}] bi700iql: train={nt} ({len(wv)} wt, mean_w={sum(wv)/len(wv):.2f}) test={ne}")
    print("PT_IQL_GEN_DONE")

if __name__ == "__main__":
    main()

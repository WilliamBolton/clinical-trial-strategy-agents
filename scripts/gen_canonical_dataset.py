#!/usr/bin/env python3
"""Generate the fine-tuning dataset (all four arms from one consistent episode build).

All four arms are generated from ONE fresh, internally-consistent episode build, so every arm
shares the same windows per holdout (no cross-arm drift) and one BIO_ENRICH state (no
enriched/standard mixing). Reuses the proven generators (no reimplementation of reward/IQL math):
  BC    (len16k) : unweighted SFT export
  RW-BC (biospec): gen_reward_arm.build_weights(reward="spec_rev")
  LR-BC (biolearn): gen_reward_arm.build_weights(reward="learned")
  IQL   (bioiql) : gen_iql_arm.window_weights  (per-trial IQL advantages -> window weights)

Output goes to a NEW location (never touches data/finetuning/):
  FT_OUT_BASE (default data/finetuning_canonical_enriched)  with BIO_ENRICH (default 1).
Each split dir gets a split_config.json with full provenance; a top-level MANIFEST.json records
the whole run. ABORTS if any holdout yields an empty test set (guards the astrazeneca/checkpoint
multi-drug-holdout bug) or if the four arms disagree on test-window count for a holdout.

Run ONE holdout for validation:   HOLDOUTS=keytruda,astrazeneca uv run python scripts/gen_canonical_dataset.py
Run everything:                                              uv run python scripts/gen_canonical_dataset.py
"""
import json, os, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

# BIO_ENRICH must be set BEFORE importing decision_evaluator (it reads the flag at import time).
BIO_ENRICH = os.environ.get("BIO_ENRICH", "1")
os.environ["BIO_ENRICH"] = BIO_ENRICH
ENRICHED = BIO_ENRICH not in ("", "0", "false", "False")
OUT_BASE = Path(os.environ.get(
    "FT_OUT_BASE",
    "data/finetuning_canonical_enriched" if ENRICHED else "data/finetuning_canonical_standard"))

sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from trial_data.storage.layout import StorageLayout
from trial_data.eval.finetune import build_all_episodes, split_episodes, export_jsonl
from gen_reward_arm import split_config, build_weights, SINGLE, SPONSOR_HOLDOUTS, MODE
from gen_iql_arm import window_weights

# arm -> (output tag for the split dir, callable producing {window_id: weight} or None for unweighted)
ARMS = {
    "BC":    ("len16k",   None),
    "RW-BC": ("biospec",  lambda slugs, layout: build_weights(slugs, layout, "spec_rev")),
    "LR-BC": ("biolearn", lambda slugs, layout: build_weights(slugs, layout, "learned")),
    "IQL":   ("bioiql",   lambda slugs, layout: window_weights(slugs, layout)),
}
ALL_HOLDOUTS = SINGLE + list(SPONSOR_HOLDOUTS) + ["temporal_split"]
HOLDOUTS = [h for h in (os.environ.get("HOLDOUTS", "").split(",")) if h] or ALL_HOLDOUTS


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    commit = git_commit(); stamp = datetime.now(timezone.utc).isoformat()
    print(f"CANONICAL DATASET GEN | BIO_ENRICH={BIO_ENRICH} ({'enriched' if ENRICHED else 'standard'})")
    print(f"  out_base={OUT_BASE} | commit={commit[:10]} | holdouts={HOLDOUTS}")
    OUT_BASE.mkdir(parents=True, exist_ok=True)

    layout = StorageLayout()
    slugs = sorted(d for d in os.listdir("assets") if (Path("assets") / d).is_dir())
    print(f"  building episodes over {len(slugs)} slugs (BIO_ENRICH={BIO_ENRICH})...")
    episodes = build_all_episodes(slugs, layout, mode=MODE, context_level=2)

    manifest = {"bio_enrich": BIO_ENRICH, "enriched": ENRICHED, "out_base": str(OUT_BASE),
                "git_commit": commit, "generated_utc": stamp, "n_slugs": len(slugs),
                "sponsor_holdouts": SPONSOR_HOLDOUTS, "single_holdouts": SINGLE, "splits": {}}

    for split in HOLDOUTS:
        sp = split_episodes(episodes, split_config(split, slugs))
        n_test_episodes = len(sp.test)
        # GUARD: empty test set => bad holdout config (the astrazeneca/checkpoint=0 bug). Abort.
        if n_test_episodes == 0:
            sys.exit(f"FATAL: holdout '{split}' produced 0 test episodes — bad split config. Aborting "
                     f"(no partial/garbage data written).")
        per_arm = {}
        test_counts = set()
        for arm, (tag, wfn) in ARMS.items():
            weights = wfn(sp.train_slugs, layout) if wfn else None
            out_dir = OUT_BASE / f"temporal_6_{tag}_holdout_{split}"
            out_dir.mkdir(parents=True, exist_ok=True)
            n_train = export_jsonl(sp.train, out_dir / "train.jsonl", context_level=2, reward_weights=weights)
            n_test = export_jsonl(sp.test, out_dir / "test.jsonl", context_level=2)
            test_counts.add(n_test)
            n_wt = sum(1 for ep in sp.train if weights and ep.episode_id in weights)
            wvals = [weights[ep.episode_id] for ep in sp.train if weights and ep.episode_id in weights]
            cfg = {"split": split, "arm": arm, "tag": tag,
                   "reward": {"BC": None, "RW-BC": "spec_rev", "LR-BC": "learned", "IQL": "iql_advantage"}[arm],
                   "bio_enrich": BIO_ENRICH, "git_commit": commit, "generated_utc": stamp,
                   "train": n_train, "test": n_test, "train_windows_weighted": n_wt,
                   "weight_mean": round(sum(wvals) / len(wvals), 3) if wvals else None}
            (out_dir / "split_config.json").write_text(json.dumps(cfg, indent=2))
            per_arm[arm] = {"tag": tag, "train": n_train, "test": n_test, "weight_mean": cfg["weight_mean"]}
            print(f"  [{split:13}] {arm:6}({tag:8}) train={n_train:4} test={n_test:4} "
                  f"wt_mean={cfg['weight_mean']}")
        # GUARD: all arms must share the same test-window count for a holdout (internal consistency).
        if len(test_counts) != 1:
            sys.exit(f"FATAL: holdout '{split}' arms disagree on test count {test_counts}. Aborting.")
        manifest["splits"][split] = {"test_windows": test_counts.pop(), "arms": per_arm}

    (OUT_BASE / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nWROTE {OUT_BASE}/MANIFEST.json  ({len(manifest['splits'])} holdouts x {len(ARMS)} arms)")
    print("CANONICAL_GEN_DONE")


if __name__ == "__main__":
    main()

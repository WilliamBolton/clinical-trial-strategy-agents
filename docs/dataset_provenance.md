# Dataset provenance

The train/test splits in `dataset/` (and on HuggingFace) are **decision episodes** built from the
structured, public-source data layer by `scripts/gen_canonical_dataset.py`. One episode build produces
all four training objectives for a holdout: they share the same six-month decision windows and the same
date-gated state, and differ only in a per-row `reward_weight_*` column.

## Episodes

Each example is one **six-month decision window** for one drug program:

- **Input (`messages` user turn)** — the program's date-gated state at the start of the window: trials
  to date, approvals, the competitor landscape, CMS Part-D spend, SEER incidence / 5-yr survival, and
  SEC revenue. Every field is evaluated *as-of* the window start, with no leakage from later events.
- **Target (`messages` assistant turn)** — the portfolio of trials the sponsor actually launched in
  that window, as 14 structured fields per trial.

State is constructed with `BIO_ENRICH=1` (indication strings normalized against eligibility text).

## Objectives (arms)

All four arms share **identical `messages`**; they differ only in the per-row training weight. `test.jsonl`
is `messages` only and is identical across a holdout's objectives.

| Objective | Weight column | Weighting |
|---|---|---|
| BC    | *(none)*              | unweighted behavioral cloning |
| RW-BC | `reward_weight_rw_bc` | per-trial specified reward `2·approval − failure + log(1+revenue)` |
| LR-BC | `reward_weight_lr_bc` | learned reward (regression onto the specified reward) |
| IQL   | `reward_weight_iql`   | per-trial IQL advantage weights (γ=0.95, expectile τ=0.7, β=0.5) |

## Holdouts

Eight configs, one per generalization axis:

| Config | Type | Held out | Test windows |
|---|---|---|---|
| tagrisso | single-drug | that program | 25 |
| gleevec | single-drug | that program | 35 |
| imbruvica | single-drug | that program | 19 |
| keytruda | single-drug | that program | 26 |
| opdivo | single-drug | that program | 31 |
| astrazeneca | sponsor | all AstraZeneca programs (tagrisso / lynparza / imfinzi / calquence) | 96 |
| checkpoint | drug-class | PD-1 / PD-L1 inhibitors (keytruda / opdivo / yervoy / tecentriq / imfinzi / bavencio) | 155 |
| temporal_split | temporal | all windows on/after 2024-09-01 | 45 |

## Sources & scale

881 decision episodes across 45 drug programs, assembled from **31,737 raw public fetches** (trial
registries, FDA/EMA reviews, SEC filings, CMS Part-D utilization, SEER epidemiology, literature),
yielding **1,959 launch actions** (≈27k structured field-values). `docs/data_collection.md` documents
the collection pipeline. Only derived, public-source structured fields are shipped; raw publisher full
text is not redistributed.

## Regenerate

```bash
# all holdouts
BIO_ENRICH=1 uv run python scripts/gen_canonical_dataset.py
# a subset, for a quick check
HOLDOUTS=keytruda,astrazeneca BIO_ENRICH=1 uv run python scripts/gen_canonical_dataset.py
```

The generator builds the windows once per holdout and exports one split per objective, with validation
gates that abort on an empty test set or a per-holdout arm-count mismatch. Each split writes a
`split_config.json` (split, arm, reward, train/test counts); rebuilding from the HuggingFace
`source_layer/` reproduces the splits (see the dataset card).

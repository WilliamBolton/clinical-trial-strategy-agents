# Learning Clinical-Trial Strategy: Offline Policy Training for Decision Agents

Code and dataset for our ICML 2026 workshop paper on offline policy learning for clinical-trial
strategy, accepted at two workshops:

- **GenBio** — ICML 2026 Workshop on Generative and Agentic AI for Biology, as
  *"Learning Clinical-Trial Strategy: Offline Policy Training for Decision Agents"*.
- **Offline2Online** — ICML 2026 Workshop on Decision-Making from Offline Datasets to Online
  Adaptation, as *"Offline Policy Learning for Clinical-Trial Strategy"*.

We frame oncology clinical development as an **offline decision-making** problem: given the
date-gated state of a drug program, predict the next six-month portfolio of trials to launch.
We compare four offline objectives — behavioral cloning (BC), reward-weighted BC (RW-BC),
learned-reward BC (LR-BC), and value-based implicit Q-learning (IQL) — against four frontier
LLM agents on a shared retrieval scaffold, across held-out drug / sponsor / drug-class / temporal splits.

- 🤗 **Dataset:** [WillBolton/oncology-trial-strategy](https://huggingface.co/datasets/WillBolton/oncology-trial-strategy) — the 881-episode temporal dataset (train/test splits).
- 📊 **Headline:** on the contamination-clean post-Aug-2025 subset, RW-BC reaches **46.2% Indication F1 / 14.2% Strict F1** vs 25.0% / 2.1% for the strongest tool agent.

> **License: CC BY-NC 4.0** (non-commercial) — code and dataset. See `LICENSE`.

---

## What's in this repo

```
src/trial_data/         # Python package: episode construction, state prompts, reward/IQL, scoring
scripts/                # pipeline (dataset-gen, train, eval, score, figures) + paper analyses
scripts/autoregressive/ # autoregressive / online / agent rollouts
dataset/                # the 8 holdout train/test splits (881 episodes; ~70 MB) — ready to train
assets/                 # 45 drug-program config files (names, synonyms, sponsor, regulatory keys)
docs/                   # dataset provenance + data-collection notes
tests/                  # pytest suite
```

The **train-ready splits are included** in `dataset/` (8 holdouts; each `train.jsonl` carries the
`messages` plus a `reward_weight_*` column per objective — BC is unweighted). The same splits, plus
an 822 MB structured **source layer** for rebuilding them, are mirrored on HuggingFace.
Predictions / `results/*.json` / figures / trained adapters are **not** committed — they're
reproducible from `dataset/` + code. The raw source corpus is not included (mixes non-redistributable
publisher content; only derived, public-source fields ship).

## Install

```bash
uv sync --extra analysis          # scoring / figures + dataset tooling (CPU)
```

Scoring uses OpenAI `text-embedding-3-small` for the indication matcher (τ=0.62), so set
`OPENAI_API_KEY` before running the scorers/figures. Training (`scripts/finetune_temporal.sh`) and
vLLM-based eval additionally need a GPU with `peft`, `trl`, and `vllm` installed.

## Reproduce

1. **Dataset** — use the in-repo `dataset/` splits directly, or load from HuggingFace:
   ```python
   from datasets import load_dataset
   ds = load_dataset("WillBolton/oncology-trial-strategy", "keytruda")   # per-holdout config
   ```
   To **rebuild from source**: download the 822 MB `source_layer/` from the HF dataset, place it at
   `data/derived/`, then `BIO_ENRICH=1 uv run python scripts/gen_canonical_dataset.py` (no raw corpus
   needed — `load_program_data` reads only the structured derived layer).
2. **Train** — `scripts/finetune_temporal.sh` (QLoRA r=64/α=128, 8 epochs, lr 3e-4, seed 42;
   one adapter per holdout × objective; single H100, ~13–30 min each).
3. **Static eval** — `scripts/eval_with_vllm.py` (vLLM); rollouts via `scripts/autoregressive/*`
   and `scripts/eval_hybrid.py` → writes predictions to `data/derived/…`.
4. **Score** — `scripts/all_metrics_canonical.py` (Table 1 + CIs), `persplit_canonical.py`,
   `score_ar_canonical_canon.py`, `success_vs_failed_match.py`, `design_conditional_canon.py`,
   `pdl1_case_study_canonical.py`, `eval_avoid_failed_trial_canonical.py`,
   `eval_counterfactual_strategy_canonical.py` → writes `results/*.json`.
5. **Figures** — `scripts/make_headline_canonical.py`, `make_appendix_figs_canonical.py`,
   `make_persplit_fig_canonical.py`, `make_ar_figures_canon.py`.

## Objective ↔ reward weighting

The four objectives share the same episodes; they differ only in how training examples are weighted
(a `reward_weight` per row):

| Objective | Weighting |
|---|---|
| BC     | unweighted behavioral cloning |
| RW-BC  | per-trial specified reward `2·approval − failure + log(1+revenue)` |
| LR-BC  | learned reward (regression onto the specified reward) |
| IQL    | per-trial IQL advantage weights (γ=0.95, expectile τ=0.7, β=0.5) |

Holdouts: `tagrisso, gleevec, imbruvica, keytruda, opdivo` (single-drug), `astrazeneca` (sponsor),
`checkpoint` (drug-class), `temporal_split` (post-Sep-2024 cutoff).

## Dataset provenance

881 decision episodes across 45 programs, assembled from **31,737 raw public fetches** (trial
registries, FDA/EMA reviews, SEC filings, CMS Part-D utilization, SEER epidemiology, literature),
yielding **1,959 launch actions** (≈27k structured field-values). See `docs/dataset_provenance.md`
and `docs/data_collection.md`.

## Citation

```bibtex
@inproceedings{bolton2026genbio,
  title={Learning Clinical-Trial Strategy: Offline Policy Training for Decision Agents},
  author={Bolton, William and Torr, Philip},
  booktitle={ICML 2026 Workshop on Generative and Agentic AI for Biology (GenBio)},
  year={2026}
}

@inproceedings{bolton2026offline,
  title={Offline Policy Learning for Clinical-Trial Strategy},
  author={Bolton, William and Torr, Philip},
  booktitle={ICML 2026 Workshop on Decision-Making from Offline Datasets to Online Adaptation},
  year={2026}
}
```

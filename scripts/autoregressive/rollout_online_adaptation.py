#!/usr/bin/env python3
"""In-context ONLINE-ADAPTATION probe (Task 6 / conference_prep_todo 2D).

TEST-TIME protocol, orthogonal to the offline IQL/AWR training method: take an
ALREADY-trained adapter and measure how much it adapts when the ground-truth
history of earlier windows is revealed in the prompt — with NO weight updates
(in-context / GPICL-flavoured).

CRITICAL DISTINCTION from rollout_vllm.py: the autoregressive rollout feeds the
model's OWN predictions forward (compounding error). This probe instead reveals
the real (state, action, outcome) of each PAST window as it walks t=1..T, so we
measure ADAPTATION, not error accumulation. Two arms, same adapter:
  - adapt    : window t prompt + revealed history {(s_i,a_i,outcome_i): i<t}
  - baseline : window t prompt only (== the static eval; no revealed history)

Held-out drug with many windows (default tagrisso). Start from a trained adapter
(rl/irl/sft). Deliverable = adaptation curve data (per-step IndF1 / Strict F1)
as CSV; figures are Phase 5, not here.

Two modes:
  ROLLOUT (needs H100 + vLLM; GATED — do not launch without an explicit go):
      uv run python scripts/autoregressive/rollout_online_adaptation.py \
          --drug tagrisso --method rl
  SCORE (CPU, no GPU; produces the CSV from rollout outputs):
      uv run python scripts/autoregressive/rollout_online_adaptation.py --score

Outputs (data/derived/eval_online_adaptation/):
  {arm}__{drug}__{method}__rollout.jsonl   # one row per window, both arms
  adaptation_curve.csv                     # the deliverable
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "autoregressive"))

RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", "data/derived/eval_online_adaptation"))
ADAPTERS_BASE = Path(os.environ.get("ADAPTERS_BASE", "models/finetuned/qwen_qwen2.5-7b-instruct"))
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
_os = os
if _os.environ.get("ENRICHED") == "1":
    ADAPTER_TEMPLATES = {
        "sft":    "temporal_6_len16k_holdout_{drug}",
        "rw-bc":  "temporal_6_biospec_holdout_{drug}",
        "lr-bc":  "temporal_6_biolearn_holdout_{drug}",
        "pt-iql": "temporal_6_bioiql_holdout_{drug}",
    }
else:
    ADAPTER_TEMPLATES = {
        "sft": "temporal_6_holdout_{drug}",
        "rl": "temporal_6_rl_holdout_{drug}",
        "irl": "temporal_6_irl_holdout_{drug}",
    }


# ----------------------------------------------------------------------------
# ROLLOUT (GPU / vLLM)
# ----------------------------------------------------------------------------
def run_rollout(drug: str, method: str, max_windows: int | None) -> None:
    from rollout_vllm import PORTFOLIO_SCHEMA, get_test_episodes
    from state_surgery import append_revealed_history, build_revealed_history_block
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import GuidedDecodingParams

    from trial_data.eval.decision_evaluator import build_temporal_prompt, load_program_data
    from trial_data.storage.layout import StorageLayout

    layout = StorageLayout()
    outcomes = load_program_data(drug, layout).outcomes
    pairs = get_test_episodes(drug)
    if max_windows:
        pairs = pairs[:max_windows]
    if not pairs:
        print(f"  No test episodes for {drug}")
        return
    print(f"  {drug} × {method}: {len(pairs)} windows")

    adapter_path = None
    lora_req = None
    if method != "base":
        adapter_path = str(ADAPTERS_BASE / ADAPTER_TEMPLATES[method].format(drug=drug) / "adapter")
        if not Path(adapter_path).exists():
            print(f"  SKIP: no adapter at {adapter_path}")
            return

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    llm = LLM(
        model=BASE_MODEL, dtype="bfloat16", enable_lora=method != "base",
        max_lora_rank=64, max_loras=1, max_cpu_loras=4,
        gpu_memory_utilization=0.85, max_model_len=16384,
    )
    if adapter_path:
        lora_req = LoRARequest(lora_name=f"adapt_{drug}", lora_int_id=1, lora_path=adapter_path)
    sp = SamplingParams(
        temperature=0.0, max_tokens=2048,
        guided_decoding=GuidedDecodingParams(json=PORTFOLIO_SCHEMA),
    )

    def generate(msgs: list[dict]) -> dict:
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        outputs = (
            llm.generate([prompt], sp, lora_request=lora_req)
            if lora_req else llm.generate([prompt], sp)
        )
        raw = outputs[0].outputs[0].text
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"trials": []}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    adapt_rows, base_rows = [], []
    for w_idx, (ep, gt_trials) in enumerate(pairs):
        base_msgs = build_temporal_prompt(ep, context_level=2)
        # adapt arm: reveal ground-truth history of earlier walked windows.
        revealed = build_revealed_history_block([pairs[j][0] for j in range(w_idx)], outcomes)
        adapt_msgs = append_revealed_history(base_msgs, revealed)

        common = {
            "drug": drug, "window_idx": w_idx,
            "decision_date": str(ep.state.decision_date),
            "n_revealed": w_idx, "ground_truth": {"trials": gt_trials},
        }
        adapt_rows.append({**common, "method": "adapt", "predicted": generate(adapt_msgs)})
        base_rows.append({**common, "method": "baseline", "predicted": generate(base_msgs)})

    for arm, rows in [("adapt", adapt_rows), ("baseline", base_rows)]:
        out = RESULTS_DIR / f"{arm}__{drug}__{method}__rollout.jsonl"
        out.write_text("\n".join(json.dumps(r) for r in rows))
        print(f"  → {out} ({len(rows)} windows)")


# ----------------------------------------------------------------------------
# SCORE (CPU) — emit the adaptation-curve CSV
# ----------------------------------------------------------------------------
def run_score() -> None:
    from aggregate_baselines import score_prediction_multi

    rows: list[dict] = []
    for path in sorted(RESULTS_DIR.glob("*__rollout.jsonl")):
        for line in path.read_text().strip().split("\n"):
            if not line:
                continue
            r = json.loads(line)
            pred = r.get("predicted") or {"trials": []}
            gt = r.get("ground_truth") or {"trials": []}
            if "trials" not in pred:
                pred = {"trials": []}
            m = score_prediction_multi(pred, gt)
            rows.append({
                "drug": r["drug"],
                "method": r.get("method", path.name.split("__")[0]),
                "window_idx": r["window_idx"],
                "n_revealed": r.get("n_revealed", r["window_idx"]),
                "decision_date": r.get("decision_date", ""),
                "indication_f1": round(m["dims"]["indication_binary"]["f1"], 4),
                "strict_f1": round(m["strict"]["f1"], 4),
                "soft_dim_score": round(m["soft_dim_score"], 4),
                "n_pred": m["n_pred"],
                "n_gt": m["n_gt"],
            })
    if not rows:
        print(f"No rollout files in {RESULTS_DIR}")
        return

    rows.sort(key=lambda x: (x["drug"], x["method"], x["window_idx"]))
    out = RESULTS_DIR / "adaptation_curve.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"→ {out} ({len(rows)} rows)")
    # Quick per-arm means so the adaptation gap is visible without plotting.
    by_arm: dict[str, list[float]] = {}
    for r in rows:
        by_arm.setdefault(r["method"], []).append(r["indication_f1"])
    for arm, vals in sorted(by_arm.items()):
        print(f"  {arm}: mean IndF1={sum(vals)/len(vals):.3f} over {len(vals)} windows")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drug", default="tagrisso")
    ap.add_argument("--method", default="rl", choices=["base", "sft", "rl", "irl", "rw-bc", "lr-bc", "pt-iql"])
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--score", action="store_true", help="CPU: score rollouts -> CSV (no GPU).")
    args = ap.parse_args()
    if args.score:
        run_score()
    else:
        run_rollout(args.drug, args.method, args.max_windows)


if __name__ == "__main__":
    main()

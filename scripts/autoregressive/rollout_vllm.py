#!/usr/bin/env python3
"""Run autoregressive rollouts with vLLM for Qwen variants.

For each held-out drug × method (sft/rl/irl/base), play out the full
chronological sequence of test windows. At each step:
  1. Mutate state: drop downstream signals; replace own-trial history with
     real-history-from-first-window + model's previous predictions.
  2. Render prompt via build_temporal_prompt.
  3. Generate with vLLM + JSON-schema constrained decoding.
  4. Save predicted trials; feed forward into next step's state.

Runs on H100 (needs CUDA + vLLM). Outputs:
  data/derived/eval_autoregressive/{method}__{drug}__rollout.jsonl
  with one row per window: {decision_date, predicted, ground_truth, window_idx}
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "autoregressive"))

from state_surgery import (  # noqa: E402
    make_autoregressive_state,
    chronologically_sort_episodes,
)

DRUGS = ["tagrisso", "gleevec", "imbruvica", "keytruda", "opdivo"]
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", "data/derived/eval_autoregressive"))
ADAPTERS_BASE = Path(os.environ.get("ADAPTERS_BASE", "models/finetuned/qwen_qwen2.5-7b-instruct"))
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# Methods: ('display_name', 'adapter_subdir' | None)
# ENRICHED=1 -> the per-trial enriched arms (RW-BC/LR-BC/PT-IQL/SFT) on enriched test prompts.
import os as _os
# DATA_BASE env points the GT test sets at canonical (or any) split dir.
_DATA_BASE = _os.environ.get("DATA_BASE", "data/finetuning")
if _os.environ.get("ENRICHED") == "1":
    METHODS = [
        ("base",   None),
        ("sft",    "temporal_6_len16k_holdout_{drug}"),
        ("rw-bc",  "temporal_6_biospec_holdout_{drug}"),
        ("lr-bc",  "temporal_6_biolearn_holdout_{drug}"),
        ("pt-iql", "temporal_6_bioiql_holdout_{drug}"),
    ]
    _TEST_TMPL = _DATA_BASE + "/temporal_6_biospec_holdout_{drug}/test.jsonl"
else:
    METHODS = [
        ("base", None),
        ("sft", "temporal_6_holdout_{drug}"),
        ("rl",  "temporal_6_rl_holdout_{drug}"),
        ("irl", "temporal_6_irl_holdout_{drug}"),
    ]
    _TEST_TMPL = _DATA_BASE + "/temporal_6_holdout_{drug}/test.jsonl"

PORTFOLIO_SCHEMA = {
    "type": "object",
    "properties": {
        "trials": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "indication": {"type": "string"},
                    "trial_description": {"type": "string"},
                    "phase": {"type": "string", "enum": ["Phase 1","Phase 2","Phase 3","Phase 4"]},
                    "strategy": {"type": "string", "enum": ["confirmatory","indication_expansion","combination","dose","geographic","rwe"]},
                    "study_type": {"type": "string", "enum": ["interventional","observational"]},
                    "allocation": {"type": "string", "enum": ["randomized","non_randomized","na"]},
                    "masking": {"type": "string", "enum": ["open_label","blinded"]},
                    "n_arms_bucket": {"type": "string", "enum": ["1","2","3+"]},
                    "enrollment_bucket": {"type": "string", "enum": ["small","mid","large"]},
                    "combo_partners": {"type":"array","items":{"type":"string"}},
                    "comparator": {"type":["string","null"]},
                    "region": {"type":"string","enum":["single_country","multi_regional"]},
                    "primary_endpoint_type": {"type":"string","enum":["ORR","PFS","OS","DLT","safety","other"]},
                    "secondary_endpoint_types": {"type":"array","items":{"type":"string"}},
                },
                "required": [
                    "indication","trial_description","phase","strategy","study_type",
                    "allocation","masking","n_arms_bucket","enrollment_bucket",
                    "combo_partners","comparator","region",
                    "primary_endpoint_type","secondary_endpoint_types",
                ],
            },
            "minItems": 1,
            "maxItems": 10,
        }
    },
    "required": ["trials"],
}


def get_test_episodes(drug: str):
    """Re-build the same episodes that the static eval used, in chronological order.

    Returns list of (episode, gt_trials_list) where gt_trials_list is the
    14-field portfolio from the test.jsonl assistant message (the canonical GT).
    """
    from trial_data.eval.decision_evaluator import (
        load_program_data, build_temporal_episodes,
    )
    from trial_data.storage.layout import StorageLayout

    layout = StorageLayout()
    data = load_program_data(drug, layout)
    episodes = build_temporal_episodes(data, window_months=6, context_level=2)

    test_path = Path(_TEST_TMPL.format(drug=drug))
    if not test_path.exists():
        raise FileNotFoundError(f"missing {test_path}")

    # Map decision_date → GT trials list from test.jsonl
    import re
    gt_by_date: dict[str, list[dict]] = {}
    for line in test_path.read_text().strip().split("\n"):
        d = json.loads(line)
        msgs = d.get("messages", [])
        user = next((m for m in msgs if m["role"] == "user"), None)
        assistant = next((m for m in msgs if m["role"] == "assistant"), None)
        if not user or not assistant:
            continue
        m = re.match(r"^It is (\d{4}-\d{2}-\d{2})\.", user["content"])
        if not m:
            continue
        try:
            gt = json.loads(assistant["content"])
        except json.JSONDecodeError:
            gt = {"trials": []}
        gt_by_date[m.group(1)] = gt.get("trials") or []

    pairs = []
    for ep in episodes:
        date_str = str(ep.state.decision_date)
        if date_str in gt_by_date:
            pairs.append((ep, gt_by_date[date_str]))
    pairs.sort(key=lambda p: p[0].state.decision_date)
    return pairs


def rollout_one(llm, drug: str, method_name: str, adapter_path: str | None,
                tokenizer, sampling_params) -> list[dict]:
    """Play out the full autoregressive sequence for one drug × method."""
    from vllm.lora.request import LoRARequest
    from trial_data.eval.decision_evaluator import build_temporal_prompt

    pairs = get_test_episodes(drug)
    if not pairs:
        print(f"  No test episodes for {drug}")
        return []
    print(f"  {drug} × {method_name}: {len(pairs)} windows")

    real_history = pairs[0][0].state  # first window's state = frozen real history
    predicted_history: list[tuple[int, list[dict]]] = []
    rows = []

    lora_req = None
    if adapter_path:
        lora_req = LoRARequest(
            lora_name=f"{method_name}_{drug}",
            lora_int_id=abs(hash(f"{method_name}_{drug}")) % 65535 + 1,
            lora_path=adapter_path,
        )

    for w_idx, (ep, gt_trials) in enumerate(pairs):
        ar_ep = make_autoregressive_state(
            base_episode=ep,
            real_history_state=real_history,
            predicted_history=predicted_history,
            drug_slug=drug,
        )
        msgs = build_temporal_prompt(ar_ep, context_level=2)
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        if lora_req is not None:
            outputs = llm.generate([prompt], sampling_params, lora_request=lora_req)
        else:
            outputs = llm.generate([prompt], sampling_params)

        raw = outputs[0].outputs[0].text
        try:
            pred = json.loads(raw)
        except json.JSONDecodeError:
            pred = {"trials": []}

        rows.append({
            "drug": drug,
            "method": method_name,
            "window_idx": w_idx,
            "decision_date": str(ep.state.decision_date),
            "predicted": pred,
            "ground_truth": {"trials": gt_trials},
            "raw_response": raw,
        })
        predicted_history.append((w_idx, pred.get("trials") or []))

    return rows


def main() -> None:
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams
    from transformers import AutoTokenizer

    drugs_filter = os.environ.get("DRUGS", "").strip()
    methods_filter = os.environ.get("METHODS", "").strip()
    selected_drugs = [d for d in DRUGS if not drugs_filter or d in drugs_filter.split(",")]
    selected_methods = [m for m in METHODS if not methods_filter or m[0] in methods_filter.split(",")]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    llm = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=64,
        max_loras=1,
        max_cpu_loras=4,
        gpu_memory_utilization=0.85,
        max_model_len=16384,
    )
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=2048,
        guided_decoding=GuidedDecodingParams(json=PORTFOLIO_SCHEMA),
    )

    print(f"Drugs:   {selected_drugs}")
    print(f"Methods: {[m[0] for m in selected_methods]}")
    for drug in selected_drugs:
        for method_name, adapter_template in selected_methods:
            adapter_path = None
            if adapter_template:
                adapter_path = str(ADAPTERS_BASE / adapter_template.format(drug=drug) / "adapter")
                if not Path(adapter_path).exists():
                    print(f"  SKIP {method_name} × {drug}: no adapter at {adapter_path}")
                    continue

            out_path = RESULTS_DIR / f"{method_name}__{drug}__rollout.jsonl"
            if out_path.exists() and os.environ.get("RESUME", "0") == "1":
                print(f"  SKIP {method_name} × {drug}: output exists ({out_path})")
                continue

            rows = rollout_one(llm, drug, method_name, adapter_path, tokenizer, sp)
            out_path.write_text("\n".join(json.dumps(r) for r in rows))
            print(f"  → {out_path} ({len(rows)} windows)")


if __name__ == "__main__":
    main()

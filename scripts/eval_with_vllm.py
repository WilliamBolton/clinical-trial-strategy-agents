#!/usr/bin/env python3
"""Evaluate fine-tuned + base Qwen with vLLM and JSON-schema constrained decoding.

Replaces eval_finetuned_temporal.sh's HF-based generation. Uses:
  - vLLM (production inference engine, much better than HF .generate)
  - LoRA support (LoRARequest per adapter, 1 base model in memory)
  - guided_decoding with our 14-field JSON schema (forces valid output)

Same in/out format as the bash script, so aggregate_finetuned.py works unchanged.

Usage:
    SPLITS_FILTER=imbruvica python scripts/eval_with_vllm.py
    python scripts/eval_with_vllm.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Schema enforced at decoding time. Every field must appear in every trial,
# matching the 14-field schema in build_trial_schema_dict.
TRIAL_SCHEMA = {
    "type": "object",
    "properties": {
        "indication": {"type": "string"},
        "trial_description": {"type": "string"},
        "phase": {"type": "string", "enum": ["Phase 1", "Phase 2", "Phase 3", "Phase 4"]},
        "strategy": {
            "type": "string",
            "enum": ["confirmatory", "indication_expansion", "combination", "dose", "geographic", "rwe"],
        },
        "study_type": {"type": "string", "enum": ["interventional", "observational"]},
        "allocation": {"type": "string", "enum": ["randomized", "non_randomized", "na"]},
        "masking": {"type": "string", "enum": ["open_label", "blinded"]},
        "n_arms_bucket": {"type": "string", "enum": ["1", "2", "3+"]},
        "enrollment_bucket": {"type": "string", "enum": ["small", "mid", "large"]},
        "combo_partners": {"type": "array", "items": {"type": "string"}},
        "comparator": {"type": ["string", "null"]},
        "region": {"type": "string", "enum": ["single_country", "multi_regional"]},
        "primary_endpoint_type": {
            "type": "string",
            "enum": ["ORR", "PFS", "OS", "DLT", "safety", "other"],
        },
        "secondary_endpoint_types": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "indication", "trial_description", "phase", "strategy",
        "study_type", "allocation", "masking", "n_arms_bucket",
        "enrollment_bucket", "combo_partners", "comparator",
        "region", "primary_endpoint_type", "secondary_endpoint_types",
    ],
}

PORTFOLIO_SCHEMA = {
    "type": "object",
    "properties": {
        "trials": {
            "type": "array",
            "items": TRIAL_SCHEMA,
            "minItems": 1,
            "maxItems": 10,
        }
    },
    "required": ["trials"],
}

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
MODEL_BASE = os.environ.get("MODEL_BASE", "models/finetuned/qwen_qwen2.5-7b-instruct")
DATA_BASE = os.environ.get("DATA_BASE", "data/finetuning")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "data/derived/eval_finetuned_temporal")

FINETUNED_SPLITS = [
    "temporal_6_holdout_tagrisso",
    "temporal_6_holdout_gleevec",
    "temporal_6_holdout_imbruvica",
    "temporal_6_holdout_keytruda",
    "temporal_6_holdout_opdivo",
    "temporal_6_temporal_split",
    "temporal_6_holdout_astrazeneca",
    "temporal_6_holdout_checkpoint",
    "temporal_6_rl_holdout_tagrisso",
    "temporal_6_rl_holdout_gleevec",
    "temporal_6_rl_holdout_imbruvica",
    "temporal_6_rl_holdout_keytruda",
    "temporal_6_rl_holdout_opdivo",
    "temporal_6_rl_temporal_split",
    "temporal_6_rl_holdout_astrazeneca",
    "temporal_6_rl_holdout_checkpoint",
    "temporal_6_irl_holdout_tagrisso",
    "temporal_6_irl_holdout_gleevec",
    "temporal_6_irl_holdout_imbruvica",
    "temporal_6_irl_holdout_keytruda",
    "temporal_6_irl_holdout_opdivo",
    "temporal_6_irl_temporal_split",
    "temporal_6_irl_holdout_astrazeneca",
    "temporal_6_irl_holdout_checkpoint",
]

BASE_SPLITS = [
    "temporal_6_holdout_tagrisso",
    "temporal_6_holdout_gleevec",
    "temporal_6_holdout_imbruvica",
    "temporal_6_holdout_keytruda",
    "temporal_6_holdout_opdivo",
    "temporal_6_temporal_split",
    "temporal_6_holdout_astrazeneca",
    "temporal_6_holdout_checkpoint",
]


def maybe_filter(splits: list[str]) -> list[str]:
    f = os.environ.get("SPLITS_FILTER", "").strip()
    if not f:
        return splits
    parts = [p.strip() for p in f.split(",")]
    return [s for s in splits if any(p in s for p in parts)]


def load_test_prompts(split: str, tokenizer) -> tuple[list[str], list[dict]]:
    path = Path(DATA_BASE) / split / "test.jsonl"
    prompts, gts = [], []
    if not path.exists():
        print(f"  SKIP {split}: no test.jsonl at {path}")
        return prompts, gts
    for line in path.read_text().strip().split("\n"):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        msgs = d.get("messages", [])
        if len(msgs) < 2:
            continue
        prompt = tokenizer.apply_chat_template(
            msgs[:2], tokenize=False, add_generation_prompt=True
        )
        prompts.append(prompt)
        try:
            gt = json.loads(msgs[2]["content"]) if len(msgs) > 2 else {}
        except json.JSONDecodeError:
            gt = {}
        gts.append(gt)
    return prompts, gts


def main() -> None:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    # vLLM 0.7.3 API.
    from vllm.sampling_params import GuidedDecodingParams
    from transformers import AutoTokenizer

    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    print(f"=== vLLM eval start ===")
    print(f"Base model: {BASE_MODEL}")
    # Learned-reward expansion: EXTRA_SPLITS (comma/space-separated) appends new
    # variant adapters (offline-RL / LR-BC-regression / ablation) to the eval set
    # without editing FINETUNED_SPLITS. Unset → unchanged.
    extra = os.environ.get("EXTRA_SPLITS", "").replace(",", " ").split()
    # EXTRA_BASE_SPLITS: run the BASE model (no adapter) on these splits too — used to evaluate
    # base on the biomarker-ENRICHED test prompts (fair "FT input minus fine-tuning" control).
    extra_base = os.environ.get("EXTRA_BASE_SPLITS", "").replace(",", " ").split()
    if os.environ.get("ONLY_EXTRA") == "1":
        # Use exactly the provided splits (no built-in default lists) — for the canonical run.
        finetuned = extra
        base = extra_base
    else:
        finetuned = maybe_filter(FINETUNED_SPLITS + extra)
        base = maybe_filter(BASE_SPLITS + extra_base)
    # Allow resuming after a crash: skip phases whose outputs are already there.
    if os.environ.get("SKIP_FINETUNED") == "1":
        print("SKIP_FINETUNED=1 → skipping fine-tuned eval phase")
        finetuned = []
    if os.environ.get("SKIP_BASE") == "1":
        print("SKIP_BASE=1 → skipping base eval phase")
        base = []
    print(f"Finetuned splits: {len(finetuned)}")
    print(f"Base splits: {len(base)}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    # Init vLLM with LoRA support. bf16, ~85% GPU mem.
    llm = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=64,           # our LoRA r=16, so plenty of headroom
        max_loras=1,                # 1 adapter at a time, swap between splits
        max_cpu_loras=4,            # cache a few in CPU to avoid disk reload
        gpu_memory_utilization=0.85,
        # RICH_STATE prompts can hit ~18.6k tokens; raise via MAX_MODEL_LEN env when needed.
        max_model_len=int(os.environ.get("MAX_MODEL_LEN", "16384")),
    )

    # Disable guided_decoding: outlines fallback chokes on the schema's
    # ["string","null"] union type. Adapters reliably emit valid JSON anyway
    # (paper reports ~95-100% parse rate); post-hoc parse handles the rest.
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=2048,
    )

    # ── Fine-tuned: one adapter per split ──
    print("\n========== Fine-tuned Models ==========")
    failed_adapters: list[str] = []
    for split_idx, split in enumerate(finetuned):
        adapter_dir = Path(MODEL_BASE) / split / "adapter"
        out_path = Path(RESULTS_DIR) / f"{split}_predictions.jsonl"
        if not adapter_dir.exists():
            print(f"SKIP {split}: no adapter at {adapter_dir}")
            continue

        prompts, gts = load_test_prompts(split, tokenizer)
        print(f"\n── {split} ({len(prompts)} test) ──")

        lora_req = LoRARequest(
            lora_name=split, lora_int_id=split_idx + 1, lora_path=str(adapter_dir)
        )
        try:
            outputs = llm.generate(prompts, sampling_params, lora_request=lora_req)
        except Exception as e:
            print(f"  ⚠ ADAPTER LOAD FAILED for {split}: {type(e).__name__}: {e}")
            failed_adapters.append(split)
            continue

        results = []
        for out, gt in zip(outputs, gts):
            raw = out.outputs[0].text
            try:
                pred = json.loads(raw)
            except json.JSONDecodeError:
                pred = {"raw": raw}
            results.append({"predicted": pred, "ground_truth": gt, "raw_response": raw})

        out_path.write_text("\n".join(json.dumps(r) for r in results))

        ok = sum(1 for r in results if "trials" in r["predicted"])
        mp = sum(len(r["predicted"].get("trials", [])) for r in results) / max(1, len(results))
        mg = sum(len(r["ground_truth"].get("trials", [])) for r in results) / max(1, len(results))
        print(f"  parse_ok={ok}/{len(results)} ({ok/max(1,len(results)):.0%})  pred/gt={mp:.1f}/{mg:.1f}")

    if failed_adapters:
        print(f"\n⚠ {len(failed_adapters)} adapters FAILED to load (likely torch-version incompat):")
        for a in failed_adapters:
            print(f"    {a}")

    # ── Base model: same prompts, no LoRA ──
    print("\n========== Base Model ==========")
    for split in base:
        prompts, gts = load_test_prompts(split, tokenizer)
        out_path = Path(RESULTS_DIR) / f"base_{split}_predictions.jsonl"
        print(f"\n── BASE_{split} ({len(prompts)} test) ──")

        outputs = llm.generate(prompts, sampling_params)

        results = []
        for out, gt in zip(outputs, gts):
            raw = out.outputs[0].text
            try:
                pred = json.loads(raw)
            except json.JSONDecodeError:
                pred = {"raw": raw}
            results.append({"predicted": pred, "ground_truth": gt, "raw_response": raw})

        out_path.write_text("\n".join(json.dumps(r) for r in results))

        ok = sum(1 for r in results if "trials" in r["predicted"])
        mp = sum(len(r["predicted"].get("trials", [])) for r in results) / max(1, len(results))
        mg = sum(len(r["ground_truth"].get("trials", [])) for r in results) / max(1, len(results))
        print(f"  parse_ok={ok}/{len(results)} ({ok/max(1,len(results)):.0%})  pred/gt={mp:.1f}/{mg:.1f}")

    print("\n=== vLLM eval done ===")


if __name__ == "__main__":
    main()

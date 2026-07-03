#!/usr/bin/env python3
"""Hybrid eval: GPT-5.4 agent retrieves evidence with the 10 tools, then BC/
RW-BC/LR-BC adapter decides the next-window portfolio.

Reuses cached GPT-5.4 L3 transcripts (free — already paid). Extracts the tool
calls + tool results from each transcript, formats as a "## Retrieved Evidence"
block, appends to the user prompt, and runs vLLM with each split's LoRA
adapter.

Two prompt modes (PROMPT_LEVEL env var):
  PROMPT_LEVEL=2 (default) — append evidence to the L2 (full-state) user
    prompt the adapters were trained on. Tests *composition*: does retrieval
    add lift on top of structured state?
  PROMPT_LEVEL=0          — strip the L2 prompt down to header + question,
    then append evidence. Tests *substitution*: can retrieved evidence stand
    in for structured state? Adapter sees an out-of-distribution prompt
    format, so caveat in the paper.

Output: per-split prediction JSONLs with the same schema as the existing
finetuned eval, so aggregate_finetuned can score them. Output dir is
data/derived/eval_hybrid/ (L2) or data/derived/eval_hybrid_l0/ (L0).

Defaults to post-cutoff episodes only. Override with POST_CUTOFF_ONLY=0.

Usage (on H100):
    python scripts/eval_hybrid.py                       # L2 + retrieved
    PROMPT_LEVEL=0 python scripts/eval_hybrid.py        # L0 + retrieved
    POST_CUTOFF_ONLY=0 python scripts/eval_hybrid.py    # full set
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path

# --- Schema (matches eval_with_vllm.py, kept in sync with paper §A.1) ---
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
        "trials": {"type": "array", "items": TRIAL_SCHEMA, "minItems": 1, "maxItems": 10}
    },
    "required": ["trials"],
}

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
MODEL_BASE = os.environ.get("MODEL_BASE", "models/finetuned/qwen_qwen2.5-7b-instruct")
DATA_BASE = os.environ.get("DATA_BASE", "data/finetuning")
RETRIEVAL_AGENT = "gpt-5.4"
RETRIEVAL_LEVEL = 3
GPT5_CUTOFF = date(2025, 8, 31)

PROMPT_LEVEL = int(os.environ.get("PROMPT_LEVEL", "2"))
assert PROMPT_LEVEL in (0, 2), "PROMPT_LEVEL must be 0 or 2"
RESULTS_DIR = os.environ.get(
    "RESULTS_DIR",
    "data/derived/eval_hybrid" if PROMPT_LEVEL == 2 else f"data/derived/eval_hybrid_l{PROMPT_LEVEL}",
)

# (training_objective_label, finetuning_split_prefix)
# Enriched arms (2026-06-23): point at the per-trial enriched adapters. Each enriched split has its
# own test.jsonl, so base_split_for is identity for them. Override via ADAPTERS_ENRICHED=1.
if os.environ.get("ADAPTERS_ENRICHED") == "1":
    ADAPTERS = [
        ("BC",     "temporal_6_len16k"),
        ("RW-BC",  "temporal_6_biospec"),
        ("LR-BC",  "temporal_6_biolearn"),
        ("PT-IQL", "temporal_6_bioiql"),
    ]
else:
    ADAPTERS = [
        ("BC",    "temporal_6"),
        ("RW-BC", "temporal_6_rl"),
        ("LR-BC", "temporal_6_irl"),
    ]

# Drug-holdout splits + sponsor + class + temporal. Must match the 8 splits
# in the paper for the post-cutoff sweep.
HOLDOUT_DRUGS = ["tagrisso", "gleevec", "imbruvica", "keytruda", "opdivo"]
SPECIAL_SPLITS = ["temporal_split", "holdout_astrazeneca", "holdout_checkpoint"]


def all_split_names(prefix: str) -> list[str]:
    parts = []
    for d in HOLDOUT_DRUGS:
        parts.append(f"{prefix}_holdout_{d}")
    # Canonical/enriched dataset names the temporal split with a holdout_ prefix too.
    if os.environ.get("ADAPTERS_ENRICHED") == "1":
        parts.append(f"{prefix}_holdout_temporal_split")
    else:
        parts.append(f"{prefix}_temporal_split")
    parts.append(f"{prefix}_holdout_astrazeneca")
    parts.append(f"{prefix}_holdout_checkpoint")
    return parts


def base_split_for(split: str) -> str:
    """Map an _rl_ or _irl_ split back to the base (BC) split.
    Used to reuse the same test.jsonl across training objectives.
    """
    # Enriched arms carry their own test.jsonl -> identity.
    if any(k in split for k in ("biospec", "biolearn", "bioiql", "len16k")):
        return split
    return split.replace("temporal_6_rl_", "temporal_6_").replace(
        "temporal_6_irl_", "temporal_6_"
    )


# --- Transcript-to-evidence extraction ---
def extract_evidence(transcript: list[dict]) -> str:
    """Render the tool calls + results from a cached L3 transcript as a
    block of text suitable for appending to a prompt."""
    # Map tool_call_id → (tool_name, args)
    tc_map: dict[str, tuple[str, str]] = {}
    for m in transcript:
        if m.get("role") == "assistant":
            for tc in (m.get("tool_calls") or []):
                fn = tc.get("function") or {}
                tc_id = tc.get("id", "")
                tc_map[tc_id] = (fn.get("name", "unknown"), fn.get("arguments", "{}"))

    chunks: list[str] = []
    for m in transcript:
        if m.get("role") != "tool":
            continue
        tc_id = m.get("tool_call_id", "")
        name, args = tc_map.get(tc_id, ("unknown", "{}"))
        content = m.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content)
        # Truncate long tool results to keep prompt under context budget
        snippet = content[:1500] + ("..." if len(content) > 1500 else "")
        # Truncate args to one line
        args_one = args.replace("\n", " ")[:120]
        chunks.append(f"### {name}({args_one})\n{snippet}")

    if not chunks:
        return "(no tools were used)"
    return "\n\n".join(chunks)


# --- Index every L3 transcript by (slug, decision_date), bypassing state-hash lookups ---
# State-hash-based lookup is brittle when the cache was generated on a host
# whose snapshot data differs from the lookup site even by a single byte.
# We instead scan all cache files once and key by what we actually need.
_TRANSCRIPT_INDEX: dict[tuple[str, str], dict] | None = None


def _slug_from_state(state: dict) -> str | None:
    name = (state.get("drug_name") or "").strip().lower()
    if name:
        return name.split()[0]
    return None


def build_transcript_index(layout, decision_eval) -> dict[tuple[str, str], dict]:
    """One-pass scan: read every cached GPT-5.4 L3 prediction and index by
    (slug, decision_date)."""
    global _TRANSCRIPT_INDEX
    if _TRANSCRIPT_INDEX is not None:
        return _TRANSCRIPT_INDEX
    cache_dir = layout.extraction_cache_dir("decision_eval")
    idx: dict[tuple[str, str], dict] = {}
    n_seen = 0
    for path in cache_dir.glob(f"*_{RETRIEVAL_AGENT}.json"):
        n_seen += 1
        try:
            doc = json.loads(path.read_text())
        except Exception:
            continue
        if doc.get("eval_mode") != "l3_temporal":
            continue
        # Reconstruct slug + date by parsing the user message embedded in the
        # transcript (the same regex the aggregator uses).
        transcript = doc.get("transcript") or doc.get("full_transcript") or []
        slug = ddate_str = None
        for m in transcript:
            if m.get("role") == "user":
                content = m.get("content", "")
                if isinstance(content, str):
                    import re
                    mm = re.search(r"It is (\d{4}-\d{2}-\d{2})\. ([A-Z][A-Z0-9 ]+)", content)
                    if mm:
                        ddate_str = mm.group(1)
                        slug = mm.group(2).strip().split()[0].lower()
                        break
        if slug and ddate_str:
            idx[(slug, ddate_str)] = doc
    print(f"  [transcript index] scanned {n_seen} files, indexed {len(idx)} unique (slug,date) entries")
    _TRANSCRIPT_INDEX = idx
    return idx


def find_transcript_for(slug: str, ddate: date, layout, decision_eval) -> dict | None:
    """Look up a cached L3 transcript by (slug, decision_date) — robust to
    state-hash drift between the cache-generating host and the lookup host."""
    idx = build_transcript_index(layout, decision_eval)
    return idx.get((slug, ddate.isoformat()))


# --- L0 prompt stripper ---
def strip_to_l0(l2_user: str) -> str:
    """Reduce an L2 user prompt (full state) to an L0 prompt (header + question).

    L2 layout from build_prediction_prompt + build_temporal_prompt:
        It is {date}. {drug_name} ({mechanism}) targeting {target}.
        ## Completed Trials ...
        ## Ongoing Trials ...
        ## Competitive Landscape ...
        ## Alternative Indications ...
        ## Epidemiological Context ...
        ## Market Position ...
        ## Question
        Predict the trials...

    L0 keeps just the first line and the ## Question section.
    """
    import re
    header_m = re.match(r"(It is \d{4}-\d{2}-\d{2}\. .+?\.)\s*(?:\n|$)", l2_user, re.DOTALL)
    question_m = re.search(r"## Question\s*\n.+?$", l2_user, re.DOTALL)
    if not header_m or not question_m:
        # Fallback: return as-is rather than silently mangling
        return l2_user
    return f"{header_m.group(1)}\n\n{question_m.group(0).strip()}"


# --- Build the augmented prompt ---
def augment_user_msg(base_user: str, evidence_text: str) -> str:
    suffix = (
        "\n\n## Retrieved Evidence (from GPT-5.4 agent using 10 typed tools)\n"
        "The following tool calls were made by an agent that explored the same "
        "program state at this decision date. Tool outputs are date-gated and "
        "may help inform the prediction.\n\n"
        f"{evidence_text}\n"
    )
    return base_user + suffix


# --- Per-(split, adapter_type) loop ---
def run_one_adapter(
    llm,
    sampling_params,
    split: str,
    adapter_type_label: str,
    adapter_split_name: str,
    augmented_prompts: list[str],
    gts: list[dict],
    metas: list[dict],
    lora_int_id: int,
):
    from vllm.lora.request import LoRARequest

    adapter_dir = Path(MODEL_BASE) / adapter_split_name / "adapter"
    if not adapter_dir.exists():
        print(f"  SKIP {adapter_type_label} on {split}: no adapter at {adapter_dir}")
        return

    # Caller passes a small monotonic int — vLLM rejects large hash-derived ids.
    lora_req = LoRARequest(
        lora_name=adapter_split_name, lora_int_id=lora_int_id, lora_path=str(adapter_dir)
    )

    print(f"  {adapter_type_label}: {len(augmented_prompts)} prompts → {adapter_split_name}")
    try:
        outputs = llm.generate(augmented_prompts, sampling_params, lora_request=lora_req)
    except Exception as e:
        print(f"    ⚠ adapter failed: {type(e).__name__}: {e}")
        return

    results = []
    for out, gt, meta in zip(outputs, gts, metas):
        raw = out.outputs[0].text
        try:
            pred = json.loads(raw)
        except json.JSONDecodeError:
            pred = {"raw": raw}
        results.append({
            "slug": meta["slug"],
            "decision_date": meta["decision_date"],
            "predicted": pred,
            "ground_truth": gt,
            "raw_response": raw,
            "adapter": adapter_type_label,
            "split": split,
        })

    out_path = Path(RESULTS_DIR) / f"{split}_{adapter_type_label}_hybrid_predictions.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r) for r in results))
    ok = sum(1 for r in results if "trials" in r["predicted"])
    print(f"    wrote {out_path}  parse_ok={ok}/{len(results)}")


def main() -> None:
    # Imports here so that bare --help on a non-vLLM box still works.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from trial_data.eval import decision_evaluator as dev
    from trial_data.storage.layout import StorageLayout
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

    dev._load_dotenv()
    layout = StorageLayout()

    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    post_cutoff_only = os.environ.get("POST_CUTOFF_ONLY", "1").strip() in ("1", "true")
    print(
        f"=== eval_hybrid: post_cutoff_only={post_cutoff_only} "
        f"prompt_level=L{PROMPT_LEVEL} results_dir={RESULTS_DIR} ==="
    )
    if PROMPT_LEVEL == 0:
        print(
            "    NOTE: L0+retrieved feeds an OOD prompt format (header+question only) "
            "to L2-trained adapters. Tests substitution; expect distribution shift."
        )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    print("Initialising vLLM (one base model, multiple LoRAs swapped per split)...")
    llm = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=64,
        max_loras=1,
        max_cpu_loras=4,
        gpu_memory_utilization=0.85,
        max_model_len=32768,   # bumped from 16k: hybrid prompts hit ~17.5k tokens
    )
    # NOTE: guided_decoding=GuidedDecodingParams(json=PORTFOLIO_SCHEMA) breaks
    # LoRA loading with vLLM 0.7.3 + outlines fallback ("'type' must be a
    # string"). The fine-tuned adapters reliably emit valid JSON per the
    # paper's parse-rate stats (~95-100%), so post-hoc JSON parse is fine.
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=2048,
    )

    base_splits = all_split_names("temporal_6")  # the BC splits, used as test-set anchor
    n_total = 0

    for base_split in base_splits:
        # Bare anchor "temporal_6_holdout_X" keeps the adapter-prefix .replace() correct, but the
        # canonical/enriched test.jsonl lives under the len16k (BC) arm dir, so resolve there.
        anchor = (base_split.replace("temporal_6", "temporal_6_len16k", 1)
                  if os.environ.get("ADAPTERS_ENRICHED") == "1" else base_split)
        test_path = Path(DATA_BASE) / anchor / "test.jsonl"
        if not test_path.exists():
            print(f"SKIP {base_split}: no test.jsonl ({test_path})")
            continue

        # Load + filter to post-cutoff
        prompts_aug: list[str] = []
        gts: list[dict] = []
        metas: list[dict] = []
        for line in test_path.read_text().strip().split("\n"):
            entry = json.loads(line)
            msgs = entry.get("messages", [])
            if len(msgs) < 3:
                continue
            user_msg = msgs[1]["content"]
            # Extract slug + decision date from the user message header
            import re
            m = re.search(r"It is (\d{4}-\d{2}-\d{2})\. ([A-Z][A-Z0-9 ]+)", user_msg)
            if not m:
                continue
            ddate = date.fromisoformat(m.group(1))
            slug = m.group(2).strip().split()[0].lower()
            if post_cutoff_only and ddate <= GPT5_CUTOFF:
                continue
            try:
                gt = json.loads(msgs[2]["content"])
            except json.JSONDecodeError:
                gt = {}

            # Find the GPT-5.4 L3 cached transcript and extract evidence
            cached = find_transcript_for(slug, ddate, layout, dev)
            if cached is None:
                print(f"  ⚠ no cached L3 transcript for {slug} @ {ddate} — skipping")
                continue
            evidence = extract_evidence(cached.get("transcript", []))

            # If PROMPT_LEVEL=0, strip the L2 state down to header+question
            # before appending evidence. Adapter sees an OOD prompt format
            # (it was trained on L2), so the result is conservative.
            base_user = strip_to_l0(user_msg) if PROMPT_LEVEL == 0 else user_msg

            # Augment the user message with the retrieved evidence block,
            # then re-render via the chat template
            new_user = augment_user_msg(base_user, evidence)
            new_msgs = [msgs[0], {"role": "user", "content": new_user}]
            prompt = tokenizer.apply_chat_template(
                new_msgs, tokenize=False, add_generation_prompt=True
            )
            prompts_aug.append(prompt)
            gts.append(gt)
            metas.append({"slug": slug, "decision_date": ddate.isoformat()})

        if not prompts_aug:
            print(f"SKIP {base_split}: no episodes after filter")
            continue

        n_total += len(prompts_aug)
        print(f"\n── {base_split}: {len(prompts_aug)} episodes ──")

        # Run all 3 training objectives on the same augmented prompts.
        # Use small monotonic int_ids — vLLM rejects large hash-derived ones.
        for adapter_idx, (adapter_type_label, prefix) in enumerate(ADAPTERS):
            adapter_split = base_split.replace("temporal_6", prefix)
            # Bake split index + adapter index into a small unique int_id.
            lora_int_id = (n_total // 100 + 1) * 10 + adapter_idx + 1
            run_one_adapter(
                llm, sampling_params, base_split,
                adapter_type_label, adapter_split,
                prompts_aug, gts, metas, lora_int_id,
            )

    print(f"\n=== eval_hybrid done. Total episodes: {n_total} ===")
    print(f"Predictions in: {RESULTS_DIR}/")


if __name__ == "__main__":
    main()

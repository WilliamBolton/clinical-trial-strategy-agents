#!/usr/bin/env bash
# Fine-tune on temporal episodes with optional reward weighting (offline RL).
#
# Two training modes:
#   1. SFT (behavioral cloning): all examples equal weight
#   2. RL (reward-weighted): examples weighted by approval/revenue/patient outcomes
#
# Prerequisites (a CUDA GPU, >=1x A100/H100):
#   pip install unsloth transformers datasets peft accelerate bitsandbytes
#
# Usage:
#   # Generate training data first (on any machine):
#   uv run trial-data prepare-finetuning --mode temporal_6 --held-out tagrisso
#
#   # Then train (single GPU):
#   bash scripts/finetune_temporal.sh
#
# Expected: ~30 min per split on H100

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
if [ -f "$SCRIPT_DIR/.venv/bin/activate" ]; then
    source "$SCRIPT_DIR/.venv/bin/activate"
fi

# ── Configuration ──
BASE_MODEL="Qwen/Qwen2.5-7B-Instruct"
MODEL_SHORT=$(echo "$BASE_MODEL" | tr '/' '_' | tr '[:upper:]' '[:lower:]')
OUTPUT_BASE="${OUTPUT_BASE:-models/finetuned/${MODEL_SHORT}}"
DATA_BASE="${DATA_BASE:-data/finetuning}"
EPOCHS=8
BATCH_SIZE=${BATCH_SIZE:-4}
GRAD_ACCUM=${GRAD_ACCUM:-4}
LR=3e-4
LORA_R=64
LORA_ALPHA=128
MAX_SEQ_LEN=${MAX_SEQ_LEN:-4096}
VAL_FRACTION=0.1   # held-out validation split for tracking generalization

# ── Temporal splits ──
# SFT splits (behavioral cloning baseline)
SFT_SPLITS=(
    "temporal_6_holdout_tagrisso"
    "temporal_6_holdout_gleevec"
    "temporal_6_holdout_imbruvica"
    "temporal_6_holdout_keytruda"
    "temporal_6_holdout_opdivo"
    "temporal_6_temporal_split"
    "temporal_6_holdout_astrazeneca"
    "temporal_6_holdout_checkpoint"
)

# RL splits (reward-weighted — same data, weighted loss)
RL_SPLITS=(
    "temporal_6_rl_holdout_tagrisso"
    "temporal_6_rl_holdout_gleevec"
    "temporal_6_rl_holdout_imbruvica"
    "temporal_6_rl_holdout_keytruda"
    "temporal_6_rl_holdout_opdivo"
    "temporal_6_rl_temporal_split"
    "temporal_6_rl_holdout_astrazeneca"
    "temporal_6_rl_holdout_checkpoint"
    "temporal_6_irl_holdout_tagrisso"
    "temporal_6_irl_holdout_gleevec"
    "temporal_6_irl_holdout_imbruvica"
    "temporal_6_irl_holdout_keytruda"
    "temporal_6_irl_holdout_opdivo"
    "temporal_6_irl_temporal_split"
    "temporal_6_irl_holdout_astrazeneca"
    "temporal_6_irl_holdout_checkpoint"
)

# SKIP_RL=1 → train only SFT splits (skip the entire RL/IRL list)
if [ "${SKIP_RL:-0}" = "1" ]; then
    echo "SKIP_RL=1 — training only SFT splits (no RL/IRL)"
    RL_SPLITS=()
fi

# Optional filter: SPLITS_FILTER="irl,imbruvica" runs only matching splits.
if [ -n "${SPLITS_FILTER:-}" ]; then
    IFS=',' read -ra _filters <<< "$SPLITS_FILTER"
    _filtered_sft=(); _filtered_rl=()
    for s in "${SFT_SPLITS[@]}"; do
        for p in "${_filters[@]}"; do [[ "$s" == *"$p"* ]] && _filtered_sft+=("$s") && break; done
    done
    for s in "${RL_SPLITS[@]}"; do
        for p in "${_filters[@]}"; do [[ "$s" == *"$p"* ]] && _filtered_rl+=("$s") && break; done
    done
    SFT_SPLITS=("${_filtered_sft[@]}")
    RL_SPLITS=("${_filtered_rl[@]}")
    echo "SPLITS_FILTER=$SPLITS_FILTER  → SFT=${#SFT_SPLITS[@]} RL=${#RL_SPLITS[@]} splits"
fi

# Learned-reward expansion: append extra splits via env WITHOUT editing arrays.
# Appended AFTER SPLITS_FILTER on purpose, so the extras are always trained
# regardless of the filter (the filter only narrows the base arrays). This also
# lets the remote runner use SPLITS_FILTER=__none__ to train ONLY the extras.
#   EXTRA_RL_SPLITS  → reward-weighted (offline-RL / LR-BC-regression / censor / ...)
#   EXTRA_SFT_SPLITS → unweighted
# Space- or comma-separated. Unset → arrays unchanged (default behaviour).
if [ -n "${EXTRA_RL_SPLITS:-}" ]; then
    read -ra _extra_rl <<< "${EXTRA_RL_SPLITS//,/ }"
    RL_SPLITS+=("${_extra_rl[@]}")
    echo "EXTRA_RL_SPLITS: +${#_extra_rl[@]} reward-weighted splits"
fi
if [ -n "${EXTRA_SFT_SPLITS:-}" ]; then
    read -ra _extra_sft <<< "${EXTRA_SFT_SPLITS//,/ }"
    SFT_SPLITS+=("${_extra_sft[@]}")
    echo "EXTRA_SFT_SPLITS: +${#_extra_sft[@]} unweighted splits"
fi

echo "============================================"
echo "Temporal Fine-tuning: $BASE_MODEL"
echo "============================================"
echo "SFT splits: ${SFT_SPLITS[*]:-(none)}"
echo "RL splits:  ${RL_SPLITS[*]:-(none)}"
echo "Started: $(date)"
echo ""

train_split() {
    local split="$1"
    local use_reward_weights="$2"  # "true" or "false"

    TRAIN_FILE="$DATA_BASE/$split/train.jsonl"
    OUTPUT_DIR="$OUTPUT_BASE/${split}"

    if [ ! -f "$TRAIN_FILE" ]; then
        echo "SKIP $split: $TRAIN_FILE not found"
        return
    fi

    # Skip if adapter already exists AND is newer than the training data.
    # Lets us resume a partial run without redoing completed adapters.
    local adapter_file="$OUTPUT_DIR/adapter/adapter_model.safetensors"
    if [ -f "$adapter_file" ] && [ "$adapter_file" -nt "$TRAIN_FILE" ]; then
        echo "SKIP $split: adapter already exists ($adapter_file)"
        return
    fi

    local n_train
    n_train=$(wc -l < "$TRAIN_FILE")
    echo ""
    echo "================================================"
    echo "Split: $split (reward_weighted=$use_reward_weights)"
    echo "  Train: $n_train examples"
    echo "================================================"

    python3 -c "
import json
import torch
from pathlib import Path

USE_REWARD_WEIGHTS = '${use_reward_weights}' == 'true'

# Try unsloth first, fall back to standard HF
try:
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        '${BASE_MODEL}',
        max_seq_length=${MAX_SEQ_LEN},
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=${LORA_R},
        lora_alpha=${LORA_ALPHA},
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                        'gate_proj', 'up_proj', 'down_proj'],
        lora_dropout=0.05,
        bias='none',
        use_gradient_checkpointing='unsloth',
        random_state=42,
    )
    USE_UNSLOTH = True
    print('Using unsloth (fast path)')
except ImportError:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained('${BASE_MODEL}')
    model = AutoModelForCausalLM.from_pretrained(
        '${BASE_MODEL}',
        quantization_config=bnb,
        device_map='auto',
    )
    lora_config = LoraConfig(
        r=${LORA_R}, lora_alpha=${LORA_ALPHA},
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                        'gate_proj', 'up_proj', 'down_proj'],
        lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
    )
    model = get_peft_model(model, lora_config)
    USE_UNSLOTH = False
    print('Using standard HF + PEFT')

# Load training data
train_path = Path('${TRAIN_FILE}')
train_data = []
reward_weights = []
for line in train_path.read_text().strip().split('\n'):
    entry = json.loads(line)
    train_data.append(entry)
    # Extract reward weight if present, default to 1.0
    reward_weights.append(entry.get('reward_weight', 1.0))

print(f'Loaded {len(train_data)} training examples')
if USE_REWARD_WEIGHTS:
    w_min = min(reward_weights)
    w_max = max(reward_weights)
    w_mean = sum(reward_weights) / len(reward_weights)
    print(f'Reward weights: min={w_min:.2f} max={w_max:.2f} mean={w_mean:.2f}')

# Format for SFT — split off a validation set so we can track generalization.
from datasets import Dataset
import random as _random

VAL_FRACTION = ${VAL_FRACTION}
_random.seed(42)
_indices = list(range(len(train_data)))
_random.shuffle(_indices)
_n_val = max(1, int(len(_indices) * VAL_FRACTION))
_val_idx = set(_indices[:_n_val])
_train_split = [d for i, d in enumerate(train_data) if i not in _val_idx]
_val_split = [d for i, d in enumerate(train_data) if i in _val_idx]
print(f'Train: {len(_train_split)}  Val: {len(_val_split)}')

def format_example(example):
    msgs = example.get('messages', [])
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    return {'text': text, 'reward_weight': example.get('reward_weight', 1.0)}

ds = Dataset.from_list(_train_split)
ds = ds.map(format_example, remove_columns=ds.column_names)
ds_val = Dataset.from_list(_val_split)
ds_val = ds_val.map(format_example, remove_columns=ds_val.column_names)

# Train
from trl import SFTConfig, SFTTrainer

output_dir = '${OUTPUT_DIR}'

import os as _os
# MLflow tracking if the package is installed. File-based by default.
# JSONL loss history is always written regardless, as a plain-text fallback.
_report_to = []
try:
    import mlflow  # noqa: F401
    _os.environ.setdefault('MLFLOW_TRACKING_URI', 'file:./mlruns')
    _os.environ.setdefault('MLFLOW_EXPERIMENT_NAME', 'temporal_finetuning')
    _report_to.append('mlflow')
    print('MLflow tracking enabled at ' + _os.environ['MLFLOW_TRACKING_URI'])
except ImportError:
    print('MLflow not installed, skipping - JSONL history still saved')

sft_config = SFTConfig(
    output_dir=output_dir + '/checkpoints',
    num_train_epochs=${EPOCHS},
    per_device_train_batch_size=${BATCH_SIZE},
    gradient_accumulation_steps=${GRAD_ACCUM},
    learning_rate=${LR},
    max_seq_length=${MAX_SEQ_LEN},
    dataset_text_field='text',
    logging_steps=5,
    save_strategy='epoch',
    eval_strategy='steps',
    eval_steps=50,
    per_device_eval_batch_size=${BATCH_SIZE},
    bf16=True,
    optim='adamw_8bit' if USE_UNSLOTH else 'adamw_torch',
    # unsloth has its own gradient checkpointing; the plain peft path needs it
    # enabled here or a 7B at seq 4096 OOMs an 80GB H100.
    gradient_checkpointing=not USE_UNSLOTH,
    gradient_checkpointing_kwargs=(None if USE_UNSLOTH else {'use_reentrant': False}),
    warmup_ratio=0.03,
    lr_scheduler_type='cosine',
    seed=42,
    report_to=_report_to,
    run_name='${split}' + ('_rl' if USE_REWARD_WEIGHTS else '_sft'),
    save_total_limit=2,
)

# For reward-weighted training, we use a custom data collator that
# scales the loss by reward_weight. The key insight: in HF Trainer,
# the simplest approach is to duplicate high-reward examples.
if USE_REWARD_WEIGHTS:
    # Oversample: repeat examples proportional to their weight
    import random
    random.seed(42)
    weighted_indices = []
    for i, w in enumerate(reward_weights):
        # Weight 3.0 → include 3x. Weight 0.1 → include with 10% probability.
        n_copies = int(w)
        if random.random() < (w - n_copies):
            n_copies += 1
        weighted_indices.extend([i] * max(1, n_copies))

    weighted_data = [train_data[i] for i in weighted_indices]
    ds_weighted = Dataset.from_list(weighted_data)
    ds_weighted = ds_weighted.map(format_example, remove_columns=ds_weighted.column_names)
    print(f'Reward-weighted dataset: {len(ds_weighted)} examples (from {len(train_data)} original)')
    train_ds = ds_weighted
else:
    train_ds = ds

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    eval_dataset=ds_val,
    args=sft_config,
)

trainer.train()

# Save
model.save_pretrained(output_dir + '/adapter')
tokenizer.save_pretrained(output_dir + '/adapter')
print(f'Saved adapter to {output_dir}/adapter')

# Dump loss/step history to a compact JSONL for easy post-hoc viewing
# (grep-friendly, no TensorBoard server needed).
import json as _json
_history_path = output_dir + '/train_history.jsonl'
with open(_history_path, 'w') as _f:
    for _log in trainer.state.log_history:
        _f.write(_json.dumps(_log) + '\n')
print(f'Saved training history to {_history_path}')

# Free disk: drop intermediate checkpoints once the final adapter is on disk.
import shutil as _shutil
_ckpt_dir = Path(output_dir) / 'checkpoints'
if _ckpt_dir.exists():
    _shutil.rmtree(_ckpt_dir)
    print(f'Cleaned {_ckpt_dir}')

print(f'Done: {output_dir}')
"
}

# Run SFT splits (behavioral cloning)
echo ""
echo "========== SFT (Behavioral Cloning) =========="
for split in "${SFT_SPLITS[@]}"; do
    train_split "$split" "false"
done

# Run RL splits (reward-weighted)
echo ""
echo "========== RL (Reward-Weighted) =========="
for split in "${RL_SPLITS[@]}"; do
    train_split "$split" "true"
done

echo ""
echo "============================================"
echo "All done: $(date)"
echo "============================================"

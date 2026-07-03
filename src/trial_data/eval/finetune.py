"""Fine-tuning data preparation and evaluation for decision prediction.

Exports decision episodes as training data in standard JSONL format,
handles temporal and cross-drug train/test splits, and provides
evaluation harness for fine-tuned models.

Supports:
- Temporal split: train on pre-cutoff, eval on post-cutoff
- Cross-drug split: train on N-1 drugs, eval on held-out drug
- Multiple model frameworks: OpenAI fine-tuning, axolotl, torchtune, unsloth
- Configurable context level, episode mode, and drug set
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from trial_data.eval.reward import RewardConfig

from trial_data.eval.decision_evaluator import (
    DecisionEpisode,
    build_episodes,
    build_prediction_prompt,
    build_temporal_prompt,
    build_trial_schema_dict,
    load_program_data,
)
from trial_data.storage.layout import StorageLayout

logger = logging.getLogger(__name__)

# Cache program data to avoid reloading per episode
_trial_cache: dict = {}


@dataclass
class SplitConfig:
    """Configuration for train/test split."""

    # Temporal split
    cutoff_date: date | None = None  # Episodes before this → train, after → test

    # Cross-drug split
    held_out_slugs: list[str] = field(default_factory=list)  # These drugs → test only

    # Episode settings
    mode: str = "edge"
    context_level: int = 2
    wave_window: int = 9

    # Drug set
    slugs: list[str] = field(default_factory=list)  # Empty = auto-discover


@dataclass
class SplitResult:
    """Result of a train/test split."""

    train: list[DecisionEpisode]
    test: list[DecisionEpisode]
    train_slugs: list[str]
    test_slugs: list[str]
    split_method: str  # "temporal", "cross_drug", "both"
    config: SplitConfig


def discover_slugs_with_lineage(layout: StorageLayout) -> list[str]:
    """Find all asset slugs that have agentic lineage data."""
    derived = layout.base / "data" / "derived"
    if not derived.exists():
        return []
    slugs = []
    for d in sorted(derived.iterdir()):
        if d.is_dir() and (d / "lineage_agentic.json").exists():
            slugs.append(d.name)
    return slugs


def build_all_episodes(
    slugs: list[str],
    layout: StorageLayout,
    mode: str = "edge",
    context_level: int = 2,
    cutoff_date: date | None = None,
    wave_window: int = 9,
) -> dict[str, list[DecisionEpisode]]:
    """Build episodes for multiple drugs. Returns {slug: [episodes]}."""
    result: dict[str, list[DecisionEpisode]] = {}
    for slug in slugs:
        try:
            data = load_program_data(slug, layout)
            # Temporal mode doesn't need lineage edges — only edge/wave/sequential do
            if not mode.startswith("temporal") and not data.edges:
                logger.info("Skipping %s: no lineage edges (mode=%s)", slug, mode)
                continue
            episodes = build_episodes(data, mode, context_level, cutoff_date, wave_window)
            if episodes:
                result[slug] = episodes
                logger.info("%s: %d episodes", slug, len(episodes))
        except Exception as e:
            logger.warning("Failed to build episodes for %s: %s", slug, e)
    return result


def split_episodes(
    episodes_by_slug: dict[str, list[DecisionEpisode]],
    config: SplitConfig,
) -> SplitResult:
    """Split episodes into train and test sets.

    Supports three split methods:
    - temporal: split by cutoff_date within each drug
    - cross_drug: held-out drugs go to test
    - both: temporal + cross_drug (held-out drugs always in test,
            remaining drugs split by cutoff)
    """
    train: list[DecisionEpisode] = []
    test: list[DecisionEpisode] = []
    train_slugs: set[str] = set()
    test_slugs: set[str] = set()

    has_temporal = config.cutoff_date is not None
    has_cross_drug = len(config.held_out_slugs) > 0

    if has_temporal and has_cross_drug:
        split_method = "both"
    elif has_temporal:
        split_method = "temporal"
    elif has_cross_drug:
        split_method = "cross_drug"
    else:
        # No split — everything is training data
        split_method = "none"
        for slug, eps in episodes_by_slug.items():
            train.extend(eps)
            train_slugs.add(slug)
        return SplitResult(
            train=train, test=test,
            train_slugs=sorted(train_slugs), test_slugs=[],
            split_method=split_method, config=config,
        )

    for slug, eps in episodes_by_slug.items():
        if slug in config.held_out_slugs:
            # Held-out drug → all episodes go to test
            test.extend(eps)
            test_slugs.add(slug)
        elif has_temporal and config.cutoff_date:
            # Split by temporal cutoff
            for ep in eps:
                if ep.state.decision_date > config.cutoff_date:
                    test.append(ep)
                    test_slugs.add(slug)
                else:
                    train.append(ep)
                    train_slugs.add(slug)
        else:
            # No temporal split, not held out → training
            train.extend(eps)
            train_slugs.add(slug)

    return SplitResult(
        train=train, test=test,
        train_slugs=sorted(train_slugs), test_slugs=sorted(test_slugs),
        split_method=split_method, config=config,
    )


def episode_to_messages(
    episode: DecisionEpisode,
    context_level: int = 2,
    reward_weight: float | None = None,
) -> list[dict[str, str]]:
    """Convert an episode to chat messages for fine-tuning.

    Returns [{role: system, content: ...}, {role: user, content: ...},
             {role: assistant, content: ...}]

    For temporal episodes, uses build_temporal_prompt and outputs a
    multi-trial answer from window_actions.

    reward_weight: if provided, stored in metadata for reward-weighted training.
    """
    if episode.mode == "temporal" and episode.window_actions:
        # Temporal mode: multi-trial prediction
        msgs = build_temporal_prompt(episode, context_level)

        # Load program data once for this episode (cached) to get the
        # full TrialNormalized records and asset info.
        _data = None
        if getattr(episode, "slug", None):
            try:
                _data = _trial_cache.get(episode.slug)
                if _data is None:
                    _layout = StorageLayout()
                    _data = load_program_data(episode.slug, _layout)
                    _trial_cache[episode.slug] = _data
            except Exception:
                _data = None

        asset = _data.asset if _data is not None else None
        slug_for_exclusion = episode.slug if getattr(episode, "slug", None) else ""

        # Build target from all trials in the window using the 14-field schema
        trials: list[dict[str, Any]] = []
        for a in episode.window_actions:
            full_trial = None
            if _data is not None:
                full_trial = _data.trials.get(a.nct_id)

            if full_trial is not None:
                trial_entry = build_trial_schema_dict(
                    trial=full_trial,
                    asset=asset,
                    slug=slug_for_exclusion,
                    is_novel_indication=a.is_novel_indication,
                    is_novel_combination=a.is_novel_combination,
                    base_indication=a.indication,
                )
            else:
                # Minimal fallback when full trial data is unavailable.
                if a.is_novel_indication:
                    strategy = "indication_expansion"
                elif a.is_novel_combination:
                    strategy = "combination"
                else:
                    strategy = "confirmatory"
                trial_entry = {
                    "indication": a.indication,
                    "trial_description": (
                        a.brief_title or a.official_title or a.indication
                    ),
                    "phase": a.phase if a.phase and a.phase.startswith("Phase") else "Phase 1",
                    "strategy": strategy,
                    "study_type": "interventional",
                    "allocation": "na",
                    "masking": "open_label",
                    "n_arms_bucket": "1",
                    "enrollment_bucket": "small" if a.enrollment is None else (
                        "small" if a.enrollment < 100 else (
                            "mid" if a.enrollment <= 500 else "large"
                        )
                    ),
                    "combo_partners": [],
                    "comparator": None,
                    "region": "single_country",
                    "primary_endpoint_type": "other",
                    "secondary_endpoint_types": [],
                }

            trials.append(trial_entry)

        answer = {"trials": trials}
        msgs.append({
            "role": "assistant",
            "content": json.dumps(answer),
        })
    else:
        # Edge/wave/sequential mode: single-trial prediction
        msgs = build_prediction_prompt(episode, context_level)

        trial_summary = episode.action.brief_title or episode.action.official_title or ""
        answer = {
            "indication": episode.action.indication,
            "phase": episode.action.phase,
            "treatment_setting": episode.action.treatment_setting,
            "reasoning": (
                f"Based on the completed trials and competitive landscape, "
                f"the sponsor should pursue {episode.action.indication} "
                f"at {episode.action.phase}."
            ),
            "trial_summary": trial_summary,
        }
        msgs.append({
            "role": "assistant",
            "content": json.dumps(answer),
        })

    return msgs


def export_jsonl(
    episodes: list[DecisionEpisode],
    output_path: Path,
    context_level: int = 2,
    format: str = "openai",
    reward_weights: dict[str, float] | None = None,
) -> int:
    """Export episodes as JSONL for fine-tuning.

    Formats:
    - "openai": {messages: [{role, content}]} — OpenAI fine-tuning format
    - "alpaca": {instruction, input, output} — Alpaca/Stanford format
    - "sharegpt": {conversations: [{from, value}]} — ShareGPT format (axolotl)

    Args:
        reward_weights: Optional {episode_id: weight} for reward-weighted RL.
            If provided, each JSONL entry includes a "reward_weight" field
            that the training script uses for loss weighting.

    Returns number of examples written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with output_path.open("w") as f:
        for ep in episodes:
            msgs = episode_to_messages(ep, context_level)

            # Base entry depends on format
            if format == "openai":
                entry: dict[str, Any] = {"messages": msgs}
            elif format == "alpaca":
                entry = {
                    "instruction": msgs[0]["content"],
                    "input": msgs[1]["content"],
                    "output": msgs[2]["content"],
                }
            elif format == "sharegpt":
                entry = {
                    "conversations": [
                        {"from": "system", "value": msgs[0]["content"]},
                        {"from": "human", "value": msgs[1]["content"]},
                        {"from": "gpt", "value": msgs[2]["content"]},
                    ]
                }
            else:
                raise ValueError(f"Unknown format: {format}")

            # Add reward weight if available (for reward-weighted RL training)
            if reward_weights and ep.episode_id in reward_weights:
                entry["reward_weight"] = reward_weights[ep.episode_id]

            f.write(json.dumps(entry) + "\n")
            count += 1

    return count


def export_split(
    split: SplitResult,
    output_dir: Path,
    context_level: int = 2,
    format: str = "openai",
    reward_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Export a train/test split as JSONL files.

    Creates:
    - output_dir/train.jsonl
    - output_dir/test.jsonl
    - output_dir/split_config.json (metadata)

    Args:
        reward_weights: Optional {window_id: weight} applied to the TRAIN split
            (reward-weighted BC). Test entries are never weighted.

    Returns summary dict.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    train_count = export_jsonl(
        split.train, output_dir / "train.jsonl", context_level, format,
        reward_weights=reward_weights,
    )
    test_count = export_jsonl(
        split.test, output_dir / "test.jsonl", context_level, format,
    )

    # Save split metadata
    meta = {
        "split_method": split.split_method,
        "train_count": train_count,
        "test_count": test_count,
        "train_slugs": split.train_slugs,
        "test_slugs": split.test_slugs,
        "cutoff_date": str(split.config.cutoff_date) if split.config.cutoff_date else None,
        "held_out_slugs": split.config.held_out_slugs,
        "context_level": context_level,
        "mode": split.config.mode,
        "format": format,
        "reward_weighted": reward_weights is not None,
    }
    (output_dir / "split_config.json").write_text(json.dumps(meta, indent=2))

    logger.info(
        "Exported: %d train, %d test (%s split) to %s",
        train_count, test_count, split.split_method, output_dir,
    )

    return meta


def prepare_finetuning(
    layout: StorageLayout,
    output_dir: Path,
    slugs: list[str] | None = None,
    cutoff_date: date | None = None,
    held_out_slugs: list[str] | None = None,
    mode: str = "edge",
    context_level: int = 2,
    format: str = "openai",
    reward_config: RewardConfig | None = None,
) -> dict[str, Any]:
    """High-level function to prepare fine-tuning data.

    Args:
        layout: StorageLayout for data access
        output_dir: Where to write JSONL files
        slugs: Drug slugs to include (None = auto-discover)
        cutoff_date: Temporal split date (None = no temporal split)
        held_out_slugs: Drugs to hold out for testing (None = none)
        mode: Episode mode ("edge", "sequential", "wave")
        context_level: Context level for prompts (0, 1, 2)
        format: Output format ("openai", "alpaca", "sharegpt")
        reward_config: Optional RewardConfig. When provided, per-window reward
            weights are computed (per drug) from each drug's saved
            ``temporal_rewards.json`` and applied to the TRAIN split, producing
            a reward-weighted (RW-BC) export. None → plain (unweighted) BC.

    Returns summary dict.
    """
    if slugs is None:
        slugs = discover_slugs_with_lineage(layout)
        logger.info("Auto-discovered %d drugs with lineage", len(slugs))

    # Build episodes
    episodes_by_slug = build_all_episodes(
        slugs, layout, mode, context_level, cutoff_date,
    )

    if not episodes_by_slug:
        raise ValueError("No episodes built — check that drugs have lineage data")

    total = sum(len(eps) for eps in episodes_by_slug.values())
    logger.info("Built %d total episodes across %d drugs", total, len(episodes_by_slug))

    # Split
    config = SplitConfig(
        cutoff_date=cutoff_date,
        held_out_slugs=held_out_slugs or [],
        mode=mode,
        context_level=context_level,
        slugs=list(episodes_by_slug.keys()),
    )
    split = split_episodes(episodes_by_slug, config)

    logger.info(
        "Split: %d train, %d test (%s)",
        len(split.train), len(split.test), split.split_method,
    )

    # Optional reward weighting (RW-BC). Built per drug so normalize_per_drug
    # z-scores within a single program's windows.
    reward_weights = None
    if reward_config is not None:
        from trial_data.eval.reward import build_reward_weights

        reward_weights = build_reward_weights(
            layout, list(episodes_by_slug.keys()), reward_config
        )
        logger.info(
            "Reward weights (config=%s): %d windows weighted",
            reward_config.label, len(reward_weights),
        )

    # Export
    return export_split(split, output_dir, context_level, format, reward_weights)

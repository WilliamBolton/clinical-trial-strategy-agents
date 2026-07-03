"""Normalized trial data storage."""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from trial_data.models.trial import TrialNormalized
from trial_data.storage.layout import StorageLayout


class TrialStorage:
    """Storage operations for normalized trial data."""

    def __init__(self, layout: StorageLayout):
        self.layout = layout

    def _archive(self, slug: str, path: Path) -> None:
        """Archive an existing file before overwriting."""
        if not path.exists():
            return
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        archive_dir = self.layout.trials_dir(slug).parent / "archive" / ts
        archive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, archive_dir / path.name)

    def save(self, slug: str, trial: TrialNormalized) -> Path:
        """Save normalized trial to disk, archiving the previous version."""
        path = self.layout.trial_path(slug, trial.nct_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._archive(slug, path)
        path.write_text(trial.model_dump_json(indent=2))
        return path

    def load(self, slug: str, nct_id: str) -> TrialNormalized:
        """Load normalized trial from disk."""
        path = self.layout.trial_path(slug, nct_id)
        if not path.exists():
            raise FileNotFoundError(f"Trial not found: {nct_id}")
        data = json.loads(path.read_text())
        return TrialNormalized(**data)

    def exists(self, slug: str, nct_id: str) -> bool:
        """Check if trial exists."""
        return self.layout.trial_path(slug, nct_id).exists()

    def list_all(self, slug: str) -> list[TrialNormalized]:
        """List all trials for an asset."""
        trials_dir = self.layout.trials_dir(slug)
        if not trials_dir.exists():
            return []

        trials = []
        for path in trials_dir.glob("NCT*.json"):
            data = json.loads(path.read_text())
            trials.append(TrialNormalized(**data))
        return trials

    def list_nct_ids(self, slug: str) -> list[str]:
        """List all NCT IDs for an asset."""
        trials_dir = self.layout.trials_dir(slug)
        if not trials_dir.exists():
            return []

        return [p.stem for p in trials_dir.glob("NCT*.json")]

    def get_count(self, slug: str) -> int:
        """Get number of trials for an asset."""
        return len(self.list_nct_ids(slug))

    def delete(self, slug: str, nct_id: str) -> None:
        """Delete a trial."""
        path = self.layout.trial_path(slug, nct_id)
        if path.exists():
            path.unlink()

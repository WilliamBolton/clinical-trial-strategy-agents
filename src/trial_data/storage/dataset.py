"""Dataset storage."""

import json
from pathlib import Path

from trial_data.models.dataset import DrugDataset
from trial_data.storage.layout import StorageLayout


class DatasetStorage:
    """Storage operations for drug datasets."""

    def __init__(self, layout: StorageLayout):
        self.layout = layout

    def save(self, dataset: DrugDataset) -> Path:
        """Save dataset to disk."""
        path = self.layout.dataset_path(dataset.asset.slug)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dataset.model_dump_json(indent=2))
        return path

    def load(self, slug: str) -> DrugDataset:
        """Load dataset from disk."""
        path = self.layout.dataset_path(slug)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {slug}")
        data = json.loads(path.read_text())
        return DrugDataset(**data)

    def exists(self, slug: str) -> bool:
        """Check if dataset exists."""
        return self.layout.dataset_path(slug).exists()

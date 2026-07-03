"""Asset configuration storage."""

import json
from pathlib import Path

from trial_data.models.asset import Asset
from trial_data.storage.layout import StorageLayout


class AssetStorage:
    """Storage operations for asset configurations."""

    def __init__(self, layout: StorageLayout):
        self.layout = layout

    def save(self, asset: Asset) -> Path:
        """Save asset configuration to disk."""
        path = self.layout.asset_config(asset.slug)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(asset.model_dump_json(indent=2))
        return path

    def load(self, slug: str) -> Asset:
        """Load asset configuration from disk."""
        path = self.layout.asset_config(slug)
        if not path.exists():
            raise FileNotFoundError(f"Asset not found: {slug}")
        data = json.loads(path.read_text())
        return Asset(**data)

    def exists(self, slug: str) -> bool:
        """Check if asset exists."""
        return self.layout.asset_config(slug).exists()

    def list_all(self) -> list[Asset]:
        """List all assets."""
        slugs = self.layout.list_assets()
        return [self.load(slug) for slug in slugs]

    def delete(self, slug: str) -> None:
        """Delete asset configuration."""
        path = self.layout.asset_config(slug)
        if path.exists():
            path.unlink()

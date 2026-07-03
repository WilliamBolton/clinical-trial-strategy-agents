"""Immutable raw fetch storage with URL dedup index."""

import json
import logging
from datetime import datetime
from pathlib import Path

from trial_data.models.provenance import ContentHash, RawFetch
from trial_data.storage.layout import StorageLayout

logger = logging.getLogger(__name__)


class RawStorage:
    """
    Immutable, content-addressed storage for raw fetches.

    Files are stored as:
    data/raw/<slug>/<YYYY-MM-DD>/<source_type>/<content_hash>.json

    The .json wrapper contains provenance; raw content is base64 encoded.
    """

    def __init__(self, layout: StorageLayout):
        self.layout = layout

    def store(
        self,
        slug: str,
        raw_fetch: RawFetch,
    ) -> tuple[Path, bool]:
        """
        Store raw content with provenance.

        Returns (path, is_duplicate).
        """
        # Hash the actual content being stored, not the provenance's source
        # page hash. When collectors extract individual items from a search
        # results page, the provenance hash is the same for all items on that
        # page. Using the actual content hash ensures each item gets its own
        # unique storage path.
        content_hash = ContentHash.from_bytes(raw_fetch.content).digest
        path = self.layout.raw_fetch_path(
            slug=slug,
            content_hash=content_hash,
            date=raw_fetch.provenance.fetched_at,
            source_type=raw_fetch.source_type,
        )

        # Check for duplicate
        is_duplicate = path.exists()

        if not is_duplicate:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(raw_fetch.to_storage_dict(), indent=2))

        return path, is_duplicate

    def load(self, path: Path) -> RawFetch:
        """Load a raw fetch from disk."""
        data = json.loads(path.read_text())
        return RawFetch.from_storage_dict(data)

    def exists_by_hash(self, slug: str, content_hash: str) -> bool:
        """
        Check if content with given hash exists.

        Note: This checks only today's partition. For full dedup,
        use the DeduplicationIndex.
        """
        path = self.layout.raw_fetch_path(slug, content_hash)
        return path.exists()

    def list_fetches(self, slug: str, date: datetime | None = None) -> list[Path]:
        """List all raw fetch files for an asset (optionally filtered by date)."""
        if date:
            date_dir = self.layout.raw_date_dir(slug, date)
            if not date_dir.exists():
                return []
            return list(date_dir.rglob("*.json"))

        # All dates
        raw_dir = self.layout.raw_slug_dir(slug)
        if not raw_dir.exists():
            return []
        return list(raw_dir.rglob("*.json"))

    def get_fetch_count(self, slug: str) -> int:
        """Get total number of raw fetches for an asset."""
        return len(self.list_fetches(slug))

    # ── URL dedup index ──────────────────────────────────────────────

    def build_url_index(self, slug: str) -> dict[str, str]:
        """Build a URL→content_hash index from existing raw storage.

        Scans all stored raw fetches and extracts the source URL from
        each provenance record. Returns a dict mapping URL → content
        hash so collectors can skip URLs they've already downloaded.
        """
        index: dict[str, str] = {}
        index_path = self._url_index_path(slug)

        # Try loading cached index first
        if index_path.exists():
            try:
                index = json.loads(index_path.read_text())
                return index
            except (json.JSONDecodeError, OSError):
                pass

        # Build from raw files
        for path in self.list_fetches(slug):
            try:
                wrapper = json.loads(path.read_text())
                prov = wrapper.get("provenance", {})
                url = prov.get("url", "")
                content_hash = prov.get("content_hash", "")
                if url and content_hash:
                    index[url] = content_hash
            except (json.JSONDecodeError, OSError):
                continue

        # Cache the index
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(index))
        logger.info(
            "Built URL index for %s: %d URLs", slug, len(index),
        )

        return index

    def has_url(self, slug: str, url: str) -> bool:
        """Check if a URL has already been fetched and stored."""
        index = self.build_url_index(slug)
        return url in index

    def invalidate_url_index(self, slug: str) -> None:
        """Delete the cached URL index (call after new fetches)."""
        path = self._url_index_path(slug)
        if path.exists():
            path.unlink()

    def _url_index_path(self, slug: str) -> Path:
        return self.layout.cache_dir() / "url_index" / f"{slug}.json"

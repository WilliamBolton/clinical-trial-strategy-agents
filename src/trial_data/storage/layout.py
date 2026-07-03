"""Storage layout and path resolution."""

from datetime import datetime
from pathlib import Path


class StorageLayout:
    """
    Centralized path resolution for the storage layout.

    Layout:
        project_root/
        ├── assets/<slug>/asset.json
        └── data/
            ├── raw/<slug>/<YYYY-MM-DD>/<source_type>/<hash>.json
            ├── normalized/<slug>/trials/<nct_id>.json
            ├── evidence/<slug>/<evidence_type>/<evidence_id>.json
            ├── events/<slug>/<event_id>.json
            ├── events/<slug>/_log.json
            ├── derived/<slug>/graph.json
            ├── derived/<slug>/lineage.json
            └── cache/
                ├── dedup.db
                └── extractions/<type>/<key>.json
    """

    def __init__(self, base_path: Path | str | None = None):
        """Initialize with base path (defaults to current directory)."""
        if base_path is None:
            base_path = Path.cwd()
        self.base = Path(base_path)

    # Asset paths
    def assets_dir(self) -> Path:
        """Root assets directory."""
        return self.base / "assets"

    def asset_dir(self, slug: str) -> Path:
        """Directory for a specific asset."""
        return self.assets_dir() / slug

    def asset_config(self, slug: str) -> Path:
        """Asset configuration file."""
        return self.asset_dir(slug) / "asset.json"

    # Raw data paths
    def raw_dir(self) -> Path:
        """Root raw data directory."""
        return self.base / "data" / "raw"

    def raw_slug_dir(self, slug: str) -> Path:
        """Raw data directory for an asset."""
        return self.raw_dir() / slug

    def raw_date_dir(self, slug: str, date: datetime | None = None) -> Path:
        """Raw data directory for a specific date."""
        if date is None:
            date = datetime.utcnow()
        date_str = date.strftime("%Y-%m-%d")
        return self.raw_slug_dir(slug) / date_str

    def raw_fetch_path(
        self,
        slug: str,
        content_hash: str,
        date: datetime | None = None,
        source_type: str | None = None,
    ) -> Path:
        """Path for a raw fetch file, organized by source type."""
        date_dir = self.raw_date_dir(slug, date)
        if source_type:
            return date_dir / source_type / f"{content_hash}.json"
        # Legacy fallback: hash-prefix partitioning
        prefix = content_hash[:2]
        return date_dir / prefix / f"{content_hash}.json"

    # Normalized data paths
    def normalized_dir(self) -> Path:
        """Root normalized data directory."""
        return self.base / "data" / "normalized"

    def trials_dir(self, slug: str) -> Path:
        """Trials directory for an asset."""
        return self.normalized_dir() / slug / "trials"

    def trial_path(self, slug: str, nct_id: str) -> Path:
        """Path for a normalized trial file."""
        return self.trials_dir(slug) / f"{nct_id}.json"

    # Evidence paths
    def evidence_dir(self) -> Path:
        """Root evidence directory."""
        return self.base / "data" / "evidence"

    def evidence_slug_dir(self, slug: str) -> Path:
        """Evidence directory for an asset."""
        return self.evidence_dir() / slug

    def evidence_path(
        self,
        slug: str,
        evidence_id: str,
        evidence_type: str | None = None,
    ) -> Path:
        """Path for an evidence file, optionally in a type subdirectory."""
        base = self.evidence_slug_dir(slug)
        if evidence_type:
            return base / evidence_type / f"{evidence_id}.json"
        return base / f"{evidence_id}.json"

    def evidence_outcomes_path(self, slug: str, evidence_id: str) -> Path:
        """Path for extracted outcomes from evidence."""
        return self.evidence_slug_dir(slug) / f"{evidence_id}_outcomes.json"

    def evidence_rationales_path(self, slug: str, evidence_id: str) -> Path:
        """Path for extracted rationales from evidence."""
        return self.evidence_slug_dir(slug) / f"{evidence_id}_rationales.json"

    def evidence_index_path(self, slug: str) -> Path:
        """Path for the evidence index file."""
        return self.evidence_slug_dir(slug) / "_index.json"

    # Event paths
    def events_dir(self) -> Path:
        """Root events directory."""
        return self.base / "data" / "events"

    def events_slug_dir(self, slug: str) -> Path:
        """Events directory for an asset."""
        return self.events_dir() / slug

    def event_path(self, slug: str, event_id: str) -> Path:
        """Path for an individual event file."""
        return self.events_slug_dir(slug) / f"{event_id}.json"

    def event_log_path(self, slug: str) -> Path:
        """Path for the event log file."""
        return self.events_slug_dir(slug) / "_log.json"

    # Derived data paths
    def derived_dir(self) -> Path:
        """Root derived data directory."""
        return self.base / "data" / "derived"

    def derived_slug_dir(self, slug: str) -> Path:
        """Derived data directory for an asset."""
        return self.derived_dir() / slug

    def graph_path(self, slug: str) -> Path:
        """Path for the asset graph."""
        return self.derived_slug_dir(slug) / "graph.json"

    def lineage_path(self, slug: str) -> Path:
        """Path for the lineage data."""
        return self.derived_slug_dir(slug) / "lineage.json"

    def enriched_lineage_path(self, slug: str) -> Path:
        """Path for enriched lineage data."""
        return self.derived_slug_dir(slug) / "lineage_v2.json"

    def agentic_lineage_path(self, slug: str) -> Path:
        """Path for agentic lineage data."""
        return self.derived_slug_dir(slug) / "lineage_agentic.json"

    def snapshots_dir(self, slug: str) -> Path:
        """Snapshots directory for competitive landscape and timeline diffing."""
        return self.derived_slug_dir(slug) / "snapshots"

    def trial_outcomes_path(self, slug: str) -> Path:
        """Path for aggregated trial outcomes (merged from all sources)."""
        return self.derived_slug_dir(slug) / "trial_outcomes.json"

    def revenue_path(self, slug: str) -> Path:
        """Path for extracted revenue data."""
        return self.derived_slug_dir(slug) / "revenue.json"

    def stock_prices_path(self, slug: str) -> Path:
        """Path for stock price history."""
        return self.derived_slug_dir(slug) / "stock_prices.json"

    def guidelines_path(self, slug: str) -> Path:
        """Path for extracted clinical guideline entries."""
        return self.derived_slug_dir(slug) / "guidelines.json"

    # Processed data paths
    def processed_dir(self) -> Path:
        """Root processed data directory."""
        return self.base / "data" / "processed"

    def processed_slug_dir(self, slug: str) -> Path:
        """Processed data directory for an asset."""
        return self.processed_dir() / slug

    def dataset_path(self, slug: str) -> Path:
        """Path for the combined dataset file."""
        return self.processed_slug_dir(slug) / "dataset.json"

    # Cache paths
    def cache_dir(self) -> Path:
        """Root cache directory."""
        return self.base / "data" / "cache"

    def dedup_db_path(self) -> Path:
        """Path for deduplication SQLite database."""
        return self.cache_dir() / "dedup.db"

    def extraction_cache_dir(self, extraction_type: str) -> Path:
        """Cache directory for LLM extractions."""
        return self.cache_dir() / "extractions" / extraction_type

    def seer_cache_dir(self) -> Path:
        """Cache directory for SEER cancer epidemiology data."""
        return self.cache_dir() / "seer"

    def dataset_cache_dir(self) -> Path:
        """Cache directory for downloaded external datasets (CTO, TrialPanorama, TrialBench)."""
        return self.cache_dir() / "datasets"

    # Evaluation cache paths
    def eval_cache_dir(self) -> Path:
        """Cache directory for evaluation datasets."""
        return self.cache_dir() / "eval"

    def cto_cache_path(self) -> Path:
        """Path for cached CTO linkage data (JSON, post-download)."""
        return self.eval_cache_dir() / "cto_linkage.json"

    # Utility methods
    def ensure_dirs(self, slug: str) -> None:
        """Ensure all directories exist for an asset."""
        dirs = [
            self.asset_dir(slug),
            self.raw_slug_dir(slug),
            self.trials_dir(slug),
            self.evidence_slug_dir(slug),
            self.events_slug_dir(slug),
            self.derived_slug_dir(slug),
            self.processed_slug_dir(slug),
            self.cache_dir(),
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def list_assets(self) -> list[str]:
        """List all asset slugs."""
        assets_dir = self.assets_dir()
        if not assets_dir.exists():
            return []
        return [d.name for d in assets_dir.iterdir() if d.is_dir() and (d / "asset.json").exists()]

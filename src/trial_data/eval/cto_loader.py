"""Download, parse, and cache CTO linkage data from HuggingFace.

The CTO dataset (chufangao/CTO) contains ~142K linkage rows connecting
clinical trials to their next-phase successors using PubMedBERT embeddings
+ cross-encoder reranking.

CTO's "connected next phase" column lists next-phase trials linked to the
row's trial. Direction: row=source (earlier) → linked=target (later).
This matches our forward convention: source=earlier → target=later.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

CTO_PARQUET_URL = (
    "https://huggingface.co/api/datasets/chufangao/CTO"
    "/parquet/linkage/test/0.parquet"
)


class CTOEdge(BaseModel):
    """A single CTO linkage edge (direction-normalized: source=earlier, target=later)."""

    model_config = ConfigDict(extra="forbid")

    source_nct_id: str  # Earlier-phase trial (the CTO row's nctid)
    target_nct_id: str  # Later-phase trial (from "connected next phase")
    cross_encoder_score: float | None = None  # None for weak links
    is_strong: bool  # True = connected_next_phase, False = weakly_connected


class CTOLinkageCache(BaseModel):
    """Cached CTO linkage data, direction-normalized."""

    model_config = ConfigDict(extra="forbid")

    downloaded_at: str
    total_rows: int
    edge_count: int
    edges: list[CTOEdge]


def _require_pandas():
    """Raise a helpful error if pandas/pyarrow are not installed."""
    try:
        import pandas  # noqa: F401
    except ImportError:
        raise ImportError(
            "pandas and pyarrow are required for CTO evaluation. "
            "Install with: uv sync --extra analysis"
        ) from None


def _parse_link_list(raw: str | list | None) -> list[dict]:
    """Parse connected_next_phase or weakly_connected_next_phase column value.

    Values may be JSON strings, Python literal lists, or already-parsed lists.
    Each entry is {"trial": "NCTxxxxxxxx", "cross_encoder_score": float}.
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw or raw == "[]":
            return []
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            # Try as Python literal (single quotes)
            try:
                import ast

                parsed = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                logger.warning("Could not parse CTO link list: %.100s", raw)
                return []
    else:
        parsed = raw

    if not isinstance(parsed, list):
        return []
    return parsed


def _extract_edges_from_row(
    nctid: str,
    connected: str | list | None,
    weakly_connected: str | list | None,
) -> list[CTOEdge]:
    """Extract edges from a single CTO row.

    CTO's "connected next phase" column lists trials in the *next* phase
    that are connected to this row's trial. So the row's nctid is the
    earlier (source) trial and the linked trials are later (target).
    """
    edges: list[CTOEdge] = []

    for entry in _parse_link_list(connected):
        next_id = entry.get("trial") if isinstance(entry, dict) else None
        if not next_id:
            continue
        score = entry.get("cross_encoder_score")
        edges.append(
            CTOEdge(
                source_nct_id=nctid,
                target_nct_id=next_id,
                cross_encoder_score=float(score) if score is not None else None,
                is_strong=True,
            )
        )

    for entry in _parse_link_list(weakly_connected):
        next_id = entry.get("trial") if isinstance(entry, dict) else None
        if not next_id:
            continue
        edges.append(
            CTOEdge(
                source_nct_id=nctid,
                target_nct_id=next_id,
                cross_encoder_score=None,
                is_strong=False,
            )
        )

    return edges


def _download_and_parse() -> CTOLinkageCache:
    """Download CTO linkage Parquet from HuggingFace and parse into edges."""
    import pandas as pd

    _require_pandas()

    import httpx

    logger.info("Downloading CTO linkage data from HuggingFace...")
    with httpx.Client(
        follow_redirects=True,
        timeout=120.0,
        headers={"User-Agent": "TrialTimelinesBot/1.0 (research)"},
    ) as client:
        resp = client.get(CTO_PARQUET_URL)
        resp.raise_for_status()

    df = pd.read_parquet(BytesIO(resp.content))
    total_rows = len(df)
    logger.info("Downloaded %d CTO linkage rows", total_rows)

    all_edges: list[CTOEdge] = []
    for _, row in df.iterrows():
        nctid = row.get("nctid")
        if not nctid or not isinstance(nctid, str):
            continue
        edges = _extract_edges_from_row(
            nctid=nctid,
            connected=row.get("connected next phase"),
            weakly_connected=row.get("weakly connected next phase"),
        )
        all_edges.extend(edges)

    # Deduplicate by (source, target, is_strong)
    seen: set[tuple[str, str, bool]] = set()
    deduped: list[CTOEdge] = []
    for e in all_edges:
        key = (e.source_nct_id, e.target_nct_id, e.is_strong)
        if key not in seen:
            seen.add(key)
            deduped.append(e)

    logger.info("Parsed %d unique CTO edges from %d rows", len(deduped), total_rows)

    return CTOLinkageCache(
        downloaded_at=datetime.now(UTC).isoformat(),
        total_rows=total_rows,
        edge_count=len(deduped),
        edges=deduped,
    )


def load_cto_edges(
    cache_path: Path,
    nct_ids: set[str] | None = None,
    force_download: bool = False,
) -> list[CTOEdge]:
    """Load CTO linkage edges, downloading and caching if needed.

    Parameters
    ----------
    cache_path:
        Path to the JSON cache file (from StorageLayout.cto_cache_path()).
    nct_ids:
        If provided, filter to edges where BOTH source and target are in this set.
    force_download:
        Re-download even if cache exists.

    Returns
    -------
    List of CTOEdge objects, direction-normalized (source=earlier, target=later).
    """
    if cache_path.exists() and not force_download:
        logger.info("Loading CTO data from cache: %s", cache_path)
        cache = CTOLinkageCache.model_validate_json(cache_path.read_text())
    else:
        _require_pandas()
        cache = _download_and_parse()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(cache.model_dump_json(indent=2))
        logger.info("Cached CTO data to %s", cache_path)

    edges = cache.edges

    if nct_ids is not None:
        edges = [
            e for e in edges
            if e.source_nct_id in nct_ids and e.target_nct_id in nct_ids
        ]
        logger.info(
            "Filtered to %d CTO edges (both endpoints in %d trial set)",
            len(edges),
            len(nct_ids),
        )

    return edges


def filter_edges(
    edges: list[CTOEdge],
    strong_only: bool = False,
) -> list[CTOEdge]:
    """Filter CTO edges by strength."""
    if strong_only:
        return [e for e in edges if e.is_strong]
    return edges


EdgeSet = set[tuple[str, str]]


def to_edge_set(edges: list[CTOEdge]) -> EdgeSet:
    """Convert CTO edges to a set of (source, target) tuples."""
    return {(e.source_nct_id, e.target_nct_id) for e in edges}

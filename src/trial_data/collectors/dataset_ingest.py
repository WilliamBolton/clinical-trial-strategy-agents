"""Ingest trial outcome data from external HuggingFace datasets.

Supports three datasets:
- CTO (chufangao/CTO): outcome labels, stock movements, sentiment for 125K+ trials
- TrialPanorama (TrialPanorama/TrialPanorama-database): 4.47M result rows, 525K outcomes,
  adverse events, endpoints for 1.33M studies
- TrialBench (araag2/TrialBench): approval outcomes, mortality, SAE rates, failure reasons

Each dataset is downloaded once and cached locally as Parquet. Subsequent calls
filter the cached data to the requested NCT IDs.
"""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ── HuggingFace Parquet URLs ──

CTO_OUTCOME_URL = (
    "https://huggingface.co/api/datasets/chufangao/CTO"
    "/parquet/linkage/test/0.parquet"
)

# TrialPanorama: split is "all", each table has 2 parquet files
_TP_BASE = (
    "https://huggingface.co/api/datasets/TrialPanorama/TrialPanorama-database"
    "/parquet"
)
TRIALPANORAMA_RESULTS_URLS = [
    f"{_TP_BASE}/results/all/0.parquet",
    f"{_TP_BASE}/results/all/1.parquet",
]
TRIALPANORAMA_OUTCOMES_URLS = [
    f"{_TP_BASE}/outcomes/all/0.parquet",
    f"{_TP_BASE}/outcomes/all/1.parquet",
]
TRIALPANORAMA_AE_URLS = [
    f"{_TP_BASE}/adverse_events/all/0.parquet",
    f"{_TP_BASE}/adverse_events/all/1.parquet",
]

# TrialBench: correct subset names
_TB_BASE = (
    "https://huggingface.co/api/datasets/araag2/TrialBench/parquet"
)
TRIALBENCH_APPROVAL_URL = f"{_TB_BASE}/trial_approval_prediction_source/train/0.parquet"
TRIALBENCH_SAE_URL = f"{_TB_BASE}/adverse_event_prediction_source/train/0.parquet"
TRIALBENCH_MORTALITY_URL = f"{_TB_BASE}/mortality_rate_prediction_source/train/0.parquet"


def _require_pandas():
    try:
        import pandas  # noqa: F401
    except ImportError:
        raise ImportError(
            "pandas and pyarrow are required for dataset ingestion. "
            "Install with: uv sync --extra analysis"
        ) from None


def _download_parquet_multi(
    urls: list[str], cache_path: Path, force: bool = False
) -> Any:
    """Download multiple parquet files and concat into one DataFrame."""
    import pandas as pd

    if cache_path.exists() and not force:
        logger.info("Loading cached dataset: %s", cache_path)
        return pd.read_parquet(cache_path)

    import httpx

    dfs = []
    for url in urls:
        logger.info("Downloading dataset from %s ...", url)
        with httpx.Client(
            follow_redirects=True,
            timeout=300.0,
            headers={"User-Agent": "TrialTimelinesBot/1.0 (research)"},
        ) as client:
            resp = client.get(url)
            resp.raise_for_status()
        dfs.append(pd.read_parquet(BytesIO(resp.content)))

    df = pd.concat(dfs, ignore_index=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path)
    logger.info("Cached %d rows to %s", len(df), cache_path)
    return df


def _download_parquet(url: str, cache_path: Path, force: bool = False) -> Any:
    """Download a Parquet file from HuggingFace and cache locally."""
    import pandas as pd

    if cache_path.exists() and not force:
        logger.info("Loading cached dataset: %s", cache_path)
        return pd.read_parquet(cache_path)

    import httpx

    logger.info("Downloading dataset from %s ...", url)
    with httpx.Client(
        follow_redirects=True,
        timeout=300.0,
        headers={"User-Agent": "TrialTimelinesBot/1.0 (research)"},
    ) as client:
        resp = client.get(url)
        resp.raise_for_status()

    df = pd.read_parquet(BytesIO(resp.content))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path)
    logger.info("Cached %d rows to %s", len(df), cache_path)
    return df


def _safe_float(val) -> float | None:
    """Convert a value to float, returning None if not possible."""
    if val is None:
        return None
    try:
        import math

        f = float(val)
        return None if math.isnan(f) else f
    except (ValueError, TypeError):
        return None


def _safe_str(val) -> str | None:
    """Convert to string, returning None for NaN/None."""
    if val is None:
        return None
    s = str(val)
    return None if s in ("nan", "None", "") else s


class DatasetIngestor:
    """Ingest outcome data from CTO, TrialPanorama, and TrialBench datasets."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ── CTO ──

    def ingest_cto_outcomes(
        self,
        nct_ids: set[str] | None = None,
        force_download: bool = False,
    ) -> dict[str, dict]:
        """Ingest CTO outcome labels, stock movements, and sentiment.

        Returns dict mapping NCT ID to outcome data:
        {nct_id: {outcome, phase, confidence, stock_movement_pct, news_sentiment, ...}}
        """
        from trial_data.models.extraction import TrialOutcomeLabel

        _require_pandas()
        cache_path = self.cache_dir / "cto_linkage.parquet"
        df = _download_parquet(CTO_OUTCOME_URL, cache_path, force=force_download)

        logger.info("CTO dataset: %d rows, columns: %s", len(df), list(df.columns))

        results: dict[str, TrialOutcomeLabel] = {}
        for _, row in df.iterrows():
            nctid = row.get("nctid")
            if not nctid or not isinstance(nctid, str):
                continue
            if nct_ids is not None and nctid not in nct_ids:
                continue

            outcome = _safe_str(row.get("outcome")) or "unknown"
            phase = _safe_str(row.get("phase"))

            results[nctid] = TrialOutcomeLabel(
                nct_id=nctid,
                outcome=outcome,
                phase=phase,
                source="cto",
                confidence=_safe_float(row.get("confidence")),
                failure_reason=_safe_str(row.get("failure_reason")),
                stock_movement_pct=_safe_float(row.get("stock_movement")),
                news_sentiment=_safe_float(row.get("sentiment")),
            )

        logger.info("CTO: ingested outcomes for %d trials", len(results))
        return results

    # ── TrialPanorama ──

    def ingest_trialpanorama_results(
        self,
        nct_ids: set[str] | None = None,
        force_download: bool = False,
    ) -> dict[str, list[dict]]:
        """Ingest TrialPanorama results table (4.47M rows).

        Returns dict mapping NCT ID to list of result dicts.
        """
        _require_pandas()
        cache_path = self.cache_dir / "trialpanorama_results.parquet"
        df = _download_parquet_multi(TRIALPANORAMA_RESULTS_URLS, cache_path, force=force_download)

        logger.info("TrialPanorama results: %d rows, columns: %s", len(df), list(df.columns))

        # Filter to our NCT IDs for efficiency
        nct_col = None
        for candidate in ("nct_id", "nctid", "NCTId", "study_id"):
            if candidate in df.columns:
                nct_col = candidate
                break

        if nct_col is None:
            logger.warning(
                "TrialPanorama results: no NCT ID column found in %s", list(df.columns)
            )
            return {}

        if nct_ids is not None:
            df = df[df[nct_col].isin(nct_ids)]

        results: dict[str, list[dict]] = {}
        for _, row in df.iterrows():
            nctid = str(row[nct_col])
            entry = {k: _safe_str(v) for k, v in row.to_dict().items() if k != nct_col}
            results.setdefault(nctid, []).append(entry)

        logger.info("TrialPanorama results: ingested for %d trials", len(results))
        return results

    def ingest_trialpanorama_adverse_events(
        self,
        nct_ids: set[str] | None = None,
        force_download: bool = False,
    ) -> dict[str, list[dict]]:
        """Ingest TrialPanorama adverse events table.

        Returns dict mapping NCT ID to list of AE dicts.
        """
        from trial_data.models.extraction import AdverseEventEntry

        _require_pandas()
        cache_path = self.cache_dir / "trialpanorama_adverse_events.parquet"
        df = _download_parquet_multi(TRIALPANORAMA_AE_URLS, cache_path, force=force_download)

        logger.info("TrialPanorama AEs: %d rows, columns: %s", len(df), list(df.columns))

        nct_col = None
        for candidate in ("nct_id", "nctid", "NCTId", "study_id"):
            if candidate in df.columns:
                nct_col = candidate
                break

        if nct_col is None:
            logger.warning(
                "TrialPanorama AEs: no NCT ID column found in %s", list(df.columns)
            )
            return {}

        if nct_ids is not None:
            df = df[df[nct_col].isin(nct_ids)]

        results: dict[str, list[AdverseEventEntry]] = {}
        for _, row in df.iterrows():
            nctid = str(row[nct_col])
            ae = AdverseEventEntry(
                nct_id=nctid,
                event_term=_safe_str(row.get("event_term", row.get("term", ""))) or "",
                soc_term=_safe_str(row.get("soc_term", row.get("organ_system"))),
                grade=_safe_str(row.get("grade", row.get("severity"))),
                count=int(row["count"]) if "count" in row and row["count"] is not None else None,
                frequency=_safe_float(row.get("frequency", row.get("rate"))),
                source="trialpanorama",
            )
            results.setdefault(nctid, []).append(ae)

        logger.info("TrialPanorama AEs: ingested for %d trials", len(results))
        return results

    def ingest_trialpanorama_outcomes(
        self,
        nct_ids: set[str] | None = None,
        force_download: bool = False,
    ) -> dict[str, list[dict]]:
        """Ingest TrialPanorama outcomes table (525K rows).

        Returns dict mapping NCT ID to list of outcome dicts.
        """
        _require_pandas()
        cache_path = self.cache_dir / "trialpanorama_outcomes.parquet"
        df = _download_parquet_multi(TRIALPANORAMA_OUTCOMES_URLS, cache_path, force=force_download)

        logger.info("TrialPanorama outcomes: %d rows, columns: %s", len(df), list(df.columns))

        nct_col = None
        for candidate in ("nct_id", "nctid", "NCTId", "study_id"):
            if candidate in df.columns:
                nct_col = candidate
                break

        if nct_col is None:
            logger.warning(
                "TrialPanorama outcomes: no NCT ID column found in %s", list(df.columns)
            )
            return {}

        if nct_ids is not None:
            df = df[df[nct_col].isin(nct_ids)]

        results: dict[str, list[dict]] = {}
        for _, row in df.iterrows():
            nctid = str(row[nct_col])
            entry = {k: _safe_str(v) for k, v in row.to_dict().items() if k != nct_col}
            results.setdefault(nctid, []).append(entry)

        logger.info("TrialPanorama outcomes: ingested for %d trials", len(results))
        return results

    # ── TrialBench ──

    def ingest_trialbench_outcomes(
        self,
        nct_ids: set[str] | None = None,
        force_download: bool = False,
    ) -> dict[str, dict]:
        """Ingest TrialBench approval outcomes, SAE rates, and mortality.

        Returns dict mapping NCT ID to merged outcome data.
        """
        _require_pandas()

        outcomes: dict[str, dict] = {}

        # Approval prediction dataset
        try:
            cache_path = self.cache_dir / "trialbench_approval.parquet"
            df = _download_parquet(TRIALBENCH_APPROVAL_URL, cache_path, force=force_download)
            logger.info("TrialBench approval: %d rows, columns: %s", len(df), list(df.columns))

            nct_col = None
            for candidate in ("nct_id", "nctid", "NCTId", "study_id"):
                if candidate in df.columns:
                    nct_col = candidate
                    break

            if nct_col:
                if nct_ids is not None:
                    df = df[df[nct_col].isin(nct_ids)]
                for _, row in df.iterrows():
                    nctid = str(row[nct_col])
                    entry = outcomes.setdefault(nctid, {"nct_id": nctid, "source": "trialbench"})
                    entry["approval_outcome"] = _safe_str(row.get("label", row.get("outcome")))
                    entry["failure_reason"] = _safe_str(row.get("failure_reason"))
        except Exception:
            logger.warning("Failed to load TrialBench approval dataset", exc_info=True)

        # SAE prediction dataset
        try:
            cache_path = self.cache_dir / "trialbench_sae.parquet"
            df = _download_parquet(TRIALBENCH_SAE_URL, cache_path, force=force_download)
            logger.info("TrialBench SAE: %d rows, columns: %s", len(df), list(df.columns))

            nct_col = None
            for candidate in ("nct_id", "nctid", "NCTId", "study_id"):
                if candidate in df.columns:
                    nct_col = candidate
                    break

            if nct_col:
                if nct_ids is not None:
                    df = df[df[nct_col].isin(nct_ids)]
                for _, row in df.iterrows():
                    nctid = str(row[nct_col])
                    entry = outcomes.setdefault(nctid, {"nct_id": nctid, "source": "trialbench"})
                    entry["sae_rate"] = _safe_float(row.get("label", row.get("sae_rate")))
        except Exception:
            logger.warning("Failed to load TrialBench SAE dataset", exc_info=True)

        # Mortality prediction dataset
        try:
            cache_path = self.cache_dir / "trialbench_mortality.parquet"
            df = _download_parquet(TRIALBENCH_MORTALITY_URL, cache_path, force=force_download)
            logger.info("TrialBench mortality: %d rows, columns: %s", len(df), list(df.columns))

            nct_col = None
            for candidate in ("nct_id", "nctid", "NCTId", "study_id"):
                if candidate in df.columns:
                    nct_col = candidate
                    break

            if nct_col:
                if nct_ids is not None:
                    df = df[df[nct_col].isin(nct_ids)]
                for _, row in df.iterrows():
                    nctid = str(row[nct_col])
                    entry = outcomes.setdefault(nctid, {"nct_id": nctid, "source": "trialbench"})
                    entry["mortality_rate"] = _safe_float(
                        row.get("label", row.get("mortality_rate"))
                    )
        except Exception:
            logger.warning("Failed to load TrialBench mortality dataset", exc_info=True)

        logger.info("TrialBench: ingested outcomes for %d trials", len(outcomes))
        return outcomes

    # ── Convenience: ingest all ──

    def ingest_all(
        self,
        nct_ids: set[str] | None = None,
        force_download: bool = False,
    ) -> dict[str, dict]:
        """Ingest all datasets and return a merged dict of NCT ID → outcome data.

        The merged dict for each NCT ID contains keys from all available sources:
        - cto_outcome, cto_phase, stock_movement_pct, news_sentiment (from CTO)
        - trialpanorama_results, trialpanorama_outcomes, adverse_events (from TrialPanorama)
        - approval_outcome, sae_rate, mortality_rate, failure_reason (from TrialBench)
        """
        merged: dict[str, dict] = {}

        # CTO outcomes
        try:
            cto = self.ingest_cto_outcomes(nct_ids, force_download)
            for nctid, label in cto.items():
                entry = merged.setdefault(nctid, {"nct_id": nctid, "sources": []})
                entry["sources"].append("cto")
                entry["cto_outcome"] = label.outcome
                entry["cto_phase"] = label.phase
                entry["stock_movement_pct"] = label.stock_movement_pct
                entry["news_sentiment"] = label.news_sentiment
                entry["cto_confidence"] = label.confidence
        except Exception:
            logger.warning("Failed to ingest CTO outcomes", exc_info=True)

        # TrialPanorama results
        try:
            tp_results = self.ingest_trialpanorama_results(nct_ids, force_download)
            for nctid, results_list in tp_results.items():
                entry = merged.setdefault(nctid, {"nct_id": nctid, "sources": []})
                if "trialpanorama" not in entry["sources"]:
                    entry["sources"].append("trialpanorama")
                entry["trialpanorama_results"] = results_list
        except Exception:
            logger.warning("Failed to ingest TrialPanorama results", exc_info=True)

        # TrialPanorama outcomes
        try:
            tp_outcomes = self.ingest_trialpanorama_outcomes(nct_ids, force_download)
            for nctid, outcomes_list in tp_outcomes.items():
                entry = merged.setdefault(nctid, {"nct_id": nctid, "sources": []})
                if "trialpanorama" not in entry["sources"]:
                    entry["sources"].append("trialpanorama")
                entry["trialpanorama_outcomes"] = outcomes_list
        except Exception:
            logger.warning("Failed to ingest TrialPanorama outcomes", exc_info=True)

        # TrialPanorama adverse events
        try:
            tp_aes = self.ingest_trialpanorama_adverse_events(nct_ids, force_download)
            for nctid, ae_list in tp_aes.items():
                entry = merged.setdefault(nctid, {"nct_id": nctid, "sources": []})
                if "trialpanorama" not in entry["sources"]:
                    entry["sources"].append("trialpanorama")
                entry["adverse_events"] = [ae.model_dump() for ae in ae_list]
        except Exception:
            logger.warning("Failed to ingest TrialPanorama adverse events", exc_info=True)

        # TrialBench outcomes
        try:
            tb = self.ingest_trialbench_outcomes(nct_ids, force_download)
            for nctid, tb_data in tb.items():
                entry = merged.setdefault(nctid, {"nct_id": nctid, "sources": []})
                entry["sources"].append("trialbench")
                entry.update({k: v for k, v in tb_data.items() if k not in ("nct_id", "source")})
        except Exception:
            logger.warning("Failed to ingest TrialBench outcomes", exc_info=True)

        logger.info(
            "Dataset ingestion complete: %d trials with data from %d sources",
            len(merged),
            len({s for e in merged.values() for s in e.get("sources", [])}),
        )
        return merged

"""Tests for CTO data loader — no live downloads."""

import json

from trial_data.eval.cto_loader import (
    CTOEdge,
    CTOLinkageCache,
    _extract_edges_from_row,
    _parse_link_list,
)


class TestParseLinkList:
    def test_json_string(self):
        raw = json.dumps([{"trial": "NCT001", "cross_encoder_score": 0.8}])
        result = _parse_link_list(raw)
        assert len(result) == 1
        assert result[0]["trial"] == "NCT001"

    def test_already_parsed_list(self):
        raw = [{"trial": "NCT001", "cross_encoder_score": 0.5}]
        result = _parse_link_list(raw)
        assert len(result) == 1

    def test_empty_string(self):
        assert _parse_link_list("") == []
        assert _parse_link_list("[]") == []

    def test_none(self):
        assert _parse_link_list(None) == []

    def test_invalid_string(self):
        assert _parse_link_list("not json at all") == []


class TestExtractEdgesFromRow:
    def test_strong_links(self):
        connected = json.dumps([
            {"trial": "NCT_NEXT1", "cross_encoder_score": 0.9},
            {"trial": "NCT_NEXT2", "cross_encoder_score": 0.3},
        ])
        edges = _extract_edges_from_row("NCT_SOURCE", connected, None)

        assert len(edges) == 2
        # Row nctid is source (earlier), linked trials are targets (later)
        assert edges[0].source_nct_id == "NCT_SOURCE"
        assert edges[0].target_nct_id == "NCT_NEXT1"
        assert edges[0].is_strong is True
        assert edges[0].cross_encoder_score == 0.9

        assert edges[1].source_nct_id == "NCT_SOURCE"
        assert edges[1].target_nct_id == "NCT_NEXT2"

    def test_weak_links(self):
        weak = json.dumps([{"trial": "NCT_WEAK", "cross_encoder_score": -0.5}])
        edges = _extract_edges_from_row("NCT_SOURCE", None, weak)

        assert len(edges) == 1
        assert edges[0].source_nct_id == "NCT_SOURCE"
        assert edges[0].target_nct_id == "NCT_WEAK"
        assert edges[0].is_strong is False
        assert edges[0].cross_encoder_score is None

    def test_both_strong_and_weak(self):
        connected = json.dumps([{"trial": "NCT_S", "cross_encoder_score": 0.7}])
        weak = json.dumps([{"trial": "NCT_W", "cross_encoder_score": -0.1}])
        edges = _extract_edges_from_row("NCT_T", connected, weak)

        assert len(edges) == 2
        strong = [e for e in edges if e.is_strong]
        weak_e = [e for e in edges if not e.is_strong]
        assert len(strong) == 1
        assert len(weak_e) == 1

    def test_empty_predecessors(self):
        edges = _extract_edges_from_row("NCT_TARGET", "[]", "[]")
        assert len(edges) == 0

    def test_missing_trial_key(self):
        """Entries without 'trial' key are skipped."""
        connected = json.dumps([{"score": 0.5}])
        edges = _extract_edges_from_row("NCT_TARGET", connected, None)
        assert len(edges) == 0


class TestFilterByNctIds:
    def test_filter_both_endpoints(self):
        """Only edges where both endpoints are in the set should pass."""
        from trial_data.eval.cto_loader import load_cto_edges

        # Create a cache file with known edges
        edges = [
            CTOEdge(source_nct_id="A", target_nct_id="B", is_strong=True),
            CTOEdge(source_nct_id="A", target_nct_id="C", is_strong=True),
            CTOEdge(source_nct_id="C", target_nct_id="D", is_strong=False),
        ]
        cache = CTOLinkageCache(
            downloaded_at="2026-01-01T00:00:00Z",
            total_rows=3,
            edge_count=3,
            edges=edges,
        )

        import tempfile
        from pathlib import Path

        with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
            f.write(cache.model_dump_json())
            cache_path = Path(f.name)

        try:
            # Filter to set {A, B} — only A→B should pass
            result = load_cto_edges(cache_path, nct_ids={"A", "B"})
            assert len(result) == 1
            assert result[0].source_nct_id == "A"
            assert result[0].target_nct_id == "B"

            # Filter to set {A, B, C} — A→B and A→C pass
            result = load_cto_edges(cache_path, nct_ids={"A", "B", "C"})
            assert len(result) == 2

            # No filter — all edges returned
            result = load_cto_edges(cache_path, nct_ids=None)
            assert len(result) == 3
        finally:
            cache_path.unlink()


class TestCacheRoundTrip:
    def test_serialize_deserialize(self):
        edges = [
            CTOEdge(
                source_nct_id="NCT001",
                target_nct_id="NCT002",
                cross_encoder_score=0.85,
                is_strong=True,
            ),
            CTOEdge(
                source_nct_id="NCT003",
                target_nct_id="NCT002",
                cross_encoder_score=None,
                is_strong=False,
            ),
        ]
        cache = CTOLinkageCache(
            downloaded_at="2026-03-13T00:00:00Z",
            total_rows=100,
            edge_count=2,
            edges=edges,
        )

        json_str = cache.model_dump_json()
        restored = CTOLinkageCache.model_validate_json(json_str)

        assert restored.total_rows == 100
        assert restored.edge_count == 2
        assert len(restored.edges) == 2
        assert restored.edges[0].source_nct_id == "NCT001"
        assert restored.edges[1].is_strong is False

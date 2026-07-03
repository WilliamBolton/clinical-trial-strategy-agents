"""Tests for the LLM-powered research collector."""

import json
from unittest.mock import patch

from trial_data.collectors.research import ResearchCollector
from trial_data.collectors.search_backends import SearchBackend
from trial_data.models.evidence import EvidenceType
from trial_data.models.research import (
    CollectionReport,
    ResearchFinding,
    SearchResult,
)

# ── Mock search backend ──────────────────────────────────────────


class MockSearchBackend(SearchBackend):
    """Deterministic search backend that returns canned results."""

    def __init__(self, results: list[SearchResult]):
        self._results = results

    def search(self, query: str, max_results: int = 10) -> list[SearchResult]:
        return self._results

    def name(self) -> str:
        return "mock"

    def close(self) -> None:
        pass


# ── Helpers ───────────────────────────────────────────────────────


def _make_collector(
    search_results: list[SearchResult] | None = None,
) -> ResearchCollector:
    """Create a ResearchCollector with a mock search backend."""
    backend = MockSearchBackend(search_results or [])
    return ResearchCollector(
        search_backend=backend,
        llm_provider="anthropic",
        llm_model="test-model",
    )


def _make_search_result(
    url: str = "https://example.com/article",
    title: str = "Test Article",
    query: str = "test query",
) -> SearchResult:
    return SearchResult(
        url=url,
        title=title,
        snippet="Some snippet text about the drug.",
        source_domain="example.com",
        search_query=query,
        search_backend="mock",
    )


# ── _extract_json ─────────────────────────────────────────────────


class TestExtractJson:
    """Tests for ResearchCollector._extract_json static method."""

    def test_raw_json(self):
        raw = '{"queries": ["q1", "q2"]}'
        assert ResearchCollector._extract_json(raw) == raw

    def test_json_code_block(self):
        text = 'Here are the queries:\n```json\n{"queries": ["q1"]}\n```\nDone.'
        assert ResearchCollector._extract_json(text) == '{"queries": ["q1"]}'

    def test_plain_code_block(self):
        text = 'Result:\n```\n{"key": "value"}\n```\nEnd.'
        assert ResearchCollector._extract_json(text) == '{"key": "value"}'

    def test_whitespace_stripped(self):
        text = '  \n {"queries": []}  \n '
        result = ResearchCollector._extract_json(text)
        assert result == '{"queries": []}'


# ── _parse_queries_response ───────────────────────────────────────


class TestParseQueriesResponse:
    """Tests for ResearchCollector._parse_queries_response."""

    def test_valid_json_with_queries(self):
        collector = _make_collector()
        response = '{"queries": ["osimertinib ASCO", "FLAURA OS data"], "rationale": "gaps"}'
        queries = collector._parse_queries_response(response)

        assert queries == ["osimertinib ASCO", "FLAURA OS data"]

    def test_valid_json_in_code_block(self):
        collector = _make_collector()
        response = '```json\n{"queries": ["query one"]}\n```'
        queries = collector._parse_queries_response(response)

        assert queries == ["query one"]

    def test_invalid_json_returns_empty(self):
        collector = _make_collector()
        queries = collector._parse_queries_response("This is not JSON at all.")

        assert queries == []

    def test_missing_queries_key_returns_empty(self):
        collector = _make_collector()
        queries = collector._parse_queries_response('{"rationale": "no queries key"}')

        assert queries == []

    def test_filters_non_string_entries(self):
        collector = _make_collector()
        response = '{"queries": ["valid", 123, null, "", "  ", "also valid"]}'
        queries = collector._parse_queries_response(response)

        assert queries == ["valid", "also valid"]


# ── _build_minimal_report ─────────────────────────────────────────


class TestBuildMinimalReport:
    """Tests for ResearchCollector._build_minimal_report."""

    def test_creates_report_from_asset(self, sample_asset):
        report = ResearchCollector._build_minimal_report(sample_asset)

        assert isinstance(report, CollectionReport)
        assert report.asset_slug == "tagrisso"
        assert report.asset_name == "TAGRISSO"
        assert "osimertinib" in report.synonyms
        assert report.indication == "NSCLC"
        assert report.sponsor == "AstraZeneca"
        assert report.sources == []
        assert report.trial_count == 0
        assert report.evidence_count == 0


# ── _finding_to_raw_fetch ─────────────────────────────────────────


class TestFindingToRawFetch:
    """Tests for ResearchCollector._finding_to_raw_fetch."""

    def test_creates_valid_raw_fetch(self):
        collector = _make_collector()
        finding = ResearchFinding(
            evidence_type="publication",
            is_relevant=True,
            title="Test finding",
            summary="A test summary.",
            source_url="https://example.com/paper",
            key_facts=["fact1"],
            mentioned_nct_ids=["NCT00000001"],
        )

        raw_fetch = collector._finding_to_raw_fetch(finding, "tagrisso")

        assert raw_fetch.source_type == "research"
        assert raw_fetch.provenance.url == "https://example.com/paper"
        assert raw_fetch.provenance.http_status == 200
        assert raw_fetch.provenance.content_type == "application/json"

        # Content should be valid JSON containing the finding
        data = json.loads(raw_fetch.content)
        assert data["source"] == "llm_research"
        assert data["search_backend"] == "mock"
        assert data["llm_model"] == "test-model"
        assert data["finding"]["title"] == "Test finding"
        assert data["finding"]["mentioned_nct_ids"] == ["NCT00000001"]


# ── raw_to_evidence ───────────────────────────────────────────────


class TestRawToEvidence:
    """Tests for ResearchCollector.raw_to_evidence."""

    def test_converts_raw_data_to_evidence(self, sample_provenance):
        collector = _make_collector()
        raw_data = {
            "finding": {
                "evidence_type": "publication",
                "title": "FLAURA Phase III",
                "summary": "Osimertinib vs comparator in first-line NSCLC.",
                "key_facts": ["HR 0.80", "p < 0.05"],
                "source_url": "https://example.com/flaura",
                "mentioned_nct_ids": ["NCT02151981"],
                "mentioned_drug_names": ["osimertinib"],
            },
        }

        evidence = collector.raw_to_evidence(raw_data, "tagrisso", sample_provenance)

        assert evidence.evidence_type == EvidenceType.PUBLICATION
        assert evidence.title == "FLAURA Phase III"
        assert evidence.asset_slug == "tagrisso"
        assert evidence.url == "https://example.com/flaura"
        assert "HR 0.80" in evidence.content_text
        assert "NCT02151981" in evidence.content_text
        assert "osimertinib" in evidence.content_text

    def test_unknown_evidence_type_defaults_to_other(self, sample_provenance):
        collector = _make_collector()
        raw_data = {
            "finding": {
                "evidence_type": "blog_post",  # not in EVIDENCE_TYPE_MAP
                "title": "Blog about drug",
                "summary": "A blog post.",
                "source_url": "https://example.com/blog",
            },
        }

        evidence = collector.raw_to_evidence(raw_data, "tagrisso", sample_provenance)
        assert evidence.evidence_type == EvidenceType.OTHER

    def test_missing_finding_key_uses_defaults(self, sample_provenance):
        collector = _make_collector()
        raw_data = {"finding": {}}

        evidence = collector.raw_to_evidence(raw_data, "tagrisso", sample_provenance)
        assert evidence.evidence_type == EvidenceType.OTHER
        assert evidence.title == "Research finding"


# ── URL validation (end-to-end) ───────────────────────────────────


class TestURLValidation:
    """
    End-to-end test that findings with URLs NOT in search results
    are rejected by collect_for_asset.
    """

    def test_findings_with_invalid_urls_are_rejected(self, sample_asset):
        """Only findings whose source_url matches a search result URL survive."""
        # --- Set up search results with known URLs ---
        valid_url_1 = "https://example.com/valid-article-1"
        valid_url_2 = "https://example.com/valid-article-2"
        invalid_url = "https://hallucinated.example.com/fake-paper"

        search_results = [
            _make_search_result(url=valid_url_1, title="Valid Article 1"),
            _make_search_result(url=valid_url_2, title="Valid Article 2"),
        ]

        collector = _make_collector(search_results)

        # --- Mock _generate_queries to return fixed queries ---
        fixed_queries = ["osimertinib FLAURA results"]

        # --- Mock _extract_findings to return a mix of valid/invalid URLs ---
        def fake_extract_findings(results, asset, report):
            return [
                ResearchFinding(
                    evidence_type="publication",
                    is_relevant=True,
                    title="Valid finding 1",
                    summary="Real article from search results.",
                    source_url=valid_url_1,
                ),
                ResearchFinding(
                    evidence_type="press_release",
                    is_relevant=True,
                    title="Valid finding 2",
                    summary="Another real article.",
                    source_url=valid_url_2,
                ),
                ResearchFinding(
                    evidence_type="publication",
                    is_relevant=True,
                    title="Hallucinated finding",
                    summary="This URL was not in search results.",
                    source_url=invalid_url,
                ),
            ]

        with (
            patch.object(
                collector,
                "_generate_queries",
                return_value=fixed_queries,
            ),
            patch.object(
                collector,
                "_extract_findings",
                side_effect=fake_extract_findings,
            ),
        ):
            raw_fetches = list(collector.collect_for_asset(sample_asset))

        # Only the two valid-URL findings should produce RawFetch objects
        assert len(raw_fetches) == 2

        produced_urls = {rf.provenance.url for rf in raw_fetches}
        assert valid_url_1 in produced_urls
        assert valid_url_2 in produced_urls
        assert invalid_url not in produced_urls

    def test_irrelevant_findings_are_excluded(self, sample_asset):
        """Findings with is_relevant=False should not yield RawFetch objects."""
        valid_url = "https://example.com/article"
        search_results = [_make_search_result(url=valid_url)]
        collector = _make_collector(search_results)

        def fake_extract_findings(results, asset, report):
            return [
                ResearchFinding(
                    evidence_type="other",
                    is_relevant=False,
                    title="Irrelevant finding",
                    summary="Not about the drug.",
                    source_url=valid_url,
                ),
            ]

        with (
            patch.object(
                collector,
                "_generate_queries",
                return_value=["some query"],
            ),
            patch.object(
                collector,
                "_extract_findings",
                side_effect=fake_extract_findings,
            ),
        ):
            raw_fetches = list(collector.collect_for_asset(sample_asset))

        assert len(raw_fetches) == 0

    def test_empty_queries_yield_nothing(self, sample_asset):
        """If the LLM generates no queries, no fetches are produced."""
        collector = _make_collector()

        with patch.object(
            collector,
            "_generate_queries",
            return_value=[],
        ):
            raw_fetches = list(collector.collect_for_asset(sample_asset))

        assert len(raw_fetches) == 0

    def test_no_search_results_yield_nothing(self, sample_asset):
        """If all searches return empty, no fetches are produced."""
        collector = _make_collector(search_results=[])

        with patch.object(
            collector,
            "_generate_queries",
            return_value=["some query"],
        ):
            raw_fetches = list(collector.collect_for_asset(sample_asset))

        assert len(raw_fetches) == 0

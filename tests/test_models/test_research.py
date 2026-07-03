"""Tests for research models (SourceStatus, SourceReport, CollectionReport, etc.)."""

from trial_data.models.research import (
    CollectionReport,
    ResearchExtractionResponse,
    ResearchFinding,
    SearchResult,
    SourceReport,
    SourceStatus,
)

# ── SourceStatus ──────────────────────────────────────────────────


class TestSourceStatus:
    """Tests for the SourceStatus enum."""

    def test_success_value(self):
        assert SourceStatus.SUCCESS == "success"

    def test_empty_value(self):
        assert SourceStatus.EMPTY == "empty"

    def test_failed_value(self):
        assert SourceStatus.FAILED == "failed"

    def test_skipped_value(self):
        assert SourceStatus.SKIPPED == "skipped"

    def test_all_values_are_strings(self):
        for member in SourceStatus:
            assert isinstance(member.value, str)


# ── SourceReport ──────────────────────────────────────────────────


class TestSourceReport:
    """Tests for the SourceReport model."""

    def test_basic_construction(self):
        report = SourceReport(
            source="clinicaltrials",
            status=SourceStatus.SUCCESS,
            item_count=42,
        )
        assert report.source == "clinicaltrials"
        assert report.status == SourceStatus.SUCCESS
        assert report.item_count == 42
        assert report.error_message is None

    def test_failed_with_error(self):
        report = SourceReport(
            source="pubmed",
            status=SourceStatus.FAILED,
            item_count=0,
            error_message="Connection timeout",
        )
        assert report.status == SourceStatus.FAILED
        assert report.error_message == "Connection timeout"

    def test_defaults(self):
        report = SourceReport(source="openfda", status=SourceStatus.SKIPPED)
        assert report.item_count == 0
        assert report.error_message is None


# ── CollectionReport ──────────────────────────────────────────────


class TestCollectionReport:
    """Tests for the CollectionReport model."""

    def _make_report(self) -> CollectionReport:
        """Build a report with mixed source statuses for reuse."""
        return CollectionReport(
            asset_slug="tagrisso",
            asset_name="TAGRISSO",
            synonyms=["osimertinib", "AZD9291"],
            indication="NSCLC",
            sponsor="AstraZeneca",
            sources=[
                SourceReport(
                    source="clinicaltrials",
                    status=SourceStatus.SUCCESS,
                    item_count=15,
                ),
                SourceReport(
                    source="pubmed",
                    status=SourceStatus.SUCCESS,
                    item_count=8,
                ),
                SourceReport(
                    source="sec_edgar",
                    status=SourceStatus.EMPTY,
                ),
                SourceReport(
                    source="gdelt",
                    status=SourceStatus.FAILED,
                    error_message="Rate limited",
                ),
                SourceReport(
                    source="openfda",
                    status=SourceStatus.SKIPPED,
                ),
            ],
            trial_count=15,
            evidence_count=8,
        )

    def test_get_gaps_returns_empty_and_failed(self):
        report = self._make_report()
        gaps = report.get_gaps()

        assert len(gaps) == 2
        assert any("sec_edgar" in g and "no results" in g for g in gaps)
        assert any("gdelt" in g and "Rate limited" in g for g in gaps)

    def test_get_gaps_empty_source_includes_asset_name(self):
        report = self._make_report()
        gaps = report.get_gaps()

        empty_gap = [g for g in gaps if "sec_edgar" in g][0]
        assert "TAGRISSO" in empty_gap

    def test_get_gaps_failed_source_includes_error(self):
        report = self._make_report()
        gaps = report.get_gaps()

        failed_gap = [g for g in gaps if "gdelt" in g][0]
        assert "Rate limited" in failed_gap

    def test_get_gaps_failed_without_error_message(self):
        """Failed source with no error_message should say 'unknown error'."""
        report = CollectionReport(
            asset_slug="test",
            asset_name="TestDrug",
            sources=[
                SourceReport(source="broken", status=SourceStatus.FAILED),
            ],
        )
        gaps = report.get_gaps()
        assert len(gaps) == 1
        assert "unknown error" in gaps[0]

    def test_get_gaps_no_gaps(self):
        """All-success report should yield no gaps."""
        report = CollectionReport(
            asset_slug="test",
            asset_name="TestDrug",
            sources=[
                SourceReport(
                    source="clinicaltrials",
                    status=SourceStatus.SUCCESS,
                    item_count=5,
                ),
            ],
        )
        assert report.get_gaps() == []

    def test_get_successful_sources(self):
        report = self._make_report()
        successful = report.get_successful_sources()

        assert "clinicaltrials" in successful
        assert "pubmed" in successful
        assert "sec_edgar" not in successful
        assert "gdelt" not in successful
        assert "openfda" not in successful

    def test_get_successful_sources_none_successful(self):
        report = CollectionReport(
            asset_slug="test",
            asset_name="TestDrug",
            sources=[
                SourceReport(source="x", status=SourceStatus.FAILED),
            ],
        )
        assert report.get_successful_sources() == []

    def test_get_summary_contains_drug_name(self):
        report = self._make_report()
        summary = report.get_summary()

        assert "TAGRISSO" in summary

    def test_get_summary_contains_synonyms(self):
        report = self._make_report()
        summary = report.get_summary()

        assert "osimertinib" in summary

    def test_get_summary_contains_source_statuses(self):
        report = self._make_report()
        summary = report.get_summary()

        assert "success" in summary
        assert "empty" in summary
        assert "failed" in summary

    def test_get_summary_contains_trial_count(self):
        report = self._make_report()
        summary = report.get_summary()

        assert "15" in summary

    def test_get_summary_is_string(self):
        report = self._make_report()
        assert isinstance(report.get_summary(), str)


# ── SearchResult ──────────────────────────────────────────────────


class TestSearchResult:
    """Tests for the SearchResult model."""

    def test_basic_construction(self):
        result = SearchResult(
            url="https://example.com/article",
            title="FLAURA Trial Results",
            snippet="Osimertinib showed significant improvement...",
            source_domain="example.com",
            search_query="osimertinib FLAURA trial results",
        )
        assert result.url == "https://example.com/article"
        assert result.title == "FLAURA Trial Results"
        assert result.snippet == "Osimertinib showed significant improvement..."
        assert result.source_domain == "example.com"
        assert result.search_backend == "tavily"  # default
        assert result.published_date is None
        assert result.relevance_score is None

    def test_with_optional_fields(self):
        result = SearchResult(
            url="https://nejm.org/paper",
            title="Phase III Results",
            snippet="Clinical trial data...",
            source_domain="nejm.org",
            published_date="2024-03-15",
            search_query="osimertinib phase 3",
            search_backend="openai",
            relevance_score=0.95,
        )
        assert result.published_date == "2024-03-15"
        assert result.search_backend == "openai"
        assert result.relevance_score == 0.95


# ── ResearchFinding ───────────────────────────────────────────────


class TestResearchFinding:
    """Tests for the ResearchFinding model."""

    def test_basic_construction(self):
        finding = ResearchFinding(
            evidence_type="publication",
            is_relevant=True,
            title="FLAURA Overall Survival Results",
            summary="Osimertinib demonstrated a statistically significant OS benefit.",
            source_url="https://example.com/paper",
        )
        assert finding.evidence_type == "publication"
        assert finding.is_relevant is True
        assert finding.title == "FLAURA Overall Survival Results"
        assert finding.source_url == "https://example.com/paper"
        assert finding.key_facts == []
        assert finding.mentioned_nct_ids == []
        assert finding.mentioned_drug_names == []
        assert finding.confidence_notes is None
        assert finding.source_type == "other"
        assert finding.source_date is None

    def test_full_construction(self):
        finding = ResearchFinding(
            evidence_type="conference_abstract",
            is_relevant=True,
            title="ASCO 2024 Presentation",
            summary="Updated survival data presented at ASCO.",
            key_facts=[
                "Median OS 38.6 months",
                "HR 0.80 (95% CI 0.64-1.00)",
            ],
            source_url="https://asco.org/abstract/12345",
            source_type="conference_abstract",
            source_date="2024-06-01",
            mentioned_nct_ids=["NCT02151981"],
            mentioned_drug_names=["osimertinib", "gefitinib"],
            confidence_notes="Based on abstract only, full paper pending.",
        )
        assert len(finding.key_facts) == 2
        assert "NCT02151981" in finding.mentioned_nct_ids
        assert finding.source_date == "2024-06-01"
        assert finding.confidence_notes is not None

    def test_irrelevant_finding(self):
        finding = ResearchFinding(
            evidence_type="other",
            is_relevant=False,
            title="Unrelated article",
            summary="Not about the drug in question.",
            source_url="https://example.com/unrelated",
        )
        assert finding.is_relevant is False


# ── ResearchExtractionResponse ────────────────────────────────────


class TestResearchExtractionResponse:
    """Tests for the ResearchExtractionResponse model."""

    def test_empty_response(self):
        response = ResearchExtractionResponse()
        assert response.findings == []
        assert response.overall_assessment == ""
        assert response.suggested_followup_queries == []

    def test_with_findings(self):
        findings = [
            ResearchFinding(
                evidence_type="publication",
                is_relevant=True,
                title="Finding 1",
                summary="Summary of finding 1.",
                source_url="https://example.com/1",
            ),
            ResearchFinding(
                evidence_type="press_release",
                is_relevant=True,
                title="Finding 2",
                summary="Summary of finding 2.",
                source_url="https://example.com/2",
            ),
        ]
        response = ResearchExtractionResponse(
            findings=findings,
            overall_assessment="Two relevant findings identified.",
            suggested_followup_queries=["osimertinib ASCO 2024"],
        )
        assert len(response.findings) == 2
        assert response.overall_assessment == "Two relevant findings identified."
        assert len(response.suggested_followup_queries) == 1

    def test_round_trip_via_dict(self):
        """Verify findings survive model_dump / re-creation round-trip."""
        finding = ResearchFinding(
            evidence_type="publication",
            is_relevant=True,
            title="Round trip test",
            summary="Testing serialization.",
            source_url="https://example.com/rt",
            key_facts=["fact1"],
            mentioned_nct_ids=["NCT00000001"],
        )
        response = ResearchExtractionResponse(findings=[finding])
        data = response.model_dump(mode="json")
        restored = ResearchExtractionResponse(**data)

        assert len(restored.findings) == 1
        assert restored.findings[0].title == "Round trip test"
        assert restored.findings[0].mentioned_nct_ids == ["NCT00000001"]

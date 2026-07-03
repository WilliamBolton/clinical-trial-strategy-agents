"""Tests for the DrugDataset model."""

from datetime import datetime

from trial_data.models.dataset import (
    CollectionSummary,
    DrugDataset,
    SourceReference,
)


class TestSourceReference:
    """Tests for SourceReference model."""

    def test_minimal(self):
        """Test creating a source reference with required fields only."""
        ref = SourceReference(url="https://example.com", source_type="clinicaltrials")
        assert ref.url == "https://example.com"
        assert ref.source_type == "clinicaltrials"
        assert ref.evidence_type is None
        assert ref.title is None

    def test_full(self):
        """Test creating a source reference with all fields."""
        ref = SourceReference(
            url="https://example.com/press",
            source_type="press_release",
            evidence_type="press_release",
            title="Positive Results",
        )
        assert ref.evidence_type == "press_release"
        assert ref.title == "Positive Results"


class TestCollectionSummary:
    """Tests for CollectionSummary model."""

    def test_create(self):
        """Test creating a collection summary."""
        summary = CollectionSummary(
            collected_at=datetime(2024, 1, 15, 12, 0, 0),
            sources_queried=["clinicaltrials", "openalex"],
            trial_count=10,
            evidence_count=25,
        )
        assert summary.trial_count == 10
        assert summary.evidence_count == 25
        assert len(summary.sources_queried) == 2


class TestDrugDatasetBuild:
    """Tests for DrugDataset.build() class method."""

    def test_build_counts_and_sources(
        self, sample_asset, sample_trial, sample_evidence
    ):
        """build() creates correct trial/evidence counts and source list."""
        dataset = DrugDataset.build(
            asset=sample_asset,
            trials=[sample_trial],
            evidence=[sample_evidence],
            sources_queried=["clinicaltrials", "openalex"],
        )

        assert dataset.collection.trial_count == 1
        assert dataset.collection.evidence_count == 1
        assert dataset.collection.sources_queried == ["clinicaltrials", "openalex"]
        assert len(dataset.trials) == 1
        assert len(dataset.evidence) == 1
        assert dataset.asset.slug == "tagrisso"
        assert dataset.schema_version == "1.0.0"

        # The trial provenance URL is "https://example.com/test"
        # The evidence provenance URL is also "https://example.com/test" (deduped)
        # The evidence item URL is "https://example.com/press-release" (unique)
        # So we should have exactly 2 sources
        source_urls = [s.url for s in dataset.sources]
        assert "https://example.com/test" in source_urls
        assert "https://example.com/press-release" in source_urls

    def test_build_source_deduplication(
        self, sample_asset, sample_trial, sample_evidence
    ):
        """Same URL from trial provenance and evidence provenance appears once."""
        dataset = DrugDataset.build(
            asset=sample_asset,
            trials=[sample_trial],
            evidence=[sample_evidence],
            sources_queried=["clinicaltrials"],
        )

        # sample_trial.provenance.url == sample_evidence.provenance.url
        # == "https://example.com/test"
        # So that URL should appear exactly once in sources
        urls = [s.url for s in dataset.sources]
        assert urls.count("https://example.com/test") == 1

        # evidence.url ("https://example.com/press-release") is different, so added
        assert urls.count("https://example.com/press-release") == 1

        # Total unique sources: 2
        assert len(dataset.sources) == 2

    def test_build_source_types(
        self, sample_asset, sample_trial, sample_evidence
    ):
        """build() assigns correct source_type for trials vs evidence."""
        dataset = DrugDataset.build(
            asset=sample_asset,
            trials=[sample_trial],
            evidence=[sample_evidence],
            sources_queried=["clinicaltrials"],
        )

        # First source comes from trial -- source_type is "clinicaltrials"
        trial_source = next(
            s for s in dataset.sources if s.url == "https://example.com/test"
        )
        assert trial_source.source_type == "clinicaltrials"
        assert trial_source.title == sample_trial.brief_title

        # Second source comes from evidence.url
        ev_source = next(
            s for s in dataset.sources
            if s.url == "https://example.com/press-release"
        )
        assert ev_source.source_type == "press_release"
        assert ev_source.evidence_type == "press_release"

    def test_build_collected_at(self, sample_asset):
        """build() sets collected_at to approximately now."""
        before = datetime.utcnow()
        dataset = DrugDataset.build(
            asset=sample_asset,
            trials=[],
            evidence=[],
            sources_queried=[],
        )
        after = datetime.utcnow()

        assert before <= dataset.collection.collected_at <= after

    def test_build_empty_dataset(self, sample_asset):
        """build() with no trials and no evidence produces valid dataset."""
        dataset = DrugDataset.build(
            asset=sample_asset,
            trials=[],
            evidence=[],
            sources_queried=[],
        )

        assert dataset.collection.trial_count == 0
        assert dataset.collection.evidence_count == 0
        assert dataset.trials == []
        assert dataset.evidence == []
        assert dataset.sources == []
        assert dataset.asset.slug == "tagrisso"


class TestDrugDatasetSerialization:
    """Tests for DrugDataset round-trip serialization."""

    def test_round_trip_json(
        self, sample_asset, sample_trial, sample_evidence
    ):
        """model_dump_json -> model_validate_json produces equivalent dataset."""
        original = DrugDataset.build(
            asset=sample_asset,
            trials=[sample_trial],
            evidence=[sample_evidence],
            sources_queried=["clinicaltrials", "openalex"],
        )

        json_str = original.model_dump_json()
        restored = DrugDataset.model_validate_json(json_str)

        assert restored.schema_version == original.schema_version
        assert restored.asset.slug == original.asset.slug
        assert restored.collection.trial_count == original.collection.trial_count
        assert restored.collection.evidence_count == original.collection.evidence_count
        assert restored.collection.sources_queried == original.collection.sources_queried
        assert len(restored.trials) == len(original.trials)
        assert len(restored.evidence) == len(original.evidence)
        assert len(restored.sources) == len(original.sources)
        assert restored.trials[0].nct_id == original.trials[0].nct_id
        assert restored.evidence[0].id == original.evidence[0].id

    def test_round_trip_empty(self, sample_asset):
        """Empty dataset survives JSON round-trip."""
        original = DrugDataset.build(
            asset=sample_asset,
            trials=[],
            evidence=[],
            sources_queried=[],
        )

        json_str = original.model_dump_json()
        restored = DrugDataset.model_validate_json(json_str)

        assert restored.trials == []
        assert restored.evidence == []
        assert restored.sources == []
        assert restored.collection.trial_count == 0

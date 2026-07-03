"""Tests for DatasetStorage operations."""

import pytest

from trial_data.models.dataset import DrugDataset
from trial_data.storage.dataset import DatasetStorage


class TestDatasetStorage:
    """Tests for DatasetStorage save/load/exists."""

    def _build_dataset(self, sample_asset, sample_trial, sample_evidence):
        """Helper to build a dataset for testing."""
        return DrugDataset.build(
            asset=sample_asset,
            trials=[sample_trial],
            evidence=[sample_evidence],
            sources_queried=["clinicaltrials"],
        )

    def test_save_and_load_round_trip(
        self, storage_layout, sample_asset, sample_trial, sample_evidence
    ):
        """save() then load() returns equivalent dataset."""
        store = DatasetStorage(storage_layout)
        dataset = self._build_dataset(sample_asset, sample_trial, sample_evidence)

        path = store.save(dataset)
        assert path.exists()

        loaded = store.load("tagrisso")
        assert loaded.schema_version == dataset.schema_version
        assert loaded.asset.slug == dataset.asset.slug
        assert loaded.asset.name == dataset.asset.name
        assert loaded.collection.trial_count == dataset.collection.trial_count
        assert loaded.collection.evidence_count == dataset.collection.evidence_count
        assert loaded.collection.sources_queried == dataset.collection.sources_queried
        assert len(loaded.trials) == 1
        assert loaded.trials[0].nct_id == "NCT02151981"
        assert len(loaded.evidence) == 1
        assert loaded.evidence[0].id == sample_evidence.id
        assert len(loaded.sources) == len(dataset.sources)

    def test_save_creates_parent_dirs(
        self, storage_layout, sample_asset, sample_trial, sample_evidence
    ):
        """save() creates the parent directory if it does not exist."""
        store = DatasetStorage(storage_layout)
        dataset = self._build_dataset(sample_asset, sample_trial, sample_evidence)

        # Parent dir should not exist yet
        dataset_path = storage_layout.dataset_path("tagrisso")
        assert not dataset_path.parent.exists()

        path = store.save(dataset)
        assert path.parent.exists()
        assert path.exists()

    def test_exists_returns_true_after_save(
        self, storage_layout, sample_asset, sample_trial, sample_evidence
    ):
        """exists() returns True after a dataset has been saved."""
        store = DatasetStorage(storage_layout)
        dataset = self._build_dataset(sample_asset, sample_trial, sample_evidence)

        assert not store.exists("tagrisso")
        store.save(dataset)
        assert store.exists("tagrisso")

    def test_exists_returns_false_for_missing(self, storage_layout):
        """exists() returns False when no dataset has been saved."""
        store = DatasetStorage(storage_layout)
        assert not store.exists("nonexistent-drug")

    def test_load_raises_file_not_found(self, storage_layout):
        """load() raises FileNotFoundError for a missing dataset."""
        store = DatasetStorage(storage_layout)

        with pytest.raises(FileNotFoundError, match="missing-drug"):
            store.load("missing-drug")

    def test_save_overwrites_existing(
        self, storage_layout, sample_asset, sample_trial, sample_evidence
    ):
        """save() overwrites a previously saved dataset."""
        store = DatasetStorage(storage_layout)

        # Save initial dataset with one trial
        dataset_v1 = self._build_dataset(
            sample_asset, sample_trial, sample_evidence
        )
        store.save(dataset_v1)

        # Save updated dataset with no trials
        dataset_v2 = DrugDataset.build(
            asset=sample_asset,
            trials=[],
            evidence=[],
            sources_queried=["clinicaltrials", "openalex"],
        )
        store.save(dataset_v2)

        loaded = store.load("tagrisso")
        assert loaded.collection.trial_count == 0
        assert loaded.collection.evidence_count == 0
        assert len(loaded.trials) == 0

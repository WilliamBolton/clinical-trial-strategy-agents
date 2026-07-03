"""Tests for storage operations."""

from trial_data.models.event import Event, EventType
from trial_data.models.provenance import Provenance, RawFetch
from trial_data.storage.assets import AssetStorage
from trial_data.storage.events import EventStorage
from trial_data.storage.evidence import EvidenceStorage
from trial_data.storage.raw import RawStorage
from trial_data.storage.trials import TrialStorage


class TestStorageLayout:
    """Tests for StorageLayout."""

    def test_asset_paths(self, storage_layout):
        """Test asset path resolution."""
        assert storage_layout.asset_config("test").name == "asset.json"
        assert "assets/test" in str(storage_layout.asset_config("test"))

    def test_raw_paths(self, storage_layout):
        """Test raw data path resolution."""
        path = storage_layout.raw_fetch_path("test", "abcd1234" * 8)
        assert "raw/test" in str(path)
        assert "ab" in str(path)  # Hash prefix partitioning

    def test_trial_paths(self, storage_layout):
        """Test trial path resolution."""
        path = storage_layout.trial_path("test", "NCT12345678")
        assert path.name == "NCT12345678.json"
        assert "normalized/test/trials" in str(path)

    def test_evidence_paths(self, storage_layout):
        """Test evidence path resolution."""
        path = storage_layout.evidence_path("test", "evidence123")
        assert path.name == "evidence123.json"
        assert "evidence/test" in str(path)

    def test_event_paths(self, storage_layout):
        """Test event path resolution."""
        path = storage_layout.event_path("test", "event123")
        assert path.name == "event123.json"
        assert "events/test" in str(path)

    def test_ensure_dirs(self, storage_layout):
        """Test directory creation."""
        storage_layout.ensure_dirs("test")
        assert storage_layout.asset_dir("test").exists()
        assert storage_layout.raw_slug_dir("test").exists()
        assert storage_layout.trials_dir("test").exists()


class TestAssetStorage:
    """Tests for AssetStorage."""

    def test_save_and_load(self, storage_layout, sample_asset):
        """Test saving and loading an asset."""
        asset_storage = AssetStorage(storage_layout)

        # Save
        path = asset_storage.save(sample_asset)
        assert path.exists()

        # Load
        loaded = asset_storage.load(sample_asset.slug)
        assert loaded.name == sample_asset.name
        assert loaded.slug == sample_asset.slug
        assert loaded.sponsor.name == sample_asset.sponsor.name

    def test_exists(self, storage_layout, sample_asset):
        """Test checking asset existence."""
        asset_storage = AssetStorage(storage_layout)

        assert not asset_storage.exists(sample_asset.slug)
        asset_storage.save(sample_asset)
        assert asset_storage.exists(sample_asset.slug)

    def test_list_all(self, storage_layout, sample_asset):
        """Test listing all assets."""
        asset_storage = AssetStorage(storage_layout)

        assert len(asset_storage.list_all()) == 0
        asset_storage.save(sample_asset)
        assets = asset_storage.list_all()
        assert len(assets) == 1
        assert assets[0].slug == sample_asset.slug


class TestRawStorage:
    """Tests for RawStorage."""

    def test_store_and_load(self, storage_layout):
        """Test storing and loading raw fetches."""
        raw_storage = RawStorage(storage_layout)

        content = b'{"test": "data"}'
        provenance = Provenance.create(
            url="https://example.com/test",
            content=content,
        )
        raw_fetch = RawFetch(
            provenance=provenance,
            content=content,
            source_type="test",
        )

        # Store
        path, is_dup = raw_storage.store("test", raw_fetch)
        assert path.exists()
        assert not is_dup

        # Store again - should be duplicate
        _, is_dup = raw_storage.store("test", raw_fetch)
        assert is_dup

        # Load
        loaded = raw_storage.load(path)
        assert loaded.content == content
        assert loaded.source_type == "test"


class TestTrialStorage:
    """Tests for TrialStorage."""

    def test_save_and_load(self, storage_layout, sample_trial):
        """Test saving and loading trials."""
        trial_storage = TrialStorage(storage_layout)
        storage_layout.ensure_dirs("tagrisso")

        # Save
        path = trial_storage.save("tagrisso", sample_trial)
        assert path.exists()

        # Load
        loaded = trial_storage.load("tagrisso", sample_trial.nct_id)
        assert loaded.nct_id == sample_trial.nct_id
        assert loaded.brief_title == sample_trial.brief_title

    def test_list_all(self, storage_layout, sample_trial):
        """Test listing all trials."""
        trial_storage = TrialStorage(storage_layout)
        storage_layout.ensure_dirs("tagrisso")

        assert len(trial_storage.list_all("tagrisso")) == 0
        trial_storage.save("tagrisso", sample_trial)
        trials = trial_storage.list_all("tagrisso")
        assert len(trials) == 1
        assert trials[0].nct_id == sample_trial.nct_id


class TestEvidenceStorage:
    """Tests for EvidenceStorage."""

    def test_save_and_load(self, storage_layout, sample_evidence):
        """Test saving and loading evidence."""
        evidence_storage = EvidenceStorage(storage_layout)
        storage_layout.ensure_dirs("tagrisso")

        # Save
        path = evidence_storage.save(sample_evidence)
        assert path.exists()

        # Load
        loaded = evidence_storage.load("tagrisso", sample_evidence.id)
        assert loaded.id == sample_evidence.id
        assert loaded.title == sample_evidence.title


class TestEventStorage:
    """Tests for EventStorage."""

    def test_event_log(self, storage_layout):
        """Test event log operations."""
        event_storage = EventStorage(storage_layout)
        storage_layout.ensure_dirs("tagrisso")

        from datetime import date

        # Create event
        event = Event(
            id="test123",
            event_type=EventType.TRIAL_REGISTERED,
            event_date=date(2024, 1, 15),
            title="Test Event",
            description="A test event",
            asset_slug="tagrisso",
        )

        # Append event
        event_storage.append_event("tagrisso", event)

        # Load log
        log = event_storage.load_log("tagrisso")
        assert len(log.events) == 1
        assert log.events[0].id == "test123"

    def test_snapshots(self, storage_layout):
        """Test snapshot creation and loading."""
        event_storage = EventStorage(storage_layout)
        storage_layout.ensure_dirs("tagrisso")

        from datetime import date

        # Create event and log
        event = Event(
            id="test123",
            event_type=EventType.TRIAL_REGISTERED,
            event_date=date(2024, 1, 15),
            title="Test Event",
            description="A test event",
            asset_slug="tagrisso",
        )
        event_storage.append_event("tagrisso", event)

        # Create snapshot
        snapshot_id = event_storage.save_snapshot("tagrisso", "v1")
        assert snapshot_id == "v1"

        # Load snapshot
        loaded = event_storage.load_snapshot("tagrisso", "v1")
        assert len(loaded.events) == 1

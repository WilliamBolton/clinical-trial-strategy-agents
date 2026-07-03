"""Tests for the trial-data CLI application."""

from typer.testing import CliRunner

from trial_data.cli.app import app
from trial_data.storage.assets import AssetStorage
from trial_data.storage.layout import StorageLayout

runner = CliRunner()


class TestSourcesCommand:
    """Tests for the 'sources' command."""

    def test_sources_command(self):
        """Invoke 'sources', check exit code 0 and output contains source names."""
        result = runner.invoke(app, ["sources"])
        assert result.exit_code == 0
        # Verify several known source names appear in the output
        assert "clinicaltrials" in result.output
        assert "sec" in result.output
        assert "openalex" in result.output
        assert "gdelt" in result.output
        assert "openfda" in result.output
        assert "pubmed" in result.output
        assert "dailymed" in result.output
        assert "ema" in result.output
        assert "patentsview" in result.output
        assert "pubchem" in result.output
        assert "research" in result.output


class TestInitCommand:
    """Tests for the 'init' command."""

    def test_init_command(self, temp_dir):
        """Create a new asset via 'init' and verify the config file is created."""
        result = runner.invoke(
            app,
            [
                "init",
                "my-drug",
                "--name",
                "My Drug",
                "--sponsor",
                "Acme",
                "--base-path",
                str(temp_dir),
            ],
        )
        assert result.exit_code == 0
        assert "Created asset" in result.output

        # Verify the asset config file was written to disk
        layout = StorageLayout(temp_dir)
        asset_path = layout.asset_config("my-drug")
        assert asset_path.exists()

        # Verify we can load the saved asset and its fields are correct
        asset_storage = AssetStorage(layout)
        loaded = asset_storage.load("my-drug")
        assert loaded.name == "My Drug"
        assert loaded.sponsor.name == "Acme"
        assert loaded.slug == "my-drug"

    def test_init_duplicate_fails(self, temp_dir):
        """Creating an asset that already exists should fail with exit code 1."""
        # Create the asset once
        result = runner.invoke(
            app,
            [
                "init",
                "dup-drug",
                "--name",
                "Dup Drug",
                "--sponsor",
                "Acme",
                "--base-path",
                str(temp_dir),
            ],
        )
        assert result.exit_code == 0

        # Attempt to create the same asset again
        result = runner.invoke(
            app,
            [
                "init",
                "dup-drug",
                "--name",
                "Dup Drug",
                "--sponsor",
                "Acme",
                "--base-path",
                str(temp_dir),
            ],
        )
        assert result.exit_code == 1
        assert "already exists" in result.output


class TestInfoCommand:
    """Tests for the 'info' command."""

    def test_info_command(self, temp_dir, sample_asset):
        """Pre-save an asset, invoke 'info', check exit code 0 and output."""
        layout = StorageLayout(temp_dir)
        asset_storage = AssetStorage(layout)
        asset_storage.save(sample_asset)
        layout.ensure_dirs(sample_asset.slug)

        result = runner.invoke(
            app,
            ["info", "tagrisso", "--base-path", str(temp_dir)],
        )
        assert result.exit_code == 0
        assert "TAGRISSO" in result.output
        assert "AstraZeneca" in result.output

    def test_info_not_found(self, temp_dir):
        """Invoke 'info' for a nonexistent asset, expect exit code 1."""
        result = runner.invoke(
            app,
            ["info", "nonexistent", "--base-path", str(temp_dir)],
        )
        assert result.exit_code == 1
        assert "Asset not found" in result.output


class TestExportCommand:
    """Tests for the 'export' command."""

    def test_export_dataset_format(self, temp_dir, sample_asset):
        """Default export uses the dataset format with asset and sources."""
        layout = StorageLayout(temp_dir)
        asset_storage = AssetStorage(layout)
        asset_storage.save(sample_asset)
        layout.ensure_dirs(sample_asset.slug)

        result = runner.invoke(
            app,
            ["export", "tagrisso", "--base-path", str(temp_dir)],
        )
        assert result.exit_code == 0
        assert "Exporting dataset" in result.output

    def test_export_legacy_format(self, temp_dir, sample_asset):
        """Legacy export produces flat trials + evidence JSON."""
        import json

        layout = StorageLayout(temp_dir)
        asset_storage = AssetStorage(layout)
        asset_storage.save(sample_asset)
        layout.ensure_dirs(sample_asset.slug)

        output_file = temp_dir / "export.json"
        result = runner.invoke(
            app,
            [
                "export",
                "tagrisso",
                "--format",
                "legacy",
                "--output",
                str(output_file),
                "--base-path",
                str(temp_dir),
            ],
        )
        assert result.exit_code == 0
        assert output_file.exists()

        data = json.loads(output_file.read_text())
        assert "trials" in data
        assert "evidence" in data
        assert data["trials"] == []
        assert data["evidence"] == []

    def test_export_not_found(self, temp_dir):
        """Invoke 'export' for a nonexistent asset, expect exit code 1."""
        result = runner.invoke(
            app,
            ["export", "nonexistent", "--base-path", str(temp_dir)],
        )
        assert result.exit_code == 1
        assert "Asset not found" in result.output

    def test_export_to_file_dataset(self, temp_dir, sample_asset):
        """Export dataset format to file and verify valid JSON with asset field."""
        import json

        layout = StorageLayout(temp_dir)
        asset_storage = AssetStorage(layout)
        asset_storage.save(sample_asset)
        layout.ensure_dirs(sample_asset.slug)

        output_file = temp_dir / "export.json"
        result = runner.invoke(
            app,
            [
                "export",
                "tagrisso",
                "--output",
                str(output_file),
                "--base-path",
                str(temp_dir),
            ],
        )
        assert result.exit_code == 0
        assert output_file.exists()

        data = json.loads(output_file.read_text())
        assert "asset" in data
        assert "trials" in data
        assert "evidence" in data
        assert "sources" in data
        assert data["asset"]["slug"] == "tagrisso"


class TestInitEnriched:
    """Tests for 'init' with auto-enrichment."""

    def test_init_no_enrich(self, temp_dir):
        """--no-enrich skips all discovery."""
        result = runner.invoke(
            app,
            [
                "init", "test-drug", "--name", "TestDrug",
                "--sponsor", "Acme", "--no-enrich",
                "--base-path", str(temp_dir),
            ],
        )
        assert result.exit_code == 0
        assert "Created asset" in result.output

    def test_init_with_synonyms(self, temp_dir):
        """--synonym values are stored in the asset."""
        result = runner.invoke(
            app,
            [
                "init", "test-drug", "--name", "TestDrug",
                "--sponsor", "Acme", "--no-enrich",
                "--synonym", "alias1", "--synonym", "alias2",
                "--base-path", str(temp_dir),
            ],
        )
        assert result.exit_code == 0

        layout = StorageLayout(temp_dir)
        asset = AssetStorage(layout).load("test-drug")
        assert "alias1" in asset.synonyms
        assert "alias2" in asset.synonyms

    def test_init_with_ticker_and_cik(self, temp_dir):
        """--ticker and --cik are stored in the asset."""
        result = runner.invoke(
            app,
            [
                "init", "test-drug", "--name", "TestDrug",
                "--sponsor", "Acme", "--no-enrich",
                "--ticker", "ACM", "--cik", "0000123456",
                "--base-path", str(temp_dir),
            ],
        )
        assert result.exit_code == 0

        layout = StorageLayout(temp_dir)
        asset = AssetStorage(layout).load("test-drug")
        assert asset.sponsor.ticker == "ACM"
        assert asset.sponsor.cik == "0000123456"

    def test_init_sponsor_skips_ctgov(self, temp_dir):
        """When --sponsor is provided, CT.gov discovery is skipped."""
        result = runner.invoke(
            app,
            [
                "init", "test-drug", "--name", "TestDrug",
                "--sponsor", "Acme", "--no-enrich",
                "--base-path", str(temp_dir),
            ],
        )
        assert result.exit_code == 0
        # Should not mention "Searching ClinicalTrials.gov"
        assert "Searching ClinicalTrials.gov" not in result.output

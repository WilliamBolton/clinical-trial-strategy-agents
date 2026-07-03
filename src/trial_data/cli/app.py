"""Trial Data CLI application."""

import importlib
import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from trial_data.models.research import CollectionReport, SourceReport, SourceStatus
from trial_data.storage.assets import AssetStorage
from trial_data.storage.dataset import DatasetStorage
from trial_data.storage.events import EventStorage
from trial_data.storage.evidence import EvidenceStorage
from trial_data.storage.layout import StorageLayout
from trial_data.storage.raw import RawStorage
from trial_data.storage.trials import TrialStorage

app = typer.Typer(
    name="trial-data",
    help="LLM-friendly, JSON-first dataset for clinical development programs.",
    no_args_is_help=True,
)

console = Console()

# Registry of available collectors: source_name -> (module_path, class_name)
COLLECTORS: dict[str, tuple[str, str]] = {
    "clinicaltrials": (
        "trial_data.collectors.clinicaltrials",
        "ClinicalTrialsCollector",
    ),
    "sec": (
        "trial_data.collectors.sec_edgar",
        "SECEdgarCollector",
    ),
    "openalex": (
        "trial_data.collectors.openalex",
        "OpenAlexCollector",
    ),
    "gdelt": (
        "trial_data.collectors.gdelt",
        "GDELTCollector",
    ),
    "openfda": (
        "trial_data.collectors.openfda",
        "OpenFDACollector",
    ),
    "pubmed": (
        "trial_data.collectors.pubmed",
        "PubMedCollector",
    ),
    "dailymed": (
        "trial_data.collectors.dailymed",
        "DailyMedCollector",
    ),
    "ema": (
        "trial_data.collectors.ema",
        "EMACollector",
    ),
    "patentsview": (
        "trial_data.collectors.patentsview",
        "PatentsViewCollector",
    ),
    "pubchem": (
        "trial_data.collectors.pubchem",
        "PubChemCollector",
    ),
    "drugs-at-fda": (
        "trial_data.collectors.drugs_at_fda",
        "DrugsAtFDACollector",
    ),
    "ema-epar": (
        "trial_data.collectors.ema_epar",
        "EMAEPARCollector",
    ),
    "aact": (
        "trial_data.collectors.aact",
        "AACTCollector",
    ),
    "fda-designations": (
        "trial_data.collectors.fda_designations",
        "FDADesignationsCollector",
    ),
    "esmo-guidelines": (
        "trial_data.collectors.esmo_guidelines",
        "ESMOGuidelinesCollector",
    ),
}

# Source descriptions and rate limit info for the `sources` command
SOURCE_INFO: dict[str, tuple[str, str]] = {
    "clinicaltrials": (
        "ClinicalTrials.gov API v2 - trial registrations and results",
        "3 req/sec",
    ),
    "sec": (
        "SEC EDGAR - company filings (10-K, 10-Q, 8-K)",
        "2 req/sec",
    ),
    "openalex": (
        "OpenAlex - open scholarly works catalog",
        "10 req/sec (polite pool)",
    ),
    "gdelt": (
        "GDELT DOC 2.0 - global news and press releases",
        "~30 req/min",
    ),
    "openfda": (
        "OpenFDA - drug approvals, labels, adverse events",
        "4 req/sec",
    ),
    "pubmed": (
        "PubMed E-utilities - biomedical literature",
        "3 req/sec (with API key: 10)",
    ),
    "dailymed": (
        "DailyMed - FDA drug label information",
        "2 req/sec",
    ),
    "ema": (
        "European Medicines Agency - EU drug authorizations",
        "2 req/sec",
    ),
    "patentsview": (
        "PatentsView - USPTO patent data",
        "5 req/sec",
    ),
    "pubchem": (
        "PubChem - chemical compound data and bioassays",
        "5 req/sec",
    ),
    "research": (
        "LLM-powered web research (opt-in, requires API keys)",
        "varies by backend",
    ),
    "drugs-at-fda": (
        "Drugs@FDA - FDA drug approval packages and reviews",
        "2 req/sec",
    ),
    "ema-epar": (
        "EMA EPAR - European public assessment reports (alias for ema)",
        "2 req/sec",
    ),
    "aact": (
        "AACT - structured ClinicalTrials.gov data (references, IDs)",
        "5 req/sec",
    ),
}


def _build_dataset(
    slug: str,
    asset: object,
    sources_queried: list[str],
    source_reports: list[SourceReport],
    layout: StorageLayout,
    trial_storage: TrialStorage,
    evidence_storage: EvidenceStorage,
) -> None:
    """Build and save the unified DrugDataset after collection."""
    from trial_data.models.dataset import DrugDataset

    trials = trial_storage.list_all(slug)
    evidence = evidence_storage.list_all(slug)

    dataset = DrugDataset.build(
        asset=asset,
        trials=trials,
        evidence=evidence,
        sources_queried=sources_queried,
    )

    dataset_storage = DatasetStorage(layout)
    path = dataset_storage.save(dataset)
    console.print(
        f"\n[green]Built dataset:[/green] {len(trials)} trials, "
        f"{len(evidence)} evidence, {len(dataset.sources)} sources → {path}"
    )

    # Save collection report for potential gap-filling later
    report = CollectionReport(
        asset_slug=slug,
        asset_name=asset.name,
        synonyms=asset.synonyms,
        indication=asset.indication,
        sponsor=asset.sponsor.name,
        sources=source_reports,
        trial_count=len(trials),
        evidence_count=len(evidence),
    )
    report_path = layout.processed_slug_dir(slug) / "collection_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.model_dump_json(indent=2))


def _load_collector(source: str) -> object:
    """Lazily import and instantiate a collector by source name."""
    if source not in COLLECTORS:
        raise typer.BadParameter(
            f"Unknown source: {source}. Available: {', '.join(sorted(COLLECTORS))}"
        )

    module_path, class_name = COLLECTORS[source]
    try:
        module = importlib.import_module(module_path)
    except ImportError as exc:
        raise typer.BadParameter(f"Could not import collector for '{source}': {exc}") from exc

    collector_cls = getattr(module, class_name)
    return collector_cls()


@app.command()
def collect(
    slug: Annotated[str, typer.Argument(help="Asset slug to collect data for")],
    source: Annotated[
        list[str] | None,
        typer.Option(
            "--source",
            "-s",
            help="Source to collect from (repeatable). Defaults to all sources.",
        ),
    ] = None,
    max_results: Annotated[
        int,
        typer.Option("--max-results", "-n", help="Max results per source query"),
    ] = 100,
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Collect data from public sources for an asset."""
    layout = StorageLayout(base_path)
    asset_storage = AssetStorage(layout)
    raw_storage = RawStorage(layout)
    trial_storage = TrialStorage(layout)
    evidence_storage = EvidenceStorage(layout)

    # Load asset
    try:
        asset = asset_storage.load(slug)
    except FileNotFoundError:
        console.print(f"[red]Asset not found: {slug}[/red]")
        raise typer.Exit(code=1)

    # Ensure all directories exist
    layout.ensure_dirs(slug)

    # Determine which sources to collect from (exclude research — it has its own command)
    sources = source if source else [s for s in COLLECTORS if s != "research"]

    source_reports: list[SourceReport] = []

    for src in sources:
        if src not in COLLECTORS:
            console.print(f"[yellow]Unknown source: {src}, skipping[/yellow]")
            continue

        console.print(f"\n[bold blue]Collecting from {src}...[/bold blue]")

        try:
            collector = _load_collector(src)
        except typer.BadParameter as exc:
            console.print(f"[yellow]{exc}[/yellow]")
            source_reports.append(
                SourceReport(source=src, status=SourceStatus.FAILED, error_message=str(exc))
            )
            continue

        raw_count = 0
        new_count = 0
        error_count = 0
        skipped_count = 0

        # Build URL index for smart skip
        url_index = raw_storage.build_url_index(slug)

        try:
            for raw_fetch in collector.collect_for_asset(
                asset, max_per_query=max_results, known_urls=url_index,
            ):
                raw_count += 1

                # Store raw fetch (content-addressed dedup)
                _path, is_duplicate = raw_storage.store(slug, raw_fetch)
                if is_duplicate:
                    skipped_count += 1
                    continue
                new_count += 1

                try:
                    # Raw binary files (PDFs, HTML filings, XML) — stored only
                    if raw_fetch.source_type.endswith(
                        ("_pdf", "_filing", "_xml")
                    ):
                        continue
                    if src == "clinicaltrials":
                        # Normalize to trial
                        raw_data = json.loads(raw_fetch.content.decode("utf-8"))
                        trial = collector.normalize_study(raw_data, raw_fetch.provenance)
                        # Set is_sponsor_trial from asset sponsor name
                        if trial.is_sponsor_trial is None and asset.sponsor:
                            sponsor = asset.sponsor.name.lower()
                            lead = (trial.lead_sponsor or "").lower()
                            trial.is_sponsor_trial = sponsor in lead or lead in sponsor
                        trial_storage.save(slug, trial)
                    else:
                        # Convert to evidence
                        raw_data = json.loads(raw_fetch.content.decode("utf-8"))
                        evidence = collector.raw_to_evidence(raw_data, slug, raw_fetch.provenance)
                        if evidence is not None:
                            evidence_storage.save(evidence)
                except Exception as exc:
                    error_count += 1
                    console.print(f"[yellow]  Warning: failed to process item: {exc}[/yellow]")
        except Exception as exc:
            console.print(f"[red]  Error collecting from {src}: {exc}[/red]")
            source_reports.append(
                SourceReport(source=src, status=SourceStatus.FAILED, error_message=str(exc))
            )
            continue
        finally:
            # Close collector if it supports context management
            if hasattr(collector, "close"):
                collector.close()

        # Invalidate URL index if we stored new items
        if new_count > 0:
            raw_storage.invalidate_url_index(slug)

        # Count total stored items for this source type
        # Map CLI source names to raw storage directory prefixes
        _src_dir_map = {
            "sec": "sec_edgar",
            "ema-epar": "ema_epar",
            "drugs-at-fda": "drugs_at_fda",
        }
        src_prefix = _src_dir_map.get(src, src.replace("-", "_"))
        raw_dir = layout.raw_slug_dir(slug)
        stored = 0
        if raw_dir.exists():
            for date_dir in raw_dir.iterdir():
                if not date_dir.is_dir():
                    continue
                for src_dir in date_dir.iterdir():
                    if src_dir.is_dir() and src_dir.name.startswith(src_prefix):
                        stored += len(list(src_dir.glob("*.json")))
        console.print(
            f"  {src}: {stored} stored — "
            f"{new_count} new"
            f"{f', {error_count} errors' if error_count else ''}"
        )

        # Record source report
        if stored == 0 and new_count == 0:
            source_reports.append(SourceReport(source=src, status=SourceStatus.EMPTY))
        else:
            source_reports.append(
                SourceReport(source=src, status=SourceStatus.SUCCESS, item_count=new_count)
            )

    # Build and save the unified dataset
    _build_dataset(slug, asset, sources, source_reports, layout, trial_storage, evidence_storage)

    console.print("\n[bold green]Collection complete.[/bold green]")


@app.command(name="re-normalize")
def re_normalize(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Re-normalize trials from existing raw ClinicalTrials.gov data.

    Useful when the normalization code has been updated and you want to
    regenerate normalized files without re-downloading from the API.
    """
    import base64

    from trial_data.collectors.clinicaltrials import ClinicalTrialsCollector
    from trial_data.models.provenance import Provenance

    layout = StorageLayout(base_path)
    trial_storage = TrialStorage(layout)
    raw_dir = layout.raw_slug_dir(slug)

    collector = ClinicalTrialsCollector()
    updated = 0
    errors = 0

    # Load asset for sponsor matching
    asset = AssetStorage(layout).load(slug)
    sponsor_name = asset.sponsor.name.lower() if asset.sponsor else ""

    # Find all clinicaltrials raw files across ALL date directories
    ct_dirs = sorted(raw_dir.glob("*/clinicaltrials"))
    if not ct_dirs:
        console.print(f"[yellow]No raw ClinicalTrials.gov data found for {slug}.[/yellow]")
        raise typer.Exit(code=1)

    # Process all date directories (not just the latest — trials may be spread)
    all_raw_files = []
    for ct_dir in ct_dirs:
        all_raw_files.extend(sorted(ct_dir.glob("*.json")))
    console.print(
        f"Re-normalizing from: {len(ct_dirs)} date dirs, "
        f"{len(all_raw_files)} raw files"
    )

    for raw_file in all_raw_files:
        try:
            raw = json.loads(raw_file.read_text())
            content = json.loads(base64.b64decode(raw["content_base64"]).decode())
            prov = Provenance(**raw["provenance"])
            trial = collector.normalize_study(content, prov)
            # Set is_sponsor_trial
            if trial.is_sponsor_trial is None and sponsor_name:
                lead = (trial.lead_sponsor or "").lower()
                trial.is_sponsor_trial = sponsor_name in lead or lead in sponsor_name
            trial_storage.save(slug, trial)
            updated += 1
        except Exception as exc:
            errors += 1
            console.print(f"[yellow]  Warning: {raw_file.name}: {exc}[/yellow]")

    console.print(
        f"\n[green]Re-normalized {updated} trials[/green]{f', {errors} errors' if errors else ''}"
    )


@app.command(name="re-process-evidence")
def re_process_evidence(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    source: Annotated[
        list[str] | None,
        typer.Option("--source", help="Source types to re-process (default: all)"),
    ] = None,
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Re-process evidence from existing raw data with updated collectors.

    Useful when collector metadata extraction has been improved (better
    dates, titles, etc.) without needing to re-download from APIs.
    Scans raw storage and runs raw_to_evidence() for each item.
    """
    import base64

    layout = StorageLayout(base_path)
    evidence_storage = EvidenceStorage(layout)
    raw_dir = layout.raw_slug_dir(slug)

    if not raw_dir.exists():
        console.print(f"[red]No raw data found for {slug}[/red]")
        raise typer.Exit(code=1)

    # Map source CLI names to raw directory prefixes
    _src_dir_map = {
        "sec": "sec_edgar",
        "ema-epar": "ema_epar",
        "drugs-at-fda": "drugs_at_fda",
    }

    # Find all source type directories
    all_src_types: set[str] = set()
    for date_dir in raw_dir.iterdir():
        if not date_dir.is_dir():
            continue
        for src_dir in date_dir.iterdir():
            if src_dir.is_dir():
                all_src_types.add(src_dir.name)

    # Filter to requested sources
    if source:
        target_prefixes = set()
        for s in source:
            prefix = _src_dir_map.get(s, s.replace("-", "_"))
            target_prefixes.add(prefix)
        process_types = {
            t for t in all_src_types
            if any(t.startswith(p) for p in target_prefixes)
            and not t.endswith(("_pdf", "_filing", "_xml"))
        }
    else:
        process_types = {
            t for t in all_src_types
            if not t.endswith(("_pdf", "_filing", "_xml"))
        }

    console.print(
        f"[bold blue]Re-processing evidence for {slug}[/bold blue]"
    )
    console.print(f"  Source types: {', '.join(sorted(process_types))}")

    updated = 0
    errors = 0

    for src_type in sorted(process_types):
        # Load the appropriate collector
        collector_name = src_type.replace("_", "-")
        # Map back to CLI source name
        reverse_map = {v: k for k, v in _src_dir_map.items()}
        cli_name = reverse_map.get(src_type, collector_name)
        if cli_name not in COLLECTORS:
            # Try without reverse map
            if src_type not in COLLECTORS:
                continue
            cli_name = src_type

        try:
            collector = _load_collector(cli_name)
        except Exception:
            continue

        if not hasattr(collector, "raw_to_evidence"):
            continue

        src_count = 0
        src_errors = 0

        for date_dir in sorted(raw_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            src_dir = date_dir / src_type
            if not src_dir.exists():
                continue

            for raw_file in sorted(src_dir.glob("*.json")):
                try:
                    wrapper = json.loads(raw_file.read_text())
                    content_b64 = wrapper.get("content_base64", "")
                    if not content_b64:
                        continue
                    raw_bytes = base64.b64decode(content_b64)
                    raw_data = json.loads(raw_bytes.decode("utf-8"))
                    prov_data = wrapper.get("provenance", {})

                    from trial_data.models.provenance import Provenance

                    prov = Provenance(**prov_data)

                    evidence = collector.raw_to_evidence(
                        raw_data, slug, prov,
                    )
                    if evidence is not None:
                        evidence_storage.save(evidence)
                        src_count += 1
                except Exception:
                    src_errors += 1

        if src_count or src_errors:
            console.print(
                f"  {cli_name}: {src_count} processed"
                f"{f', {src_errors} errors' if src_errors else ''}"
            )
        updated += src_count
        errors += src_errors

    console.print(
        f"\n[green]Re-processed {updated} evidence items[/green]"
        f"{f', {errors} errors' if errors else ''}"
    )


@app.command(name="extract-text")
def extract_text(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    source: Annotated[
        list[str] | None,
        typer.Option("--source", help="Source types to process (default: all)"),
    ] = None,
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Re-extract text from stored raw PDFs and HTML documents.

    Useful after installing pdfplumber or when extraction logic improves.
    Scans raw storage for PDF and HTML files, extracts text, and updates
    the corresponding evidence items with content_text.
    """
    import base64
    import re

    layout = StorageLayout(base_path)
    raw_dir = layout.raw_slug_dir(slug)

    if not raw_dir.exists():
        console.print(f"[red]No raw data found for {slug}[/red]")
        raise typer.Exit(code=1)

    nct_re = re.compile(r"NCT\d{8}")
    updated = 0
    errors = 0
    skipped = 0

    # Find all source type directories
    source_types = set()
    for date_dir in raw_dir.iterdir():
        if not date_dir.is_dir():
            continue
        for src_dir in date_dir.iterdir():
            if src_dir.is_dir():
                source_types.add(src_dir.name)

    # Filter to requested sources or PDF/HTML types
    pdf_sources = {
        "drugs_at_fda_pdf", "ema_epar_pdf",
        "sec_edgar_filing", "dailymed_xml",
    }
    if source:
        # Map CLI names to raw source_type directory names
        target_sources = set()
        for s in source:
            target_sources.add(s.replace("-", "_"))
            target_sources.add(s.replace("-", "_") + "_pdf")
            target_sources.add(s.replace("-", "_") + "_filing")
            target_sources.add(s.replace("-", "_") + "_xml")
        process_sources = source_types & target_sources
    else:
        process_sources = source_types & pdf_sources

    console.print(
        f"[bold blue]Extracting text from raw files "
        f"for {slug}...[/bold blue]"
    )
    console.print(f"  Source types: {', '.join(sorted(process_sources))}")

    try:
        import pdfplumber
    except ImportError:
        pdfplumber = None  # type: ignore[assignment]
        console.print(
            "[yellow]pdfplumber not installed — "
            "PDF extraction disabled[/yellow]"
        )

    for date_dir in sorted(raw_dir.iterdir()):
        if not date_dir.is_dir():
            continue
        for src_name in sorted(process_sources):
            src_dir = date_dir / src_name
            if not src_dir.exists():
                continue

            for raw_file in sorted(src_dir.glob("*.json")):
                try:
                    wrapper = json.loads(raw_file.read_text())
                    content_b64 = wrapper.get("content_base64", "")
                    if not content_b64:
                        skipped += 1
                        continue

                    raw_bytes = base64.b64decode(content_b64)
                    content_type = (
                        wrapper.get("provenance", {}).get("content_type", "")
                        or ""
                    )
                    extracted_text = None

                    if "pdf" in content_type or src_name.endswith("_pdf"):
                        if pdfplumber:
                            import io

                            try:
                                with pdfplumber.open(
                                    io.BytesIO(raw_bytes)
                                ) as pdf:
                                    pages = []
                                    for page in pdf.pages:
                                        t = page.extract_text()
                                        if t:
                                            pages.append(t)
                                    extracted_text = "\n\n".join(pages)
                            except Exception:
                                pass
                    elif "html" in content_type or "xml" in content_type:
                        import trafilatura

                        html = raw_bytes.decode("utf-8", errors="replace")
                        extracted_text = trafilatura.extract(html)

                    if extracted_text:
                        nct_ids = sorted(set(nct_re.findall(extracted_text)))
                        console.print(
                            f"  [green]{raw_file.name[:20]}... "
                            f"{len(extracted_text)} chars, "
                            f"{len(nct_ids)} NCT IDs[/green]"
                        )
                        updated += 1
                    else:
                        skipped += 1

                except Exception as exc:
                    errors += 1
                    console.print(
                        f"[yellow]  Error: {raw_file.name}: {exc}[/yellow]"
                    )

    console.print(
        f"\n[green]Text extraction: {updated} processed, "
        f"{skipped} skipped, {errors} errors[/green]"
    )


@app.command()
def info(
    slug: Annotated[str, typer.Argument(help="Asset slug to show info for")],
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Show asset summary."""
    layout = StorageLayout(base_path)
    asset_storage = AssetStorage(layout)
    trial_storage = TrialStorage(layout)
    evidence_storage = EvidenceStorage(layout)
    event_storage = EventStorage(layout)

    try:
        asset = asset_storage.load(slug)
    except FileNotFoundError:
        console.print(f"[red]Asset not found: {slug}[/red]")
        raise typer.Exit(code=1)

    # Asset details
    console.print(f"\n[bold]{asset.name}[/bold]  ({asset.slug})")
    console.print(f"  Sponsor:    {asset.sponsor.name}")
    if asset.indication:
        console.print(f"  Indication: {asset.indication}")
    if asset.synonyms:
        console.print(f"  Synonyms:   {', '.join(asset.synonyms)}")

    # Data counts
    trial_count = trial_storage.get_count(slug)
    evidence_count = evidence_storage.get_count(slug)
    event_count = event_storage.get_event_count(slug)

    console.print()
    table = Table(title="Data Counts")
    table.add_column("Type", style="cyan")
    table.add_column("Count", justify="right", style="green")
    table.add_row("Trials", str(trial_count))
    table.add_row("Evidence", str(evidence_count))
    table.add_row("Events", str(event_count))
    console.print(table)


@app.command()
def export(
    slug: Annotated[str, typer.Argument(help="Asset slug to export")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output file path"),
    ] = None,
    format: Annotated[
        str,
        typer.Option("--format", "-f", help="Export format: dataset (unified) or legacy"),
    ] = "dataset",
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Export collected data as JSON."""
    layout = StorageLayout(base_path)
    asset_storage = AssetStorage(layout)
    trial_storage = TrialStorage(layout)
    evidence_storage = EvidenceStorage(layout)

    try:
        asset = asset_storage.load(slug)
    except FileNotFoundError:
        console.print(f"[red]Asset not found: {slug}[/red]")
        raise typer.Exit(code=1)

    if format == "dataset":
        # Try to load existing dataset first; rebuild if not found
        dataset_storage = DatasetStorage(layout)
        if dataset_storage.exists(slug):
            dataset = dataset_storage.load(slug)
        else:
            from trial_data.models.dataset import DrugDataset

            trials = trial_storage.list_all(slug)
            evidence = evidence_storage.list_all(slug)
            dataset = DrugDataset.build(
                asset=asset, trials=trials, evidence=evidence, sources_queried=[]
            )

        console.print(
            f"  Exporting dataset: {dataset.collection.trial_count} trials, "
            f"{dataset.collection.evidence_count} evidence, "
            f"{len(dataset.sources)} sources"
        )
        json_output = dataset.model_dump_json(indent=2)
    else:
        # Legacy format: flat dict with trials and evidence lists
        result: dict[str, list] = {}
        trials = trial_storage.list_all(slug)
        result["trials"] = [t.model_dump(mode="json") for t in trials]
        evidence = evidence_storage.list_all(slug)
        result["evidence"] = [e.model_dump(mode="json") for e in evidence]
        console.print(f"  Exporting {len(trials)} trials, {len(evidence)} evidence items")
        json_output = json.dumps(result, indent=2, default=str)

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json_output)
        console.print(f"\n[green]Exported to {output}[/green]")
    else:
        console.print(json_output)


@app.command()
def sources() -> None:
    """List all available data sources."""
    table = Table(title="Available Data Sources")
    table.add_column("Source", style="cyan", no_wrap=True)
    table.add_column("Description", style="white")
    table.add_column("Rate Limit", style="yellow", no_wrap=True)

    for name in sorted(SOURCE_INFO):
        description, rate_limit = SOURCE_INFO[name]
        table.add_row(name, description, rate_limit)

    console.print(table)


@app.command()
def init(
    slug: Annotated[str, typer.Argument(help="Asset slug (lowercase, hyphens only)")],
    name: Annotated[
        str | None,
        typer.Option("--name", help="Display name for the asset"),
    ] = None,
    sponsor: Annotated[
        str | None,
        typer.Option("--sponsor", help="Sponsor company name"),
    ] = None,
    indication: Annotated[
        str | None,
        typer.Option("--indication", help="Primary indication"),
    ] = None,
    synonyms: Annotated[
        list[str] | None,
        typer.Option("--synonym", help="Drug synonym (repeatable)"),
    ] = None,
    ticker: Annotated[
        str | None,
        typer.Option("--ticker", help="SEC ticker symbol for sponsor"),
    ] = None,
    cik: Annotated[
        str | None,
        typer.Option("--cik", help="SEC CIK number for sponsor"),
    ] = None,
    mechanism: Annotated[
        str | None,
        typer.Option("--mechanism", help="Mechanism of action (e.g., 'third-generation EGFR TKI')"),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option("--target", help="Drug target (e.g., 'EGFR')"),
    ] = None,
    drug_class: Annotated[
        str | None,
        typer.Option("--drug-class", help="Drug class names, comma-separated"),
    ] = None,
    no_enrich: Annotated[
        bool,
        typer.Option("--no-enrich", help="Skip auto-discovery from CT.gov/SEC"),
    ] = False,
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Create a new asset configuration with optional auto-discovery."""
    from trial_data.models.asset import Asset

    layout = StorageLayout(base_path)
    asset_storage = AssetStorage(layout)

    if asset_storage.exists(slug):
        console.print(f"[red]Asset already exists: {slug}[/red]")
        raise typer.Exit(code=1)

    display_name = name or slug.replace("-", " ").upper()

    # --- Phase 1: CT.gov discovery ---
    discovered_sponsor = None
    discovered_indication = None
    discovered_synonyms: list[str] = []

    if not no_enrich and not sponsor:
        try:
            from trial_data.collectors.clinicaltrials import ClinicalTrialsCollector
            from trial_data.discovery.enrichment import discover_from_ctgov

            console.print(f'\nSearching ClinicalTrials.gov for "{display_name}"...')
            with ClinicalTrialsCollector() as ct_collector:
                ctgov_result = discover_from_ctgov(display_name, ct_collector)

            if ctgov_result.sponsor:
                s = ctgov_result.sponsor
                console.print(
                    f"Found {ctgov_result.total_studies_searched} Phase 2+ interventional trials\n"
                )
                console.print(f"  Sponsor: {s.name} ({s.trial_count}/{s.total_trials} trials)")
                if ctgov_result.indication:
                    console.print(f"  Indication: {ctgov_result.indication.name}")
                if ctgov_result.suggested_synonyms:
                    console.print(f"  Synonyms: {', '.join(ctgov_result.suggested_synonyms)}")

                if typer.confirm("\nUse discovered values?", default=True):
                    discovered_sponsor = s.name
                    if ctgov_result.indication:
                        discovered_indication = ctgov_result.indication.name
                    discovered_synonyms = ctgov_result.suggested_synonyms
            else:
                console.print("[yellow]No Phase 2+ trials found on CT.gov.[/yellow]")
        except Exception as exc:
            console.print(f"[yellow]CT.gov discovery failed ({exc}), continuing manually.[/yellow]")

    # --- Resolve final values (CLI flags override discovered) ---
    sponsor_name = sponsor or discovered_sponsor or typer.prompt("Sponsor name")
    final_indication = indication or discovered_indication
    final_synonyms = list(synonyms or []) or discovered_synonyms
    final_ticker = ticker
    final_cik = cik

    # --- Phase 2: SEC discovery ---
    # Auto-lookup CIK from explicit ticker (runs even with --no-enrich)
    if ticker and not cik:
        try:
            from trial_data.collectors.sec_edgar import SECEdgarCollector

            console.print(f'\nLooking up CIK for ticker "{ticker}"...')
            with SECEdgarCollector() as sec_collector:
                final_cik = sec_collector.lookup_cik(ticker)
            if final_cik:
                console.print(f"  Found CIK: {final_cik}")
        except Exception as exc:
            console.print(f"[yellow]CIK lookup failed ({exc}), skipping.[/yellow]")

    # Discover ticker + CIK from sponsor name
    if not no_enrich and not ticker and not cik:
        try:
            from trial_data.collectors.sec_edgar import SECEdgarCollector
            from trial_data.discovery.enrichment import discover_sec_info

            console.print(f'\nLooking up SEC info for "{sponsor_name}"...')
            with SECEdgarCollector() as sec_collector:
                sec_result = discover_sec_info(sponsor_name, sec_collector)

            if sec_result:
                console.print(
                    f"  Found: {sec_result.company_title} "
                    f"(ticker={sec_result.ticker}, "
                    f"CIK={sec_result.cik})"
                )
                if typer.confirm("Use SEC info?", default=True):
                    final_ticker = sec_result.ticker
                    final_cik = sec_result.cik
            else:
                console.print("[dim]No SEC match found.[/dim]")
        except Exception as exc:
            console.print(f"[yellow]SEC discovery failed ({exc}), skipping.[/yellow]")

    # --- Create asset ---
    drug_class_names = [c.strip() for c in drug_class.split(",")] if drug_class else []

    asset = Asset.create(
        name=display_name,
        sponsor_name=sponsor_name,
        slug=slug,
        synonyms=final_synonyms if final_synonyms else None,
        ticker=final_ticker,
        cik=final_cik,
        indication=final_indication,
    )
    # Set optional fields not covered by create()
    if mechanism:
        asset.mechanism_of_action = mechanism
    if target:
        asset.drug_target = target
    if drug_class_names:
        asset.drug_class_names = drug_class_names

    path = asset_storage.save(asset)
    layout.ensure_dirs(slug)

    # --- Summary ---
    console.print(f"\n[green]Created asset: {asset.name}[/green]")
    console.print(f"  Config: {path}")
    console.print(f"  Slug:   {asset.slug}")
    sponsor_line = f"  Sponsor: {asset.sponsor.name}"
    if asset.sponsor.ticker:
        sponsor_line += f" ({asset.sponsor.ticker}"
        if asset.sponsor.cik:
            sponsor_line += f" / CIK {asset.sponsor.cik}"
        sponsor_line += ")"
    console.print(sponsor_line)
    if asset.indication:
        console.print(f"  Indication: {asset.indication}")
    if asset.synonyms:
        console.print(f"  Synonyms: {', '.join(asset.synonyms)}")


@app.command()
def research(
    slug: Annotated[str, typer.Argument(help="Asset slug to research")],
    scenario: Annotated[
        str,
        typer.Option("--scenario", help="Research scenario: discovery or gap_filling"),
    ] = "discovery",
    search_backend: Annotated[
        str,
        typer.Option("--search-backend", help="Search backend: openai or tavily"),
    ] = "openai",
    llm_provider: Annotated[
        str,
        typer.Option("--llm-provider", help="LLM provider: openai or anthropic"),
    ] = "openai",
    llm_model: Annotated[
        str | None,
        typer.Option("--llm-model", help="LLM model override"),
    ] = None,
    search_only: Annotated[
        bool,
        typer.Option("--search-only", help="Only run search, skip LLM extraction"),
    ] = False,
    max_results: Annotated[
        int,
        typer.Option("--max-results", "-n", help="Max search results per query"),
    ] = 10,
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Run LLM-powered web research to discover or fill gaps in collected data."""
    from trial_data.collectors.research import ResearchCollector

    layout = StorageLayout(base_path)
    asset_storage = AssetStorage(layout)
    raw_storage = RawStorage(layout)
    evidence_storage = EvidenceStorage(layout)

    try:
        asset = asset_storage.load(slug)
    except FileNotFoundError:
        console.print(f"[red]Asset not found: {slug}[/red]")
        raise typer.Exit(code=1)

    layout.ensure_dirs(slug)

    # Load .env for API keys
    from trial_data.agents.lineage_agent import LineageAgent

    LineageAgent._load_dotenv()

    # Load collection report if available (for gap-filling context)
    report = None
    report_path = layout.processed_slug_dir(slug) / "collection_report.json"
    if report_path.exists():
        report = CollectionReport.model_validate_json(report_path.read_text())

    collector = ResearchCollector(
        search_backend_name=search_backend,
        llm_provider=llm_provider,
        llm_model=llm_model,
        max_search_results=max_results,
    )

    try:
        if search_only:
            console.print(
                f"\n[bold blue]Running {scenario} search (no LLM extraction)...[/bold blue]"
            )
            queries, results = collector.search_only(
                asset, report=report, scenario=scenario, max_per_query=max_results
            )
            console.print(f"\n[green]Queries generated ({len(queries)}):[/green]")
            for q in queries:
                console.print(f"  - {q}")
            console.print(f"\n[green]Search results ({len(results)}):[/green]")
            for r in results:
                console.print(f"  [{r.source_domain}] {r.title}")
                console.print(f"    {r.url}")
            return

        console.print(f"\n[bold blue]Running {scenario} research...[/bold blue]")

        raw_count = 0
        new_count = 0
        for raw_fetch in collector.collect_for_asset(
            asset, report=report, scenario=scenario, max_per_query=max_results
        ):
            raw_count += 1
            _path, is_duplicate = raw_storage.store(slug, raw_fetch)
            if is_duplicate:
                continue
            new_count += 1

            try:
                raw_data = json.loads(raw_fetch.content.decode("utf-8"))
                evidence = collector.raw_to_evidence(raw_data, slug, raw_fetch.provenance)
                evidence_storage.save(evidence)
            except Exception as exc:
                console.print(f"[yellow]  Warning: failed to process finding: {exc}[/yellow]")

        console.print(f"\n[green]Research complete:[/green] {raw_count} findings, {new_count} new")

        # Rebuild dataset to include new evidence
        trial_storage = TrialStorage(layout)
        source_reports = [
            SourceReport(source="research", status=SourceStatus.SUCCESS, item_count=new_count)
        ]
        _build_dataset(
            slug, asset, ["research"], source_reports, layout, trial_storage, evidence_storage
        )

    finally:
        collector.close()


@app.command(name="build-events")
def build_events(
    slug: Annotated[str, typer.Argument(help="Asset slug to build events for")],
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Build event log from trials and evidence."""
    from trial_data.builders.event_builder import EventBuilder

    layout = StorageLayout(base_path)
    asset_storage = AssetStorage(layout)
    trial_storage = TrialStorage(layout)
    evidence_storage = EvidenceStorage(layout)
    event_storage = EventStorage(layout)

    try:
        asset_storage.load(slug)
    except FileNotFoundError:
        console.print(f"[red]Asset not found: {slug}[/red]")
        raise typer.Exit(code=1)

    trials = trial_storage.list_all(slug)
    evidence = evidence_storage.list_all(slug)

    if not trials:
        console.print(f"[yellow]No trials found for {slug}. Run 'collect' first.[/yellow]")
        raise typer.Exit(code=1)

    console.print(
        f"\n[bold blue]Building events for {slug}...[/bold blue]"
        f"\n  Trials: {len(trials)}, Evidence: {len(evidence)}"
    )

    builder = EventBuilder(slug)
    event_log = builder.build_event_log(trials, evidence)

    # Save event log
    log_path = event_storage.save_log(event_log)

    # Build and save evidence index
    index_path = evidence_storage.save_index(slug)

    # Print summary
    from collections import Counter

    type_counts = Counter(e.event_type.value for e in event_log.events)
    dates = [e.event_date for e in event_log.events]

    console.print(f"\n[green]Event log saved:[/green] {log_path}")
    console.print(f"[green]Evidence index saved:[/green] {index_path}")

    table = Table(title="Event Summary")
    table.add_column("Event Type", style="cyan")
    table.add_column("Count", justify="right", style="green")
    for event_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        table.add_row(event_type, str(count))
    table.add_row("[bold]Total[/bold]", f"[bold]{len(event_log.events)}[/bold]")
    console.print(table)

    if dates:
        console.print(f"\n  Date range: {min(dates)} to {max(dates)}")


def _append_cto_edges(
    graph,
    layout: StorageLayout,
) -> int:
    """Load CTO edges and append them to the graph for visual comparison.

    Parameters
    ----------
    graph:
        An ``AssetGraph`` instance to which CTO edges will be appended.
    layout:
        Storage layout for locating the CTO cache file.

    Returns
    -------
    Number of CTO edges added.
    """
    from trial_data.eval.cto_loader import load_cto_edges
    from trial_data.models.derived import GraphEdge

    trial_nct_ids = set(graph.trial_nodes.keys())
    cache_path = layout.cto_cache_path()
    cto_edges = load_cto_edges(cache_path, nct_ids=trial_nct_ids)

    added = 0
    for cto_edge in cto_edges:
        edge_type = "cto_strong" if cto_edge.is_strong else "cto_weak"
        metadata: dict[str, str] = {}
        if cto_edge.cross_encoder_score is not None:
            metadata["cross_encoder_score"] = str(
                cto_edge.cross_encoder_score
            )
        graph.edges.append(
            GraphEdge(
                source_id=cto_edge.source_nct_id,
                target_id=cto_edge.target_nct_id,
                edge_type=edge_type,
                edge_category="cto",
                metadata=metadata,
            )
        )
        added += 1

    # Update edge counts
    from collections import Counter as _Ctr

    graph.edge_counts = dict(
        _Ctr(e.edge_type for e in graph.edges)
    )
    return added


@app.command(name="build-lineage")
def build_lineage(
    slug: Annotated[str, typer.Argument(help="Asset slug to build lineage for")],
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
    llm_provider: Annotated[
        str,
        typer.Option("--llm-provider", help="LLM provider (openai, gemini)"),
    ] = "openai",
    llm_model: Annotated[
        str | None,
        typer.Option("--llm-model", help="LLM model override"),
    ] = None,
    include_cto: Annotated[
        bool,
        typer.Option(
            "--include-cto",
            help="Include CTO dataset edges in the graph for visual comparison",
        ),
    ] = False,
) -> None:
    """Build trial lineage and asset graph using the agentic pipeline."""
    from trial_data.builders.event_builder import EventBuilder
    from trial_data.builders.graph_builder import GraphBuilder

    layout = StorageLayout(base_path)
    asset_storage = AssetStorage(layout)
    trial_storage = TrialStorage(layout)
    evidence_storage = EvidenceStorage(layout)
    event_storage = EventStorage(layout)

    try:
        asset = asset_storage.load(slug)
    except FileNotFoundError:
        console.print(f"[red]Asset not found: {slug}[/red]")
        raise typer.Exit(code=1)

    trials = trial_storage.list_all(slug)
    evidence = evidence_storage.list_all(slug)

    if not trials:
        console.print(f"[yellow]No trials found for {slug}. Run 'collect' first.[/yellow]")
        raise typer.Exit(code=1)

    # Tag trials as sponsor vs third-party
    sponsor_name = asset.sponsor.name.lower()
    sponsor_aliases = {a.lower() for a in asset.sponsor.aliases} | {sponsor_name}
    n_sponsor = 0
    for t in trials:
        lead = (t.lead_sponsor or "").lower()
        if lead and any(alias in lead or lead in alias for alias in sponsor_aliases):
            t.is_sponsor_trial = True
            n_sponsor += 1
        else:
            t.is_sponsor_trial = False

    console.print(
        f"\n[bold blue]Building lineage for {slug}...[/bold blue]"
        f"\n  Trials: {len(trials)} ({n_sponsor} sponsor, "
        f"{len(trials) - n_sponsor} third-party), Evidence: {len(evidence)}"
    )

    # Load or build event log
    event_log = event_storage.load_log(slug)
    if not event_log.events:
        console.print("  No event log found, building events first...")
        builder = EventBuilder(slug)
        event_log = builder.build_event_log(trials, evidence)
        event_storage.save_log(event_log)

    # Classify trial roles and print distribution
    from trial_data.builders.trial_role import classify_trial_roles

    role_counts: dict[str, int] = {}
    for t in trials:
        for r in classify_trial_roles(t):
            role_counts[r.value] = role_counts.get(r.value, 0) + 1
    sorted_roles = sorted(role_counts.items(), key=lambda x: -x[1])
    role_summary = ", ".join(f"{v} {k}" for k, v in sorted_roles)
    console.print(f"  Trial roles: {role_summary}")

    # Build lineage with agentic pipeline
    from trial_data.agents.agentic_lineage import AgenticLineageAgent
    from trial_data.builders.document_index import DocumentIndex
    from trial_data.models.enriched_lineage import EnrichedLineageResult

    console.print("\n[bold blue]Running agentic document-grounded pipeline...[/bold blue]")

    # Step 1: Build document index
    evidence_dict = {e.id: e for e in evidence}
    doc_index_builder = DocumentIndex(slug, layout, trials, evidence)
    doc_index = doc_index_builder.build()

    n_with_docs = sum(
        1 for docs in doc_index.trial_documents.values() if docs
    )
    n_docs = len(doc_index.document_trials)
    console.print(
        f"  Document index: {n_with_docs} trials referenced in "
        f"{n_docs} documents"
    )

    # Step 2: Run orchestrating agent
    sponsor_name = asset.sponsor.name if hasattr(asset, "sponsor") else None
    agent = AgenticLineageAgent(
        slug=slug,
        layout=layout,
        trials=trials,
        evidence_items=evidence_dict,
        document_index=doc_index,
        provider=llm_provider,
        model=llm_model or "gpt-5.4",
        primary_sponsor=sponsor_name,
    )
    enriched_edges = agent.build_lineage()
    console.print(f"  Agentic pipeline: {len(enriched_edges)} edges")

    # Step 3: Save results
    from collections import Counter as _Counter
    from datetime import datetime as _dt

    tier_counts = _Counter(
        e.evidence_tier.value for e in enriched_edges
    )
    tier_summary = ", ".join(
        f"Tier {k.split('_')[1]}: {v}"
        for k, v in sorted(tier_counts.items())
    )
    console.print(f"  Evidence tiers: {tier_summary or 'none'}")

    enriched_result = EnrichedLineageResult(
        asset_slug=slug,
        pipeline_version="agentic_v1",
        generated_at=_dt.utcnow(),
        trial_cross_refs={},
        edges=enriched_edges,
        llm_model=llm_model or "gpt-5.4",
    )
    agentic_path = layout.agentic_lineage_path(slug)
    agentic_path.parent.mkdir(parents=True, exist_ok=True)
    agentic_path.write_text(
        enriched_result.model_dump_json(indent=2)
    )
    console.print(
        f"\n[green]Agentic lineage saved:[/green] {agentic_path}"
    )

    # Convert to standard TrialLineage for graph builder
    lineage_edges = [e.to_trial_lineage() for e in enriched_edges]

    lineage_path = layout.lineage_path(slug)
    lineage_path.parent.mkdir(parents=True, exist_ok=True)
    lineage_data = [
        edge.model_dump(mode="json") for edge in lineage_edges
    ]
    lineage_path.write_text(
        json.dumps(lineage_data, indent=2, default=str)
    )
    console.print(f"[green]Lineage saved:[/green] {lineage_path}")

    # Build graph (pass doc_index for document→trial edges)
    graph_builder = GraphBuilder()
    graph = graph_builder.build_graph(
        trials, evidence, lineage_edges, event_log,
        asset=asset, document_index=doc_index,
    )

    if include_cto:
        n_cto = _append_cto_edges(graph, layout)
        console.print(f"  CTO edges added: {n_cto}")

    graph_path = event_storage.save_graph(graph)
    console.print(f"[green]Graph saved:[/green] {graph_path}")

    console.print(
        f"\n  Trial nodes: {graph.trial_count}"
        f"\n  Milestone nodes: {graph.milestone_count}"
        f"\n  Total edges: {len(graph.edges)}"
    )

    if enriched_edges:
        console.print(
            f"\n  Strategic lineage edges: {len(enriched_edges)}"
        )
        for edge in enriched_edges[:10]:
            console.print(
                f"    {edge.source_nct_id} -> {edge.target_nct_id} "
                f"({edge.relationship_type.value}, "
                f"tier={edge.evidence_tier.value})"
            )
        if len(enriched_edges) > 10:
            console.print(
                f"    ... and {len(enriched_edges) - 10} more"
            )

    # Print API usage summary
    try:
        from trial_data.agents.providers import get_usage_summary
        usage = get_usage_summary()
        if usage:
            total = usage.pop("_total_estimated_cost_usd", 0)
            console.print(f"\n  [dim]API usage:[/dim]")
            for model_name, stats in usage.items():
                console.print(
                    f"    [dim]{model_name}: {stats['calls']} calls, "
                    f"{stats['input_tokens']:,} in / "
                    f"{stats['output_tokens']:,} out, "
                    f"~${stats['estimated_cost_usd']:.2f}[/dim]"
                )
            console.print(f"    [dim]Total estimated: ~${total:.2f}[/dim]")
    except Exception:
        pass


@app.command(name="refresh-nodes")
def refresh_nodes(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
    include_cto: Annotated[
        bool,
        typer.Option("--include-cto", help="Include CTO edges"),
    ] = False,
    copy_to_viz: Annotated[
        bool,
        typer.Option("--copy-to-viz", help="Copy graph.json to viz/public/data/<slug>/"),
    ] = True,
) -> None:
    """Refresh node metadata and re-assemble graph.json.

    Refreshes trial and document node metadata (roles, sponsor tagging,
    document titles/dates) WITHOUT re-running edge inference. Uses
    existing lineage edges from disk.
    """
    import json as _json

    from trial_data.builders.event_builder import EventBuilder
    from trial_data.builders.graph_builder import GraphBuilder
    from trial_data.models.extraction import TrialLineage as TrialLineageModel

    layout = StorageLayout(base_path)
    asset_storage = AssetStorage(layout)
    trial_storage = TrialStorage(layout)
    evidence_storage = EvidenceStorage(layout)
    event_storage = EventStorage(layout)

    try:
        asset = asset_storage.load(slug)
    except FileNotFoundError:
        console.print(f"[red]Asset not found: {slug}[/red]")
        raise typer.Exit(code=1)

    trials = trial_storage.list_all(slug)
    evidence = evidence_storage.list_all(slug)

    if not trials:
        console.print(f"[yellow]No trials for {slug}.[/yellow]")
        raise typer.Exit(code=1)

    # Tag sponsor
    sponsor_aliases = {a.lower() for a in asset.sponsor.aliases} | {asset.sponsor.name.lower()}
    for t in trials:
        lead = (t.lead_sponsor or "").lower()
        t.is_sponsor_trial = bool(
            lead and any(alias in lead or lead in alias for alias in sponsor_aliases)
        )

    # Load existing lineage
    lineage_path = layout.lineage_path(slug)
    lineage_edges: list[TrialLineageModel] = []
    if lineage_path.exists():
        raw = _json.loads(lineage_path.read_text())
        lineage_edges = [TrialLineageModel.model_validate(e) for e in raw]
        console.print(f"  Loaded {len(lineage_edges)} lineage edges from {lineage_path.name}")
    else:
        console.print(
            "[yellow]  No lineage.json — no strategic edges"
            "[/yellow]"
        )

    # Load or build event log
    event_log = event_storage.load_log(slug)
    if not event_log.events:
        builder = EventBuilder(slug)
        event_log = builder.build_event_log(trials, evidence)
        event_storage.save_log(event_log)

    # Classify and print role distribution
    from trial_data.builders.trial_role import classify_trial_roles

    role_counts: dict[str, int] = {}
    for t in trials:
        for r in classify_trial_roles(t):
            role_counts[r.value] = role_counts.get(r.value, 0) + 1
    sorted_roles = sorted(role_counts.items(), key=lambda x: -x[1])
    role_summary = ", ".join(f"{v} {k}" for k, v in sorted_roles)
    console.print(f"  Trial roles: {role_summary}")

    # Build document index for document→trial edges
    from trial_data.builders.document_index import DocumentIndex

    doc_idx_builder = DocumentIndex(slug, layout, trials, evidence)
    _doc_index = doc_idx_builder.build()

    # Build graph
    graph_builder = GraphBuilder()
    graph = graph_builder.build_graph(
        trials, evidence, lineage_edges, event_log,
        asset=asset, document_index=_doc_index,
    )

    if include_cto:
        n_cto = _append_cto_edges(graph, layout)
        console.print(f"  CTO edges added: {n_cto}")

    graph_path = event_storage.save_graph(graph)
    console.print(f"[green]Graph saved:[/green] {graph_path}")
    console.print(
        f"  {graph.trial_count} trials, "
        f"{len(graph.document_nodes)} documents, "
        f"{graph.milestone_count} milestones, "
        f"{len(graph.edges)} edges"
    )

    if copy_to_viz:
        viz_dir = Path("viz/public/data") / slug
        viz_dir.mkdir(parents=True, exist_ok=True)
        viz_path = viz_dir / "graph.json"
        import shutil

        shutil.copy2(graph_path, viz_path)
        console.print(f"[green]Copied to viz:[/green] {viz_path}")


@app.command(name="eval-decisions")
def eval_decisions(
    slug: Annotated[str, typer.Argument(help="Asset slug to evaluate")],
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            help="Episode mode: edge, wave, sequential, temporal_3, temporal_6, temporal_12",
        ),
    ] = "edge",
    eval_mode: Annotated[
        str,
        typer.Option("--eval-mode", help="Eval mode: prediction, ranking, wave, temporal"),
    ] = "prediction",
    model: Annotated[
        str,
        typer.Option("--model", help="LLM model for evaluation"),
    ] = "gpt-4o",
    context_level: Annotated[
        int,
        typer.Option("--context-level", help="Context: 0=none, 1=minimal, 2=full"),
    ] = 2,
    wave_window: Annotated[
        int,
        typer.Option("--wave-window", help="Wave clustering window in months"),
    ] = 9,
    blind: Annotated[
        bool,
        typer.Option("--blind", help="Blind drug/sponsor names with tokens"),
    ] = False,
    max_episodes: Annotated[
        int | None,
        typer.Option("--max-episodes", help="Limit number of episodes"),
    ] = None,
    episodes_only: Annotated[
        bool,
        typer.Option("--episodes-only", help="Build episodes without LLM eval"),
    ] = False,
    ablation: Annotated[
        bool,
        typer.Option("--ablation", help="Run all 3 context levels and compare"),
    ] = False,
    temporal_compare: Annotated[
        bool,
        typer.Option(
            "--temporal-compare",
            help="Run temporal mode with 3m, 6m, and 12m windows and compare",
        ),
    ] = False,
    export_training: Annotated[
        bool,
        typer.Option("--export-training", help="Export episodes as JSONL for fine-tuning"),
    ] = False,
    cutoff_date: Annotated[
        str,
        typer.Option("--cutoff-date", help="Model training cutoff (YYYY-MM-DD)"),
    ] = "2023-10-01",
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Evaluate LLM decision prediction on clinical development strategy."""
    import time
    from datetime import date as date_type

    from trial_data.eval.decision_evaluator import run_evaluation

    t_start = time.monotonic()

    layout = StorageLayout(base_path)

    # Parse cutoff date
    try:
        cutoff = date_type.fromisoformat(cutoff_date)
    except ValueError:
        console.print(f"[red]Invalid cutoff date: {cutoff_date}[/red]")
        raise typer.Exit(code=1)

    # Check asset exists
    asset_storage = AssetStorage(layout)
    if not asset_storage.exists(slug):
        console.print(f"[red]Asset not found: {slug}[/red]")
        raise typer.Exit(code=1)

    # Sanitize model name for filenames (google/gemini-3 → google_gemini-3)
    model_safe = model.replace("/", "_")

    if ablation:
        # Run all 3 context levels
        console.print(f"[bold blue]Ablation study: {slug}[/bold blue]")
        console.print(f"  Mode: {mode}, Eval: {eval_mode}, Model: {model}\n")

        for level in [0, 1, 2]:
            console.print(f"[bold]--- Context Level {level} ---[/bold]")
            episodes, report = run_evaluation(
                slug=slug,
                layout=layout,
                mode=mode,
                eval_mode=eval_mode,
                model=model,
                context_level=level,
                wave_window=wave_window,
                blind=blind,
                max_episodes=max_episodes,
                cutoff_date=cutoff,
                episodes_only=False,
            )
            if report:
                _print_eval_report(report)

            # Save report
            out_path = layout.derived_slug_dir(slug) / (
                f"decision_eval_{model_safe}_{mode}_{eval_mode}_L{level}.json"
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if report:
                out_path.write_text(report.model_dump_json(indent=2))
                console.print(f"  Saved: {out_path}\n")

        # Print usage summary
        from trial_data.agents.providers import get_usage_summary

        usage = get_usage_summary()
        if usage:
            console.print(f"\n[dim]API usage: {json.dumps(usage, indent=2)}[/dim]")
        elapsed = time.monotonic() - t_start
        console.print(f"[dim]Elapsed: {elapsed:.0f}s ({elapsed / 60:.1f}m)[/dim]")
        return

    if temporal_compare:
        # Run temporal mode with 3m, 6m, and 12m windows
        console.print(f"[bold blue]Temporal comparison: {slug}[/bold blue]")
        console.print(f"  Model: {model}, Context: L{context_level}\n")

        for window in [3, 6, 12]:
            temporal_mode = f"temporal_{window}"
            label = {3: "Quarterly", 6: "Semi-annual", 12: "Annual"}[window]
            console.print(f"[bold]--- {label} ({window}m windows) ---[/bold]")
            episodes, report = run_evaluation(
                slug=slug,
                layout=layout,
                mode=temporal_mode,
                eval_mode="temporal",
                model=model,
                context_level=context_level,
                wave_window=window,
                blind=blind,
                max_episodes=max_episodes,
                cutoff_date=cutoff,
                episodes_only=episodes_only,
            )

            if episodes_only:
                console.print(f"  Episodes: {len(episodes)}")
                # Print window summary
                for ep in episodes:
                    n_trials = len(ep.window_actions)
                    novel = sum(1 for a in ep.window_actions if a.is_novel_indication)
                    console.print(
                        f"    {ep.episode_id}: {n_trials} trials "
                        f"({novel} novel indications)"
                    )
            elif report:
                _print_temporal_report(report)

                # Save report
                out_path = layout.derived_slug_dir(slug) / (
                    f"decision_eval_{model_safe}_{temporal_mode}_temporal_L{context_level}.json"
                )
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(report.model_dump_json(indent=2))
                console.print(f"  Saved: {out_path}\n")

        # Print usage summary
        from trial_data.agents.providers import get_usage_summary

        usage = get_usage_summary()
        if usage:
            console.print(f"\n[dim]API usage: {json.dumps(usage, indent=2)}[/dim]")
        elapsed = time.monotonic() - t_start
        console.print(f"[dim]Elapsed: {elapsed:.0f}s ({elapsed / 60:.1f}m)[/dim]")
        return

    # Single run
    console.print(f"[bold blue]Decision Evaluation: {slug}[/bold blue]")
    console.print(f"  Mode: {mode}, Eval: {eval_mode}, Model: {model}, Context: L{context_level}")

    episodes, report = run_evaluation(
        slug=slug,
        layout=layout,
        mode=mode,
        eval_mode=eval_mode,
        model=model,
        context_level=context_level,
        wave_window=wave_window,
        blind=blind,
        max_episodes=max_episodes,
        cutoff_date=cutoff,
        episodes_only=episodes_only,
    )

    console.print(f"\n  Episodes built: {len(episodes)}")

    if episodes_only:
        # Dump episodes to JSON
        out_path = layout.derived_slug_dir(slug) / f"decision_episodes_{mode}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        episodes_data = [ep.model_dump(mode="json") for ep in episodes]
        out_path.write_text(json.dumps(episodes_data, indent=2, default=str))
        console.print(f"  [green]Episodes saved to:[/green] {out_path}")

        # Print episode summary table
        table = Table(title=f"Episodes ({mode} mode)")
        table.add_column("ID", style="cyan", max_width=40)
        table.add_column("Date", style="yellow")
        table.add_column("Action", style="green")
        table.add_column("Phase", style="blue")
        table.add_column("Completed", justify="right")
        table.add_column("Ongoing", justify="right")
        table.add_column("Post-cutoff", justify="center")
        for ep in episodes:
            table.add_row(
                ep.episode_id,
                str(ep.state.decision_date),
                ep.action.indication[:50],
                ep.action.phase,
                str(len(ep.state.completed_trials)),
                str(len(ep.state.ongoing_trials)),
                "Y" if ep.is_post_cutoff else "",
            )
        console.print(table)

        if export_training:
            from trial_data.eval.decision_evaluator import export_training_jsonl

            jsonl_path = layout.derived_slug_dir(slug) / "training_episodes.jsonl"
            count = export_training_jsonl(episodes, jsonl_path, context_level)
            console.print(
                f"  [green]Training data exported:[/green] {jsonl_path} ({count} examples)"
            )
        return

    if report:
        if mode.startswith("temporal"):
            _print_temporal_report(report)
        else:
            _print_eval_report(report)

        # Save report — use effective eval_mode for temporal
        effective_eval_mode = "temporal" if mode.startswith("temporal") else eval_mode
        out_path = layout.derived_slug_dir(slug) / (
            f"decision_eval_{model_safe}_{mode}_{effective_eval_mode}_L{context_level}.json"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2))
        console.print(f"\n  [green]Report saved to:[/green] {out_path}")

    # Print usage summary
    from trial_data.agents.providers import get_usage_summary

    usage = get_usage_summary()
    if usage:
        console.print(f"\n[dim]API usage: {json.dumps(usage, indent=2)}[/dim]")
    elapsed = time.monotonic() - t_start
    console.print(f"[dim]Elapsed: {elapsed:.0f}s ({elapsed / 60:.1f}m)[/dim]")


def _print_temporal_report(report) -> None:
    """Print temporal evaluation report as Rich tables."""
    window_label = {3: "Quarterly", 6: "Semi-annual", 12: "Annual"}.get(
        report.window_months or 0, f"{report.window_months}m"
    )
    table = Table(title=f"Temporal Results ({window_label}, L{report.context_level})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")

    table.add_row("Windows Evaluated", f"{report.episodes_evaluated}/{report.episodes_total}")

    if report.mean_trial_recall is not None:
        table.add_row("Trial Recall", f"{report.mean_trial_recall:.1%}")
    if report.mean_trial_precision is not None:
        table.add_row("Trial Precision", f"{report.mean_trial_precision:.1%}")
    if report.mean_trial_f1 is not None:
        table.add_row("Trial F1", f"{report.mean_trial_f1:.1%}")
    if report.mean_novelty_weighted_recall is not None:
        table.add_row("Novelty-Weighted Recall", f"{report.mean_novelty_weighted_recall:.1%}")
    if report.mean_indication_diversity is not None:
        table.add_row("Indication Diversity", f"{report.mean_indication_diversity:.2f}")

    if report.post_cutoff_episodes > 0:
        table.add_row("Post-cutoff Windows", str(report.post_cutoff_episodes))

    console.print(table)

    # Per-window breakdown
    if report.episode_scores:
        detail_table = Table(title="Per-Window Detail")
        detail_table.add_column("Window", style="cyan", max_width=30)
        detail_table.add_column("Recall", justify="right")
        detail_table.add_column("Precision", justify="right")
        detail_table.add_column("F1", justify="right", style="green")
        detail_table.add_column("Novel Recall", justify="right", style="yellow")
        detail_table.add_column("Matched", justify="right")
        detail_table.add_column("Missed", justify="right", style="red")

        for sc in report.episode_scores:
            detail_table.add_row(
                sc.episode_id.replace("temporal_", ""),
                f"{sc.trial_recall:.0%}" if sc.trial_recall is not None else "—",
                f"{sc.trial_precision:.0%}" if sc.trial_precision is not None else "—",
                f"{sc.trial_f1:.0%}" if sc.trial_f1 is not None else "—",
                f"{sc.novelty_weighted_recall:.0%}" if sc.novelty_weighted_recall is not None else "—",
                str(len(sc.matched_trials)) if sc.matched_trials else "0",
                str(len(sc.missed_trials)) if sc.missed_trials else "0",
            )
        console.print(detail_table)


def _print_eval_report(report) -> None:
    """Print evaluation report as Rich tables."""
    table = Table(title=f"Results ({report.eval_mode} mode, L{report.context_level})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")

    table.add_row("Episodes", f"{report.episodes_evaluated}/{report.episodes_total}")

    if report.eval_mode == "prediction":
        if report.indication_match_rate is not None:
            table.add_row("Indication Match", f"{report.indication_match_rate:.1%}")
        if report.phase_match_rate is not None:
            table.add_row("Phase Match", f"{report.phase_match_rate:.1%}")
        if report.indication_and_phase_match_rate is not None:
            table.add_row("Both Match", f"{report.indication_and_phase_match_rate:.1%}")
        if report.mean_indication_similarity is not None:
            table.add_row("Mean Similarity", f"{report.mean_indication_similarity:.2f}")
    elif report.eval_mode == "ranking":
        if report.mean_mrr is not None:
            table.add_row("Mean MRR", f"{report.mean_mrr:.2f}")
        if report.top1_accuracy is not None:
            table.add_row("Top-1 Accuracy", f"{report.top1_accuracy:.1%}")
        if report.top2_accuracy is not None:
            table.add_row("Top-2 Accuracy", f"{report.top2_accuracy:.1%}")
    elif report.eval_mode == "wave":
        if report.mean_precision is not None:
            table.add_row("Mean Precision", f"{report.mean_precision:.2f}")
        if report.mean_recall is not None:
            table.add_row("Mean Recall", f"{report.mean_recall:.2f}")
        if report.mean_f1 is not None:
            table.add_row("Mean F1", f"{report.mean_f1:.2f}")

    if report.post_cutoff_episodes > 0:
        table.add_row("Post-cutoff Episodes", str(report.post_cutoff_episodes))
        if report.post_cutoff_indication_match_rate is not None:
            table.add_row(
                "Post-cutoff Match",
                f"{report.post_cutoff_indication_match_rate:.1%}",
            )

    console.print(table)

    # Breakdown by relationship type
    if report.by_relationship_type:
        table = Table(title="By Relationship Type")
        table.add_column("Type", style="cyan")
        table.add_column("Count", justify="right")
        table.add_column("Score", justify="right", style="green")
        for rt, metrics in report.by_relationship_type.items():
            score_key = "indication_match_rate" if report.eval_mode == "prediction" else "mean_mrr"
            score_val = metrics.get(score_key)
            table.add_row(
                rt,
                str(metrics.get("count", 0)),
                f"{score_val:.1%}" if score_val is not None else "—",
            )
        console.print(table)


@app.command(name="prepare-finetuning")
def prepare_finetuning_cmd(
    output_dir: Annotated[
        Path,
        typer.Argument(help="Output directory for JSONL files"),
    ],
    slugs: Annotated[
        str | None,
        typer.Option("--slugs", help="Comma-separated drug slugs (default: auto-discover)"),
    ] = None,
    cutoff_date: Annotated[
        str | None,
        typer.Option("--cutoff-date", help="Temporal split date (YYYY-MM-DD)"),
    ] = None,
    held_out: Annotated[
        str | None,
        typer.Option("--held-out", help="Comma-separated held-out drug slugs for test set"),
    ] = None,
    mode: Annotated[
        str,
        typer.Option("--mode", help="Episode mode: edge, sequential, wave"),
    ] = "edge",
    context_level: Annotated[
        int,
        typer.Option("--context-level", help="Context level: 0, 1, 2"),
    ] = 2,
    fmt: Annotated[
        str,
        typer.Option("--format", help="Output format: openai, alpaca, sharegpt"),
    ] = "openai",
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Prepare fine-tuning data from decision episodes."""
    from datetime import date as date_type

    from trial_data.eval.finetune import prepare_finetuning

    layout = StorageLayout(base_path)

    cutoff = None
    if cutoff_date:
        try:
            cutoff = date_type.fromisoformat(cutoff_date)
        except ValueError:
            console.print(f"[red]Invalid cutoff date: {cutoff_date}[/red]")
            raise typer.Exit(code=1)

    slug_list = slugs.split(",") if slugs else None
    held_out_list = held_out.split(",") if held_out else None

    console.print("[bold blue]Preparing fine-tuning data[/bold blue]")
    console.print(f"  Output: {output_dir}")
    console.print(f"  Mode: {mode}, Context: L{context_level}, Format: {fmt}")
    if cutoff:
        console.print(f"  Temporal cutoff: {cutoff}")
    if held_out_list:
        console.print(f"  Held-out drugs: {held_out_list}")

    try:
        meta = prepare_finetuning(
            layout=layout,
            output_dir=output_dir,
            slugs=slug_list,
            cutoff_date=cutoff,
            held_out_slugs=held_out_list,
            mode=mode,
            context_level=context_level,
            format=fmt,
        )
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    # Print summary
    table = Table(title="Fine-tuning Data Export")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")
    table.add_row("Train examples", str(meta["train_count"]))
    table.add_row("Test examples", str(meta["test_count"]))
    table.add_row("Split method", meta["split_method"])
    table.add_row("Train drugs", ", ".join(meta["train_slugs"]))
    table.add_row("Test drugs", ", ".join(meta["test_slugs"]) or "—")
    table.add_row("Format", meta["format"])
    console.print(table)
    console.print("\n  [green]Files:[/green]")
    console.print(f"    {output_dir / 'train.jsonl'}")
    console.print(f"    {output_dir / 'test.jsonl'}")
    console.print(f"    {output_dir / 'split_config.json'}")


@app.command(name="eval-cto")
def eval_cto(
    slug: Annotated[str, typer.Argument(help="Asset slug to evaluate")],
    force_download: Annotated[
        bool,
        typer.Option("--force-download", help="Re-download CTO data even if cached"),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Show matched/missing/extra edge details"),
    ] = False,
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Evaluate predicted lineage against CTO dataset from HuggingFace.

    Compares our heuristic edges against CTO's PubMedBERT-based phase-predecessor
    linkage (142K rows). Reports P/R/F1 across 4 slices: all edges vs strong/all
    CTO links, and phase-progression-only vs strong/all CTO links.

    Requires: uv sync --extra analysis (for pandas + pyarrow).
    """
    from trial_data.eval.cto_evaluator import CTOEvaluator
    from trial_data.eval.cto_loader import load_cto_edges
    from trial_data.models.extraction import TrialLineage

    layout = StorageLayout(base_path)
    trial_storage = TrialStorage(layout)

    # Load our trials
    trials = trial_storage.list_all(slug)
    if not trials:
        console.print(f"[yellow]No trials for {slug}. Run 'collect' first.[/yellow]")
        raise typer.Exit(code=1)

    nct_ids = {t.nct_id for t in trials}

    # Load CTO edges
    try:
        cto_edges = load_cto_edges(
            cache_path=layout.cto_cache_path(),
            nct_ids=nct_ids,
            force_download=force_download,
        )
    except ImportError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"[red]Failed to load CTO data: {e}[/red]")
        raise typer.Exit(code=1)

    # Load predicted lineage
    lineage_path = layout.lineage_path(slug)
    if not lineage_path.exists():
        console.print(f"[red]No predicted lineage found: {lineage_path}[/red]")
        console.print("[yellow]Run 'build-lineage' first.[/yellow]")
        raise typer.Exit(code=1)

    predicted_data = json.loads(lineage_path.read_text())
    predicted = [TrialLineage.model_validate(e) for e in predicted_data]

    # Evaluate
    evaluator = CTOEvaluator()
    result = evaluator.evaluate(
        predicted=predicted,
        cto_edges=cto_edges,
        slug=slug,
        our_trial_count=len(trials),
    )

    # Print summary
    console.print(f"\n[bold blue]CTO Evaluation: {slug}[/bold blue]")
    console.print(f"  Our trials: {result.our_trial_count}")
    console.print(
        f"  Trials in CTO edges: {result.cto_coverage} "
        f"({result.cto_coverage * 100 / max(result.our_trial_count, 1):.0f}%)"
    )
    console.print(f"  CTO strong edges (filtered): {result.cto_strong_count}")
    console.print(f"  CTO weak edges (filtered): {result.cto_weak_count}")
    console.print(f"  Our predicted edges: {len(predicted)}")

    if not cto_edges:
        console.print(
            "\n[yellow]No CTO edges found for this drug's trials. "
            "The evaluation signal is too weak to be meaningful.[/yellow]"
        )
        return

    # Results table
    table = Table(title="Edge Existence (P / R / F1)")
    table.add_column("Slice", style="cyan")
    table.add_column("Predicted", justify="right")
    table.add_column("CTO GT", justify="right")
    table.add_column("TP", justify="right", style="green")
    table.add_column("FP", justify="right", style="yellow")
    table.add_column("FN", justify="right", style="red")
    table.add_column("P", justify="right")
    table.add_column("R", justify="right")
    table.add_column("F1", justify="right", style="bold")

    for s in result.slices:
        table.add_row(
            s.slice_name,
            str(s.predicted_count),
            str(s.ground_truth_count),
            str(s.true_positives),
            str(s.false_positives),
            str(s.false_negatives),
            f"{s.precision:.3f}",
            f"{s.recall:.3f}",
            f"{s.f1:.3f}",
        )
    console.print(table)

    # Verbose: show edge details
    if verbose:
        for s in result.slices:
            if s.matched_pairs:
                console.print(f"\n[green]Matched ({s.slice_name}):[/green]")
                for src, tgt in s.matched_pairs:
                    console.print(f"  {src} -> {tgt}")
            if s.missing_pairs:
                console.print(f"\n[red]Missing ({s.slice_name}) — in CTO, not predicted:[/red]")
                for src, tgt in s.missing_pairs:
                    console.print(f"  {src} -> {tgt}")
            if s.extra_pairs:
                console.print(f"\n[yellow]Extra ({s.slice_name}) — predicted, not in CTO:[/yellow]")
                for src, tgt in s.extra_pairs:
                    console.print(f"  {src} -> {tgt}")


# ── Chat ─────────────────────────────────────────────────────────────


@app.command()
def chat(
    slug: Annotated[str, typer.Argument(help="Asset slug to explore")],
    provider: Annotated[
        str,
        typer.Option("--provider", "-p", help="LLM provider (openai, gemini)"),
    ] = "openai",
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Model override"),
    ] = None,
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Interactive chat to explore a drug development program."""
    from trial_data.agents.chat_agent import CHAT_SYSTEM_PROMPT, ChatAgent
    from trial_data.agents.chat_tools import build_chat_tools
    from trial_data.agents.providers import create_adapter, default_model

    layout = StorageLayout(base_path)
    asset_storage = AssetStorage(layout)
    trial_storage = TrialStorage(layout)
    evidence_storage = EvidenceStorage(layout)
    event_storage = EventStorage(layout)

    try:
        asset = asset_storage.load(slug)
    except FileNotFoundError:
        console.print(f"[red]Asset not found: {slug}[/red]")
        raise typer.Exit(code=1)

    trials = trial_storage.list_all(slug)
    trial_map = {t.nct_id: t for t in trials}

    if not trials:
        console.print(f"[yellow]No trials for {slug}. Run 'collect' first.[/yellow]")
        raise typer.Exit(code=1)

    n_evidence = evidence_storage.get_count(slug)
    resolved_model = model or default_model(provider)

    tools = build_chat_tools(
        slug=slug,
        trials=trial_map,
        evidence_storage=evidence_storage,
        event_storage=event_storage,
    )

    system_prompt = CHAT_SYSTEM_PROMPT.format(
        drug_name=asset.name,
        slug=slug,
        n_trials=len(trials),
        n_evidence=n_evidence,
    )

    adapter = create_adapter(provider)
    agent = ChatAgent(
        adapter=adapter,
        tools=tools,
        system_prompt=system_prompt,
        model=resolved_model,
        console=console,
    )

    console.print(
        f"\n[bold blue]Chat: {asset.name} ({slug})[/bold blue]"
        f"\n  {len(trials)} trials, {n_evidence} evidence items"
        f"\n  Model: {resolved_model}"
        f"\n  Type 'exit' or Ctrl-C to quit.\n"
    )

    while True:
        try:
            user_input = console.input("[bold green]You:[/bold green] ")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        user_input = user_input.strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "/exit", "/quit"):
            console.print("[dim]Goodbye.[/dim]")
            break

        console.print("[bold blue]Assistant:[/bold blue] ", end="")
        agent.send(user_input)


# ── Serve ────────────────────────────────────────────────────────────


@app.command()
def serve(
    slug: Annotated[str, typer.Argument(help="Asset slug to serve")],
    provider: Annotated[
        str,
        typer.Option("--provider", "-p", help="LLM provider (openai, gemini)"),
    ] = "openai",
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Model override"),
    ] = None,
    port: Annotated[
        int,
        typer.Option("--port", help="Port to listen on"),
    ] = 8484,
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Start HTTP server for the chat agent (used by viz frontend)."""
    from trial_data.serve import run_server

    run_server(
        slug=slug,
        provider=provider,
        model=model,
        port=port,
        base_path=str(base_path) if base_path else None,
    )


# ── Deploy + Run All ─────────────────────────────────────────────────


@app.command()
def deploy(
    slug: Annotated[str, typer.Argument(help="Asset slug to deploy")],
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Copy graph.json to the viz app for viewing."""
    import shutil

    layout = StorageLayout(base_path)
    graph_path = layout.derived_slug_dir(slug) / "graph.json"

    if not graph_path.exists():
        console.print(f"[red]No graph.json found for {slug}[/red]")
        console.print("[yellow]Run 'build-lineage' first.[/yellow]")
        raise typer.Exit(code=1)

    viz_dir = Path("viz/public/data") / slug
    viz_dir.mkdir(parents=True, exist_ok=True)
    viz_path = viz_dir / "graph.json"
    shutil.copy2(graph_path, viz_path)
    console.print(f"[green]Deployed to viz:[/green] {viz_path}")

    # Regenerate assets.json catalog from all deployed slugs
    _regenerate_assets_catalog()

    console.print("[dim]Run 'cd viz && npm run dev' to view[/dim]")


def _regenerate_assets_catalog() -> None:
    """Scan deployed viz data dirs and write assets.json catalog."""
    import json

    data_dir = Path("viz/public/data")
    if not data_dir.exists():
        return

    catalog = []
    for slug_dir in sorted(data_dir.iterdir()):
        if not slug_dir.is_dir() or not (slug_dir / "graph.json").exists():
            continue
        asset_json = Path("assets") / slug_dir.name / "asset.json"
        if not asset_json.exists():
            # Minimal entry if no asset config
            catalog.append({"slug": slug_dir.name, "name": slug_dir.name.upper()})
            continue
        asset = json.loads(asset_json.read_text())
        sponsor = asset.get("sponsor", {})
        catalog.append(
            {
                "slug": asset.get("slug", slug_dir.name),
                "name": asset.get("name", slug_dir.name.upper()),
                "sponsor_name": sponsor.get("name") if isinstance(sponsor, dict) else None,
                "indication": asset.get("indication"),
                "therapeutic_area": asset.get("therapeutic_area"),
                "drug_class_names": asset.get("drug_class_names", []),
                "mechanism_of_action": asset.get("mechanism_of_action"),
                "drug_target": asset.get("drug_target"),
            }
        )

    catalog_path = data_dir / "assets.json"
    catalog_path.write_text(json.dumps(catalog, indent=2) + "\n")
    console.print(f"[green]Updated catalog:[/green] {catalog_path} ({len(catalog)} assets)")


# ── Decision Replay Deploy ─────────────────────────────────────────────


@app.command(name="deploy-replay")
def deploy_replay(
    slug: Annotated[str, typer.Argument(help="Asset slug to deploy replay data for")],
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Bundle decision episodes + scores + predictions for the viz replay mode."""
    _deploy_replay_data(slug, base_path)


def _deploy_replay_data(slug: str, base_path: Path | None = None) -> None:
    """Generate decision_replay.json for the viz app."""
    import hashlib
    import json
    import re

    from trial_data.eval.decision_evaluator import (
        PROMPT_VERSION,
        DecisionEpisode,
    )

    layout = StorageLayout(base_path)
    derived_dir = layout.derived_slug_dir(slug)
    cache_dir = Path("data/cache/extractions/decision_eval")
    viz_dir = Path("viz/public/data") / slug

    if not viz_dir.exists():
        viz_dir.mkdir(parents=True, exist_ok=True)

    # Load LLM judge verdicts (binary match/no-match with reasoning)
    llm_judge: dict[str, dict] = {}
    judge_paths = [
        Path("data/cache/extractions/llm_judge_binary.json"),
        Path("data/cache/extractions/llm_judge_l3.json"),
        Path("data/cache/extractions/llm_judge_wave.json"),
    ]
    for jp in judge_paths:
        if jp.exists():
            try:
                data = json.loads(jp.read_text())
                llm_judge.update(data)
                console.print(f"  [dim]Loaded {len(data)} judge verdicts from {jp.name}[/dim]")
            except (json.JSONDecodeError, KeyError):
                pass
    if llm_judge:
        console.print(f"  Total judge verdicts: {len(llm_judge)}")

    # Build cache index: (episode_id, model, context_level) → cache file path
    # This handles L3 predictions whose content hash differs from recomputation
    cache_index: dict[tuple[str, str, int], Path] = {}
    console.print("  [dim]Indexing prediction cache...[/dim]")
    for cache_file in cache_dir.glob("*.json"):
        try:
            cached = json.loads(cache_file.read_text())
            eid = cached.get("prediction", {}).get("episode_id", "")
            model = cached.get("model", "")
            cl = cached.get("context_level")
            if eid and model and cl is not None:
                cache_index[(eid, model.replace("/", "_"), int(cl))] = cache_file
        except (json.JSONDecodeError, KeyError):
            pass
    console.print(f"  [dim]Indexed {len(cache_index)} cached predictions[/dim]")

    modes = ["edge", "wave", "sequential"]
    all_episodes: dict[str, list[dict]] = {}
    aggregate_scores: dict[str, dict[str, dict[str, dict]]] = {}
    discovered_models: set[str] = set()
    discovered_levels: set[int] = set()

    for mode in modes:
        episodes_path = derived_dir / f"decision_episodes_{mode}.json"
        if not episodes_path.exists():
            continue

        raw_episodes = json.loads(episodes_path.read_text())
        episodes = [DecisionEpisode(**ep) for ep in raw_episodes]
        console.print(
            f"  [dim]{mode}:[/dim] {len(episodes)} episodes"
        )

        # Discover available model+level eval files for this mode
        eval_files = list(derived_dir.glob(f"decision_eval_*_{mode}_prediction_L*.json"))
        # Also check ranking mode
        eval_files += list(derived_dir.glob(f"decision_eval_*_{mode}_ranking_L*.json"))

        # Parse model and level from filenames
        model_level_evals: dict[tuple[str, int, str], dict] = {}
        for ef in eval_files:
            # Pattern: decision_eval_{model}_{mode}_{eval_mode}_L{level}.json
            # Model may contain slashes replaced with underscores or other chars
            fname = ef.stem  # e.g. decision_eval_gpt-5.4_edge_prediction_L2
            # Remove prefix and extract level
            level_match = re.search(r"_L(\d+)$", fname)
            if not level_match:
                continue
            level = int(level_match.group(1))
            # Extract eval_mode (prediction or ranking)
            eval_mode_match = re.search(rf"_(prediction|ranking)_L\d+$", fname)
            if not eval_mode_match:
                continue
            eval_mode = eval_mode_match.group(1)
            # Extract model: between "decision_eval_" and "_{mode}_{eval_mode}"
            prefix = "decision_eval_"
            suffix = f"_{mode}_{eval_mode}_L{level}"
            model_part = fname[len(prefix) : -len(suffix)]
            if not model_part:
                continue  # Averaged file (no model)
            # Restore slashes in model names (e.g., deepseek_deepseek-r1 → deepseek/deepseek-r1)
            model = model_part
            # Common patterns: deepseek_deepseek-r1, google_gemini-3-flash-preview, meta-llama_llama-...
            # We keep the underscore-form as-is since cache files use the same format

            report = json.loads(ef.read_text())
            model_level_evals[(model, level, eval_mode)] = report
            discovered_models.add(model)
            discovered_levels.add(level)

        # Build score lookup: episode_id → (model, level) → score
        score_lookup: dict[str, dict[tuple[str, int], dict]] = {}
        for (model, level, eval_mode), report in model_level_evals.items():
            for es in report.get("episode_scores", []):
                eid = es["episode_id"]
                if eid not in score_lookup:
                    score_lookup[eid] = {}
                score_lookup[eid][(model, level)] = es

            # Aggregate scores
            if model not in aggregate_scores:
                aggregate_scores[model] = {}
            if mode not in aggregate_scores[model]:
                aggregate_scores[model][mode] = {}
            aggregate_scores[model][mode][f"L{level}"] = {
                "indication_match_rate": report.get("indication_match_rate"),
                "phase_match_rate": report.get("phase_match_rate"),
                "indication_and_phase_match_rate": report.get(
                    "indication_and_phase_match_rate"
                ),
                "episodes_total": report.get("episodes_evaluated", 0),
                "mean_indication_similarity": report.get("mean_indication_similarity"),
            }

        # Build replay episodes
        replay_episodes = []
        for ep in sorted(episodes, key=lambda e: str(e.state.decision_date)):
            # Extract known NCT IDs
            completed = [t.get("nct_id", "") for t in ep.state.completed_trials]
            ongoing = [t.get("nct_id", "") for t in ep.state.ongoing_trials]
            known = completed + ongoing

            # Source NCT IDs from episode_id
            source_ncts = []
            if ep.episode_id.startswith("edge_"):
                parts = ep.episode_id[5:].split("_")
                if len(parts) >= 2:
                    source_ncts = [parts[0]]

            replay_ep: dict = {
                "episode_id": ep.episode_id,
                "decision_date": str(ep.state.decision_date),
                "source_nct_ids": source_ncts,
                "target_nct_id": ep.action.target_nct_id,
                "relationship_type": ep.action.relationship_type,
                "state_summary": {
                    "completed_trials": completed,
                    "ongoing_trials": ongoing,
                    "known_nct_ids": known,
                    "prior_approvals": list(ep.state.prior_approvals),
                    "competitor_count": len(ep.state.competitors),
                },
                "action": {
                    "indication": ep.action.indication,
                    "phase": ep.action.phase,
                    "treatment_setting": ep.action.treatment_setting,
                    "relationship_type": ep.action.relationship_type,
                },
                "outcome": (
                    {
                        "overall_outcome": ep.outcome.overall_outcome,
                        "regulatory_outcome": ep.outcome.regulatory_outcome,
                    }
                    if ep.outcome
                    else None
                ),
                "predictions": {},
            }

            # Add concurrent actions for wave mode
            if ep.concurrent_actions:
                replay_ep["concurrent_actions"] = [
                    {"indication": ca.indication, "phase": ca.phase}
                    for ca in ep.concurrent_actions
                ]

            # Resolve predictions from cache for each model + level
            for model in discovered_models:
                model_preds: dict[str, dict] = {}
                for level in sorted(discovered_levels):
                    # Try to find cached prediction (try computed key, then glob for alternate prompt versions)
                    cache_path = None
                    for eval_mode in ["prediction", "ranking"]:
                        key = _compute_cache_key(ep, eval_mode, model, level)
                        candidate = cache_dir / f"{key}.json"
                        if candidate.exists():
                            cache_path = candidate
                            break
                    # Fallback: use pre-built index (handles L3 and different prompt versions)
                    if cache_path is None:
                        idx_key = (ep.episode_id, model, level)
                        if idx_key in cache_index:
                            cache_path = cache_index[idx_key]
                    if cache_path is not None and cache_path.exists():
                            try:
                                cached = json.loads(cache_path.read_text())
                                pred = cached.get("prediction", {})
                                score = score_lookup.get(
                                    ep.episode_id, {}
                                ).get((model, level), {})

                                pred_entry: dict = {
                                    "indication": pred.get(
                                        "predicted_indication", ""
                                    ),
                                    "phase": pred.get("predicted_phase", ""),
                                    "reasoning": pred.get(
                                        "predicted_reasoning", ""
                                    ),
                                    "confidence": pred.get("confidence"),
                                    "score": {
                                        "indication_match": score.get(
                                            "indication_match"
                                        ),
                                        "phase_match": score.get("phase_match"),
                                        "indication_and_phase_match": score.get(
                                            "indication_and_phase_match"
                                        ),
                                        "indication_similarity": score.get(
                                            "indication_similarity"
                                        ),
                                        "precision": score.get("precision"),
                                        "recall": score.get("recall"),
                                        "f1": score.get("f1"),
                                    },
                                }

                                # Add LLM judge verdict if available
                                judge_key_model = f"L{level}_{model}_{ep.episode_id}"
                                judge_key_default = f"L{level}_{ep.episode_id}"
                                judge_verdict = (
                                    llm_judge.get(judge_key_model)
                                    or llm_judge.get(judge_key_default)
                                )
                                if judge_verdict:
                                    pred_entry["judge"] = {
                                        "match": judge_verdict.get("match"),
                                        "reasoning": judge_verdict.get("reasoning", ""),
                                    }

                                # Include tool-use transcript for L3
                                if level == 3 and pred.get("full_transcript"):
                                    pred_entry["transcript"] = pred["full_transcript"]

                                # Include wave predictions
                                if pred.get("predicted_trials"):
                                    pred_entry["predicted_trials"] = pred["predicted_trials"]
                                # Include ranked candidates
                                if pred.get("ranked_candidates"):
                                    pred_entry["ranked_candidates"] = pred["ranked_candidates"]

                                model_preds[f"L{level}"] = pred_entry
                            except (json.JSONDecodeError, KeyError):
                                pass

                if model_preds:
                    replay_ep["predictions"][model] = model_preds

            replay_episodes.append(replay_ep)

        if replay_episodes:
            all_episodes[mode] = replay_episodes

    if not all_episodes:
        console.print(f"[yellow]No decision episodes found for {slug}[/yellow]")
        return

    replay_data = {
        "slug": slug,
        "models": sorted(discovered_models),
        "context_levels": sorted(discovered_levels),
        "modes": [m for m in modes if m in all_episodes],
        "episodes": all_episodes,
        "aggregate_scores": aggregate_scores,
    }

    out_path = viz_dir / "decision_replay.json"
    out_path.write_text(json.dumps(replay_data, indent=2) + "\n")

    total_eps = sum(len(eps) for eps in all_episodes.values())
    total_preds = sum(
        1
        for eps in all_episodes.values()
        for ep in eps
        for model_preds in ep["predictions"].values()
        for _ in model_preds
    )
    console.print(
        f"[green]Deployed replay:[/green] {out_path} "
        f"({total_eps} episodes, {len(discovered_models)} models, {total_preds} predictions)"
    )


def _compute_cache_key(
    episode: "DecisionEpisode", eval_mode: str, model: str, context_level: int
) -> str:
    """Compute cache key matching _cache_key in decision_evaluator.py."""
    import hashlib

    from trial_data.eval.decision_evaluator import PROMPT_VERSION

    state_json = episode.state.model_dump_json()
    candidates_json = json.dumps(
        [c.model_dump(mode="json") for c in episode.candidates]
    )
    content = f"{state_json}|{candidates_json}|{eval_mode}|{context_level}"
    content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]

    prompt_hash = hashlib.sha256(
        f"{PROMPT_VERSION}|{eval_mode}".encode()
    ).hexdigest()[:8]

    return f"{content_hash}_{prompt_hash}_{model.replace('/', '_')}"


# ── Enrichment commands ────────────────────────────────────────────────


@app.command(name="ingest-datasets")
def ingest_datasets(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    force: Annotated[
        bool, typer.Option("--force", help="Force re-download of datasets")
    ] = False,
    base_path: Annotated[
        Path | None, typer.Option("--base-path", help="Base path for data storage")
    ] = None,
) -> None:
    """Ingest outcomes from external datasets (CTO, TrialPanorama, TrialBench)."""
    layout = StorageLayout(base_path)
    trial_storage = TrialStorage(layout)

    # Get all NCT IDs for this asset
    nct_ids = set(trial_storage.list_nct_ids(slug))
    console.print(f"[bold]Ingesting datasets for {slug} ({len(nct_ids)} trials)...[/bold]")

    from trial_data.collectors.dataset_ingest import DatasetIngestor

    ingestor = DatasetIngestor(cache_dir=layout.dataset_cache_dir())
    merged = ingestor.ingest_all(nct_ids=nct_ids, force_download=force)

    # Save to derived directory
    outcomes_path = layout.trial_outcomes_path(slug)
    outcomes_path.parent.mkdir(parents=True, exist_ok=True)
    outcomes_path.write_text(json.dumps(merged, indent=2, default=str))

    console.print(f"[green]Ingested outcomes for {len(merged)} trials → {outcomes_path}[/green]")

    # Summary
    sources = set()
    for entry in merged.values():
        sources.update(entry.get("sources", []))
    console.print(f"[dim]Sources: {', '.join(sorted(sources))}[/dim]")


@app.command(name="extract-outcomes")
def extract_outcomes(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    source: Annotated[
        str | None,
        typer.Option("--source", help="Filter to specific evidence type"),
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Re-extract even if cached")
    ] = False,
    base_path: Annotated[
        Path | None, typer.Option("--base-path", help="Base path for data storage")
    ] = None,
) -> None:
    """Extract trial outcomes from stored documents using LLM."""
    layout = StorageLayout(base_path)
    evidence_storage = EvidenceStorage(layout)
    trial_storage = TrialStorage(layout)

    trials = trial_storage.list_all(slug)
    evidence_items = evidence_storage.list_all(slug)
    console.print(
        f"[bold]Extracting outcomes from {len(evidence_items)} documents "
        f"for {len(trials)} trials...[/bold]"
    )

    if source:
        evidence_items = [e for e in evidence_items if e.evidence_type.value == source]
        console.print(f"[dim]Filtered to {len(evidence_items)} {source} documents[/dim]")

    # Filter to documents with text content
    evidence_items = [e for e in evidence_items if e.content_text]
    console.print(f"[dim]{len(evidence_items)} documents have extracted text[/dim]")

    from trial_data.agents.outcome_extractor import OutcomeExtractor

    extractor = OutcomeExtractor(
        cache_dir=layout.extraction_cache_dir("outcome_extraction"),
        drug_name=AssetStorage(layout).load(slug).name,
        drug_synonyms=AssetStorage(layout).load(slug).synonyms,
    )

    total_outcomes = 0
    for i, evidence in enumerate(evidence_items, 1):
        console.print(
            f"[dim][{i}/{len(evidence_items)}] {evidence.evidence_type.value}: "
            f"{evidence.title[:60]}...[/dim]"
        )
        outcomes = extractor.extract_from_document(evidence, trials)
        if outcomes:
            # Save via evidence storage
            evidence_storage.save_outcomes(slug, evidence.id, outcomes)
            total_outcomes += len(outcomes)
            console.print(f"  [green]→ {len(outcomes)} outcomes extracted[/green]")

    console.print(f"\n[bold green]Extracted {total_outcomes} outcomes total[/bold green]")


@app.command(name="extract-revenue")
def extract_revenue(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    base_path: Annotated[
        Path | None, typer.Option("--base-path", help="Base path for data storage")
    ] = None,
) -> None:
    """Extract product revenue from stored SEC filings using LLM."""
    layout = StorageLayout(base_path)
    evidence_storage = EvidenceStorage(layout)
    asset = AssetStorage(layout).load(slug)

    from trial_data.models.evidence import EvidenceType

    sec_filings = [
        e for e in evidence_storage.list_all(slug)
        if e.evidence_type == EvidenceType.SEC_FILING and e.content_text
    ]
    console.print(f"[bold]Extracting revenue from {len(sec_filings)} SEC filings...[/bold]")

    from trial_data.agents.revenue_extractor import RevenueExtractor

    extractor = RevenueExtractor(
        cache_dir=layout.extraction_cache_dir("revenue_extraction"),
        drug_name=asset.name,
        drug_synonyms=asset.synonyms,
    )

    all_entries = []
    for i, filing in enumerate(sec_filings, 1):
        console.print(f"[dim][{i}/{len(sec_filings)}] {filing.title[:60]}...[/dim]")
        entries = extractor.extract_from_filing(filing)
        all_entries.extend(entries)
        if entries:
            console.print(f"  [green]→ {len(entries)} revenue entries[/green]")

    # Save to derived
    rev_path = layout.revenue_path(slug)
    rev_path.parent.mkdir(parents=True, exist_ok=True)
    rev_path.write_text(json.dumps(
        [e.model_dump(mode="json") for e in all_entries], indent=2, default=str
    ))
    console.print(
        f"\n[bold green]Saved {len(all_entries)} revenue entries → {rev_path}[/bold green]"
    )


@app.command(name="collect-prices")
def collect_prices(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    base_path: Annotated[
        Path | None, typer.Option("--base-path", help="Base path for data storage")
    ] = None,
) -> None:
    """Collect stock price history for the asset's sponsor."""
    layout = StorageLayout(base_path)
    asset = AssetStorage(layout).load(slug)

    ticker = asset.sponsor.ticker if asset.sponsor else None
    if not ticker:
        console.print("[red]No sponsor ticker configured in asset.json[/red]")
        raise typer.Exit(code=1)

    console.print(f"[bold]Collecting stock prices for {ticker}...[/bold]")

    from datetime import date

    from trial_data.collectors.stock_price import StockPriceCollector

    collector = StockPriceCollector()
    prices = collector.get_history(ticker, start=date(2010, 1, 1), end=date.today())

    # Save to derived
    prices_path = layout.stock_prices_path(slug)
    prices_path.parent.mkdir(parents=True, exist_ok=True)
    prices_path.write_text(json.dumps(
        [p.model_dump(mode="json") for p in prices], indent=2, default=str
    ))
    console.print(f"[bold green]Saved {len(prices)} price points → {prices_path}[/bold green]")


@app.command(name="build-context")
def build_context(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    indication: Annotated[
        str | None,
        typer.Option("--indication", help="Primary indication to query competitors"),
    ] = None,
    base_path: Annotated[
        Path | None, typer.Option("--base-path", help="Base path for data storage")
    ] = None,
) -> None:
    """Build competitive landscape snapshots at each trial decision point."""
    layout = StorageLayout(base_path)
    trial_storage = TrialStorage(layout)
    asset = AssetStorage(layout).load(slug)

    indication = indication or asset.indication or "cancer"
    trials = trial_storage.list_all(slug)
    console.print(
        f"[bold]Building competitive landscape for {slug} "
        f"({indication}, {len(trials)} trials)...[/bold]"
    )

    from trial_data.builders.competitive_landscape import CompetitiveLandscapeBuilder

    builder = CompetitiveLandscapeBuilder(layout, asset=asset)
    snapshots = builder.build_all_snapshots(slug, trials, indication)
    builder.save_snapshots(slug, snapshots)

    console.print(
        f"[bold green]Built {len(snapshots)} snapshots → "
        f"{layout.snapshots_dir(slug)}[/bold green]"
    )


@app.command(name="extract-guidelines")
def extract_guidelines(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    base_path: Annotated[
        Path | None, typer.Option("--base-path", help="Base path for data storage")
    ] = None,
) -> None:
    """Extract guideline recommendations from stored guideline documents."""
    layout = StorageLayout(base_path)
    evidence_storage = EvidenceStorage(layout)
    asset = AssetStorage(layout).load(slug)

    # Find guideline documents
    all_evidence = evidence_storage.list_all(slug)
    guideline_docs = [
        e for e in all_evidence
        if e.content_text and (
            "guideline" in (e.title or "").lower()
            or "esmo" in (e.title or "").lower()
        )
    ]
    console.print(
        f"[bold]Extracting guidelines from {len(guideline_docs)} documents...[/bold]"
    )

    from trial_data.agents.guideline_extractor import GuidelineExtractor

    extractor = GuidelineExtractor(
        cache_dir=layout.extraction_cache_dir("guideline_extraction"),
        drug_name=asset.name,
        indication=asset.indication,
    )

    all_entries = []
    for i, doc in enumerate(guideline_docs, 1):
        console.print(f"[dim][{i}/{len(guideline_docs)}] {doc.title[:60]}...[/dim]")
        entries = extractor.extract_from_document(doc)
        all_entries.extend(entries)
        if entries:
            console.print(f"  [green]→ {len(entries)} guideline entries[/green]")

    # Save to derived
    guidelines_path = layout.guidelines_path(slug)
    guidelines_path.parent.mkdir(parents=True, exist_ok=True)
    guidelines_path.write_text(json.dumps(
        [e.model_dump(mode="json") for e in all_entries], indent=2, default=str
    ))
    console.print(
        f"\n[bold green]Saved {len(all_entries)} guideline entries → "
        f"{guidelines_path}[/bold green]"
    )


@app.command(name="aggregate-outcomes")
def aggregate_outcomes_cmd(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    base_path: Annotated[
        Path | None, typer.Option("--base-path", help="Base path for data storage")
    ] = None,
) -> None:
    """Aggregate trial outcomes from all sources (CT.gov results + datasets)."""
    layout = StorageLayout(base_path)
    trial_storage = TrialStorage(layout)
    trials = trial_storage.list_all(slug)

    # Load dataset outcomes if available
    dataset_outcomes: dict = {}
    outcomes_path = layout.trial_outcomes_path(slug)
    if outcomes_path.exists():
        dataset_outcomes = json.loads(outcomes_path.read_text())

    console.print(
        f"[bold]Aggregating outcomes for {slug}: "
        f"{len(trials)} trials, {len(dataset_outcomes)} dataset entries...[/bold]"
    )

    from trial_data.builders.outcome_aggregator import aggregate_outcomes, save_outcomes

    summaries = aggregate_outcomes(
        slug=slug,
        layout=layout,
        trials=trials,
        dataset_outcomes=dataset_outcomes,
    )
    path = save_outcomes(slug, layout, summaries)

    with_efficacy = sum(1 for s in summaries.values() if s.key_efficacy)
    with_results = sum(1 for s in summaries.values() if s.overall_outcome != "unknown")
    console.print(
        f"[green]Aggregated: {len(summaries)} trials, "
        f"{with_efficacy} with efficacy data, "
        f"{with_results} with outcome labels → {path}[/green]"
    )


@app.command()
def enrich(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    skip_datasets: Annotated[
        bool, typer.Option("--skip-datasets", help="Skip external dataset ingestion")
    ] = False,
    skip_llm: Annotated[
        bool, typer.Option("--skip-llm", help="Skip LLM extraction steps")
    ] = False,
    llm_only: Annotated[
        bool,
        typer.Option("--llm-only", help="Run ONLY the LLM extraction steps"),
    ] = False,
    base_path: Annotated[
        Path | None, typer.Option("--base-path", help="Base path for data storage")
    ] = None,
) -> None:
    """Run enrichment steps: datasets, outcomes, revenue, prices, context, guidelines.

    Examples:

        trial-data enrich <slug>              # Everything
        trial-data enrich <slug> --skip-llm   # Deterministic only
        trial-data enrich <slug> --llm-only   # Just LLM extraction steps
    """
    import subprocess

    base_args = ["uv", "run", "trial-data"]
    if base_path:
        base_args.extend(["--base-path", str(base_path)])

    steps = []

    if not llm_only:
        if not skip_datasets:
            steps.append((
                "1. Ingesting external datasets (CTO, TrialPanorama, TrialBench)",
                [*base_args, "ingest-datasets", slug],
            ))

        steps.append((
            "2. Re-normalizing trials (CT.gov resultsSection)",
            [*base_args, "re-normalize", slug],
        ))

        steps.append((
            "2b. Aggregating outcomes (CT.gov + datasets)",
            [*base_args, "aggregate-outcomes", slug],
        ))

    if not skip_llm:
        steps.append((
            "3. Extracting outcomes from documents (LLM)",
            [*base_args, "extract-outcomes", slug],
        ))
        steps.append((
            "4. Extracting revenue from SEC filings (LLM)",
            [*base_args, "extract-revenue", slug],
        ))

    if not llm_only:
        steps.append((
            "5. Collecting stock prices",
            [*base_args, "collect-prices", slug],
        ))

        steps.append((
            "6. Building competitive landscape snapshots",
            [*base_args, "build-context", slug],
        ))

    if not skip_llm:
        steps.append((
            "7. Extracting guideline recommendations (LLM)",
            [*base_args, "extract-guidelines", slug],
        ))

    for step_name, cmd in steps:
        console.print(f"\n[bold cyan]{'─' * 60}[/bold cyan]")
        console.print(f"[bold cyan]{step_name}...[/bold cyan]")
        console.print(f"[bold cyan]{'─' * 60}[/bold cyan]\n")

        result = subprocess.run(cmd, cwd=Path.cwd())
        if result.returncode != 0:
            console.print(
                f"[yellow]Warning: {step_name} failed (exit {result.returncode})[/yellow]"
            )
            # Continue with remaining steps rather than aborting

    console.print(
        f"\n[bold green]{'=' * 60}[/bold green]"
        f"\n[bold green]Enrichment complete for {slug}![/bold green]"
        f"\n[bold green]{'=' * 60}[/bold green]"
    )


@app.command()
def pipeline(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    skip_collect: Annotated[
        bool,
        typer.Option("--skip-collect", help="Skip data collection (use existing data)"),
    ] = False,
    skip_llm: Annotated[
        bool,
        typer.Option("--skip-llm", help="Skip all LLM-dependent steps"),
    ] = False,
    skip_enrich: Annotated[
        bool,
        typer.Option("--skip-enrich", help="Skip enrichment steps"),
    ] = False,
    include_cto: Annotated[
        bool,
        typer.Option("--include-cto", help="Include CTO benchmark edges"),
    ] = False,
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Run the complete pipeline end-to-end: collect -> build -> enrich -> deploy.

    This is the recommended way to process a drug asset. Combines:
        trial-data collect -> extract-text -> research -> build-lineage -> enrich -> deploy

    Use --skip-collect to reuse existing data.
    Use --skip-llm to skip all LLM-dependent steps (web research, document extraction).
    Use --skip-enrich to skip enrichment (datasets, outcomes, revenue, context).
    """
    import subprocess

    base_args = ["uv", "run", "trial-data"]
    if base_path:
        base_args.extend(["--base-path", str(base_path)])

    steps: list[tuple[str, list[str], bool]] = []
    # (description, command, critical) — critical failures abort, non-critical continue

    # Step 1: Collect from all sources
    if not skip_collect:
        steps.append((
            "1. Collecting data from all sources",
            [*base_args, "collect", slug],
            True,
        ))

    # Step 2: Extract text from collected documents
    if not skip_collect:
        steps.append((
            "2. Extracting text from documents",
            [*base_args, "extract-text", slug],
            True,
        ))

    # Step 3: LLM web research
    if not skip_llm and not skip_collect:
        steps.append((
            "3. LLM web research (discovery)",
            [*base_args, "research", slug, "--scenario", "discovery"],
            False,
        ))

    # Step 4: Build lineage with agentic pipeline
    build_cmd = [*base_args, "build-lineage", slug, "--pipeline", "agentic"]
    if include_cto:
        build_cmd.append("--include-cto")
    if not skip_llm:
        build_cmd.append("--use-llm")
    steps.append(("4. Building lineage (agentic)", build_cmd, True))

    # Step 5: Enrich
    if not skip_enrich:
        enrich_cmd = [*base_args, "enrich", slug]
        if skip_llm:
            enrich_cmd.append("--skip-llm")
        if skip_collect:
            enrich_cmd.append("--skip-datasets")
        steps.append(("5. Enriching graph data", enrich_cmd, False))

    # Step 6: Deploy to viz
    steps.append(("6. Deploying to viz", [*base_args, "deploy", slug], True))

    for step_name, cmd, critical in steps:
        console.print(f"\n[bold blue]{'=' * 60}[/bold blue]")
        console.print(f"[bold blue]{step_name}...[/bold blue]")
        console.print(f"[bold blue]{'=' * 60}[/bold blue]\n")

        result = subprocess.run(cmd, cwd=Path.cwd())
        if result.returncode != 0:
            if critical:
                console.print(f"[red]{step_name} failed (exit {result.returncode})[/red]")
                raise typer.Exit(code=result.returncode)
            else:
                console.print(
                    f"[yellow]Warning: {step_name} failed "
                    f"(exit {result.returncode}), continuing...[/yellow]"
                )

    console.print(
        f"\n[bold green]{'=' * 60}[/bold green]"
        f"\n[bold green]Pipeline complete for {slug}![/bold green]"
        f"\n[bold green]{'=' * 60}[/bold green]"
        f"\n\nRun [bold]cd viz && npm run dev[/bold] to view."
    )


@app.command(name="run-all")
def run_all(
    slug: Annotated[str, typer.Argument(help="Asset slug")],
    include_cto: Annotated[
        bool,
        typer.Option("--include-cto", help="Include CTO benchmark edges"),
    ] = False,
    skip_collect: Annotated[
        bool,
        typer.Option("--skip-collect", help="Skip data collection (use existing data)"),
    ] = False,
    skip_research: Annotated[
        bool,
        typer.Option("--skip-research", help="Skip LLM web research"),
    ] = False,
    base_path: Annotated[
        Path | None,
        typer.Option("--base-path", help="Base path for data storage"),
    ] = None,
) -> None:
    """Run the full pipeline: collect → research → build-lineage → deploy.

    This is the end-to-end workflow for a drug asset. Equivalent to:

        trial-data collect <slug>
        trial-data research <slug> --scenario discovery
        trial-data build-lineage <slug> --include-cto
        trial-data deploy <slug>
    """
    import subprocess

    base_args = ["uv", "run", "trial-data"]
    if base_path:
        base_args.extend(["--base-path", str(base_path)])

    steps = []

    # Step 1: Collect from all sources
    if not skip_collect:
        steps.append((
            "1. Collecting data from all sources",
            [*base_args, "collect", slug],
        ))

    # Step 2: LLM-powered web research
    if not skip_collect and not skip_research:
        steps.append((
            "2. LLM web research (discovery)",
            [*base_args, "research", slug, "--scenario", "discovery"],
        ))

    # Step 3: Build lineage with agentic pipeline
    build_cmd = [*base_args, "build-lineage", slug]
    if include_cto:
        build_cmd.append("--include-cto")
    steps.append(("3. Building lineage (agentic)", build_cmd))

    # Step 4: Deploy to viz
    steps.append((
        "4. Deploying to viz",
        [*base_args, "deploy", slug],
    ))

    for step_name, cmd in steps:
        console.print(f"\n[bold blue]{'=' * 60}[/bold blue]")
        console.print(f"[bold blue]{step_name}...[/bold blue]")
        console.print(f"[bold blue]{'=' * 60}[/bold blue]\n")

        result = subprocess.run(cmd, cwd=Path.cwd())
        if result.returncode != 0:
            console.print(f"[red]{step_name} failed (exit {result.returncode})[/red]")
            raise typer.Exit(code=result.returncode)

    console.print(
        f"\n[bold green]{'=' * 60}[/bold green]"
        f"\n[bold green]Pipeline complete for {slug}![/bold green]"
        f"\n[bold green]{'=' * 60}[/bold green]"
        f"\n\nRun [bold]cd viz && npm run dev[/bold] to view."
    )

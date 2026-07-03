"""Evidence item storage."""

import json
from pathlib import Path

from trial_data.models.evidence import EvidenceItem
from trial_data.models.extraction import ExtractedOutcome, ExtractedRationale
from trial_data.storage.layout import StorageLayout

# Map evidence_type values to subdirectory names
_TYPE_DIRS: dict[str, str] = {
    "publication": "publications",
    "sec_filing": "sec_filings",
    "fda_approval": "fda",
    "fda_document": "fda",
    "fda_label": "fda",
    "drug_label": "drug_labels",
    "ema_document": "ema",
    "patent": "patents",
    "press_release": "news",
    "news_article": "news",
    "adverse_event_report": "fda",
    "compound_data": "compounds",
    "conference_abstract": "publications",
    "other": "other",
}


def _evidence_type_dir(evidence_type: str) -> str:
    """Get subdirectory name for an evidence type."""
    return _TYPE_DIRS.get(evidence_type, "other")


class EvidenceStorage:
    """Storage operations for evidence items and extractions."""

    def __init__(self, layout: StorageLayout):
        self.layout = layout

    # Evidence items
    def save(self, evidence: EvidenceItem) -> Path:
        """Save evidence item to disk in type subdirectory."""
        type_dir = _evidence_type_dir(evidence.evidence_type.value)
        path = self.layout.evidence_path(
            evidence.asset_slug, evidence.id, evidence_type=type_dir,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(evidence.model_dump_json(indent=2))
        return path

    def _find_evidence_path(self, slug: str, evidence_id: str) -> Path | None:
        """Find an evidence file by ID, searching both new and legacy layouts."""
        evidence_dir = self.layout.evidence_slug_dir(slug)
        if not evidence_dir.exists():
            return None
        # Search recursively for the file
        for path in evidence_dir.rglob(f"{evidence_id}.json"):
            return path
        return None

    def load(self, slug: str, evidence_id: str) -> EvidenceItem:
        """Load evidence item from disk."""
        path = self._find_evidence_path(slug, evidence_id)
        if path is None:
            raise FileNotFoundError(f"Evidence not found: {evidence_id}")
        data = json.loads(path.read_text())
        return EvidenceItem(**data)

    def exists(self, slug: str, evidence_id: str) -> bool:
        """Check if evidence exists."""
        return self._find_evidence_path(slug, evidence_id) is not None

    def list_all(self, slug: str) -> list[EvidenceItem]:
        """List all evidence items for an asset."""
        evidence_dir = self.layout.evidence_slug_dir(slug)
        if not evidence_dir.exists():
            return []

        items = []
        for path in evidence_dir.rglob("*.json"):
            # Skip extraction files and index
            if path.stem.endswith("_outcomes") or path.stem.endswith("_rationales"):
                continue
            if path.stem == "_index":
                continue
            try:
                data = json.loads(path.read_text())
                items.append(EvidenceItem(**data))
            except Exception:
                continue
        return items

    def list_ids(self, slug: str) -> list[str]:
        """List all evidence IDs for an asset."""
        evidence_dir = self.layout.evidence_slug_dir(slug)
        if not evidence_dir.exists():
            return []

        ids = []
        for path in evidence_dir.rglob("*.json"):
            stem = path.stem
            if stem.endswith("_outcomes") or stem.endswith("_rationales"):
                continue
            if stem == "_index":
                continue
            ids.append(stem)
        return ids

    def get_count(self, slug: str) -> int:
        """Get number of evidence items for an asset."""
        return len(self.list_ids(slug))

    def save_index(self, slug: str) -> Path:
        """Build and save _index.json mapping evidence IDs to summaries."""
        items = self.list_all(slug)
        index = {}
        for item in items:
            index[item.id] = {
                "evidence_type": item.evidence_type.value,
                "title": item.title,
                "url": item.url,
            }
        path = self.layout.evidence_index_path(slug)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(index, indent=2))
        return path

    # Extracted outcomes
    def save_outcomes(
        self, slug: str, evidence_id: str, outcomes: list[ExtractedOutcome],
    ) -> Path:
        """Save extracted outcomes."""
        path = self.layout.evidence_outcomes_path(slug, evidence_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = [o.model_dump(mode="json") for o in outcomes]
        path.write_text(json.dumps(data, indent=2))
        return path

    def load_outcomes(self, slug: str, evidence_id: str) -> list[ExtractedOutcome]:
        """Load extracted outcomes."""
        path = self.layout.evidence_outcomes_path(slug, evidence_id)
        if not path.exists():
            return []
        data = json.loads(path.read_text())
        return [ExtractedOutcome(**item) for item in data]

    # Extracted rationales
    def save_rationales(
        self, slug: str, evidence_id: str, rationales: list[ExtractedRationale],
    ) -> Path:
        """Save extracted rationales."""
        path = self.layout.evidence_rationales_path(slug, evidence_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = [r.model_dump(mode="json") for r in rationales]
        path.write_text(json.dumps(data, indent=2))
        return path

    def load_rationales(self, slug: str, evidence_id: str) -> list[ExtractedRationale]:
        """Load extracted rationales."""
        path = self.layout.evidence_rationales_path(slug, evidence_id)
        if not path.exists():
            return []
        data = json.loads(path.read_text())
        return [ExtractedRationale(**item) for item in data]

    def delete(self, slug: str, evidence_id: str) -> None:
        """Delete evidence and its extractions."""
        path = self._find_evidence_path(slug, evidence_id)
        if path and path.exists():
            path.unlink()
        for extraction_path in [
            self.layout.evidence_outcomes_path(slug, evidence_id),
            self.layout.evidence_rationales_path(slug, evidence_id),
        ]:
            if extraction_path.exists():
                extraction_path.unlink()

"""Document index: metadata-only mapping of trials to evidence documents.

Builds a lightweight index recording which evidence documents mention which
trials.  No edges are created -- this is purely "document X mentions trials
A, B, C".  An orchestrating agent can later use this index to decide which
documents are worth reading in full.
"""

from __future__ import annotations

import logging
import re

from pydantic import BaseModel, ConfigDict, Field

from trial_data.models.enriched_lineage import EvidenceTier
from trial_data.models.evidence import EvidenceItem, EvidenceType
from trial_data.models.trial import TrialNormalized
from trial_data.storage.layout import StorageLayout

logger = logging.getLogger(__name__)

_NCT_RE = re.compile(r"NCT\d{8}")

# ── Evidence-type → tier classification ──────────────────────────────
_TIER_1_TYPES: set[EvidenceType] = {
    EvidenceType.FDA_APPROVAL,
    EvidenceType.FDA_DOCUMENT,
    EvidenceType.FDA_LABEL,
    EvidenceType.EMA_DOCUMENT,
    EvidenceType.SEC_FILING,
}

_TIER_2_TYPES: set[EvidenceType] = {
    EvidenceType.DRUG_LABEL,
}

# Everything not in TIER_1 or TIER_2 defaults to TIER_3.


def _classify_tier(evidence_type: EvidenceType) -> EvidenceTier:
    """Map an evidence type to its evidence tier."""
    if evidence_type in _TIER_1_TYPES:
        return EvidenceTier.TIER_1
    if evidence_type in _TIER_2_TYPES:
        return EvidenceTier.TIER_2
    return EvidenceTier.TIER_3


# ── Models ────────────────────────────────────────────────────────────


class DocumentRef(BaseModel):
    """A single evidence document and the trials it mentions."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    evidence_type: str  # e.g. "fda_document", "publication", "sec_filing"
    title: str
    tier: EvidenceTier
    mentioned_trials: list[str] = Field(
        default_factory=list,
        description="NCT IDs of trials found in this document",
    )
    url: str | None = None


class TrialDocumentIndex(BaseModel):
    """Two-way index mapping trials ↔ evidence documents."""

    model_config = ConfigDict(extra="forbid")

    # nct_id → list of docs mentioning this trial
    trial_documents: dict[str, list[DocumentRef]] = Field(default_factory=dict)
    # evidence_id → list of NCT IDs mentioned in that document
    document_trials: dict[str, list[str]] = Field(default_factory=dict)


# ── Builder ───────────────────────────────────────────────────────────


class DocumentIndex:
    """Build a metadata-only index mapping trials to evidence documents.

    Reuses the same name→NCT ID mapping pattern as
    :class:`~trial_data.builders.cross_ref_extractor.CrossRefExtractor`:
    trial acronyms and org-study-IDs are compiled into a single regex so
    that documents referencing trials by name (e.g. "FLAURA", "D5160C00003")
    are correctly resolved back to NCT IDs.
    """

    def __init__(
        self,
        slug: str,
        layout: StorageLayout,
        trials: list[TrialNormalized],
        evidence: list[EvidenceItem],
    ) -> None:
        self.slug = slug
        self.layout = layout
        self.trials = trials
        self.evidence = evidence
        self._nct_ids: set[str] = {t.nct_id for t in trials}

        # Build name → NCT ID lookup (same pattern as CrossRefExtractor)
        self._name_to_nct: dict[str, str] = {}
        for t in trials:
            if t.acronym:
                self._name_to_nct[t.acronym.upper()] = t.nct_id
            if t.org_study_id:
                self._name_to_nct[t.org_study_id.upper()] = t.nct_id

        # Compile regex for known trial names (≥3 chars, longest first)
        name_patterns = sorted(
            (re.escape(n) for n in self._name_to_nct if len(n) >= 3),
            key=len,
            reverse=True,
        )
        self._name_re: re.Pattern[str] | None = (
            re.compile(
                r"\b(" + "|".join(name_patterns) + r")\b",
                re.IGNORECASE,
            )
            if name_patterns
            else None
        )

    # ── helpers ───────────────────────────────────────────────────────

    def _find_trial_refs_in_text(self, text: str) -> set[str]:
        """Find all known-trial NCT IDs referenced in *text*.

        Matches explicit NCT IDs and trial names (acronyms, org study IDs)
        mapped back to NCT IDs.
        """
        found: set[str] = set()

        # 1. Explicit NCT IDs
        for nct_id in _NCT_RE.findall(text):
            if nct_id in self._nct_ids:
                found.add(nct_id)

        # 2. Trial names
        if self._name_re:
            for match in self._name_re.finditer(text):
                name = match.group(1).upper()
                nct_id = self._name_to_nct.get(name)
                if nct_id:
                    found.add(nct_id)

        return found

    # ── public API ────────────────────────────────────────────────────

    def build(self) -> TrialDocumentIndex:
        """Scan all evidence items and build the two-way index."""
        trial_docs: dict[str, list[DocumentRef]] = {nct_id: [] for nct_id in self._nct_ids}
        doc_trials: dict[str, list[str]] = {}

        for ev in self.evidence:
            text = ev.content_text or ev.abstract or ""
            if not text:
                continue

            found_ncts = self._find_trial_refs_in_text(text)
            if not found_ncts:
                continue

            sorted_ncts = sorted(found_ncts)
            tier = _classify_tier(ev.evidence_type)

            ref = DocumentRef(
                evidence_id=ev.id,
                evidence_type=ev.evidence_type.value,
                title=ev.title,
                tier=tier,
                mentioned_trials=sorted_ncts,
                url=ev.url or None,
            )

            # trial → docs
            for nct_id in sorted_ncts:
                if nct_id in trial_docs:
                    trial_docs[nct_id].append(ref)

            # doc → trials
            doc_trials[ev.id] = sorted_ncts

        logger.info(
            "DocumentIndex built for %s: %d trials, %d documents indexed",
            self.slug,
            len(trial_docs),
            len(doc_trials),
        )

        return TrialDocumentIndex(
            trial_documents=trial_docs,
            document_trials=doc_trials,
        )

"""Document reader sub-agent for evidence-backed lineage edge detection.

Reads a single document to determine whether it describes a strategic
connection between two specific clinical trials. Uses a single LLM call
(no tool-use loop) with the full document text.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from trial_data.agents.providers import _is_reasoning_model, create_adapter
from trial_data.models.evidence import EvidenceItem, EvidenceType
from trial_data.models.extraction import ExtractionCacheKey
from trial_data.models.trial import TrialNormalized

logger = logging.getLogger(__name__)

PROMPT_VERSION = "doc_reader_v1"

# Maximum document length before truncation (characters)
_MAX_DOC_CHARS = 100_000

# Evidence types mapped to evidence tiers
_TIER_1_TYPES: frozenset[EvidenceType] = frozenset(
    {
        EvidenceType.FDA_APPROVAL,
        EvidenceType.FDA_DOCUMENT,
        EvidenceType.EMA_DOCUMENT,
        EvidenceType.SEC_FILING,
    }
)
_TIER_2_TYPES: frozenset[EvidenceType] = frozenset(
    {
        EvidenceType.FDA_LABEL,
        EvidenceType.DRUG_LABEL,
    }
)
_TIER_3_TYPES: frozenset[EvidenceType] = frozenset(
    {
        EvidenceType.PUBLICATION,
        EvidenceType.CONFERENCE_ABSTRACT,
    }
)

SYSTEM_PROMPT = """\
You are reading a clinical development document to determine if it describes \
strategic connections between specific clinical trial pairs.

A strategic connection means the sponsor deliberately designed the later trial \
based on results, strategy, or learnings from the earlier trial.

You will be given one or more trial pairs to investigate in this document. \
Read the document carefully and assess EACH pair independently.

For each pair, if the document describes a strategic connection:
- Quote the relevant text EXACTLY
- Note the page, section, or paragraph where you found it
- Classify the relationship type
- Explain the directionality (which trial informed which)

Connections can be EXPLICIT ("based on X results, we designed Y") or \
IMPLICIT (document discusses resistance mechanisms after drug X, and the \
target trial addresses those exact mechanisms). Both count as connected=true — \
quote the relevant evidence and explain the strategic reasoning.

If the document does NOT describe any strategic connection (explicit or \
implicit) between a specific pair, say connected: false and explain why.

Respond with ONLY this JSON (no markdown):
{
  "readings": [
    {
      "source_nct_id": "...",
      "target_nct_id": "...",
      "connected": true/false,
      "relationship_type": "phase_progression|confirmatory|indication_expansion|\
combination_expansion|population_refinement|dose_expansion|\
geographic_expansion|real_world_evidence" or null,
      "edge_tags": ["all", "applicable", "types"],
      "supporting_quote": "exact quote from the document" or null,
      "quote_location": "Section X, paragraph Y" or null,
      "rationale": "explanation",
      "directionality": "source_informed_target" or "target_informed_source" or null
    }
  ]
}"""


class DocumentReading(BaseModel):
    """Result of reading a single document for a trial-pair connection."""

    evidence_id: str
    source_nct_id: str
    target_nct_id: str
    connected: bool
    relationship_type: str | None = None
    edge_tags: list[str] = Field(default_factory=list)
    supporting_quote: str | None = None
    quote_location: str | None = None
    rationale: str = ""
    evidence_tier: str  # Set from document type, NOT by LLM
    directionality: str | None = None  # "source_informed_target" or "target_informed_source"


def _evidence_tier(evidence_type: EvidenceType) -> str:
    """Map evidence type to tier string."""
    if evidence_type in _TIER_1_TYPES:
        return "tier_1"
    if evidence_type in _TIER_2_TYPES:
        return "tier_2"
    if evidence_type in _TIER_3_TYPES:
        return "tier_3"
    # Default: treat unknown types as tier 3
    return "tier_3"


def _trial_summary_for_prompt(trial: TrialNormalized) -> dict[str, Any]:
    """Build a compact trial summary for inclusion in the LLM prompt."""
    phases = [p.value for p in trial.phases] if trial.phases else []
    conditions = trial.conditions[:5] if trial.conditions else []
    drugs = [i.name for i in trial.interventions[:5]] if trial.interventions else []
    primary_outcomes = (
        [o.measure[:120] for o in trial.primary_outcomes[:3]] if trial.primary_outcomes else []
    )
    return {
        "nct_id": trial.nct_id,
        "acronym": trial.acronym,
        "org_study_id": trial.org_study_id,
        "title": trial.brief_title,
        "phases": phases,
        "primary_purpose": trial.primary_purpose,
        "conditions": conditions,
        "interventions": drugs,
        "primary_outcomes": primary_outcomes,
    }


def _document_type_label(evidence_type: EvidenceType) -> str:
    """Human-readable label for the document type."""
    labels: dict[EvidenceType, str] = {
        EvidenceType.FDA_APPROVAL: "FDA Approval Document",
        EvidenceType.FDA_DOCUMENT: "FDA Clinical Review",
        EvidenceType.FDA_LABEL: "FDA Drug Label",
        EvidenceType.EMA_DOCUMENT: "EMA EPAR",
        EvidenceType.SEC_FILING: "SEC Filing",
        EvidenceType.PUBLICATION: "Publication",
        EvidenceType.CONFERENCE_ABSTRACT: "Conference Abstract",
        EvidenceType.DRUG_LABEL: "Drug Label",
        EvidenceType.PRESS_RELEASE: "Press Release",
        EvidenceType.NEWS_ARTICLE: "News Article",
        EvidenceType.PATENT: "Patent",
    }
    return labels.get(evidence_type, evidence_type.value.replace("_", " ").title())


def _parse_json_response(text: str) -> dict | None:
    """Extract JSON from LLM response, handling markdown code blocks."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
        logger.warning("Could not parse JSON from response: %.200s", text)
        return None


class DocumentReader:
    """Sub-agent that reads a single document to find trial-pair connections.

    Uses a single LLM call per document-pair (no tool-use loop). The LLM
    reads the full document text and determines whether it describes a
    strategic connection between two specified trials.
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-5.4",
        cache_dir: Path | None = None,
        drug_name: str | None = None,
        drug_synonyms: list[str] | None = None,
        indication: str | None = None,
    ):
        self.provider = provider
        self.model = model
        self._cache_dir = cache_dir
        self.drug_name = drug_name
        self.drug_synonyms = drug_synonyms or []
        self.indication = indication
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    # ── .env loading ─────────────────────────────────────────────────

    @staticmethod
    def _load_dotenv() -> None:
        """Load .env file from project root if present (no dependency needed)."""
        import os

        candidate = Path(__file__).resolve().parent
        for _ in range(5):
            env_file = candidate / ".env"
            if env_file.is_file():
                for ln in env_file.read_text().splitlines():
                    ln = ln.strip()
                    if not ln or ln.startswith("#") or "=" not in ln:
                        continue
                    key, _, value = ln.partition("=")
                    key = key.strip()
                    value = value.strip().strip("\"'")
                    if key and key not in os.environ:
                        os.environ[key] = value
                break
            candidate = candidate.parent

    def _check_api_key(self) -> None:
        """Load .env and fail fast if the API key is missing."""
        import os

        self._load_dotenv()

        if self.provider == "openai":
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY not set. Export it or add to .env file.")
        elif self.provider == "gemini":
            if not os.environ.get("GOOGLE_API_KEY") and not os.environ.get(
                "GOOGLE_APPLICATION_CREDENTIALS"
            ):
                raise RuntimeError("GOOGLE_API_KEY (or GOOGLE_APPLICATION_CREDENTIALS) not set.")

    # ── Caching ──────────────────────────────────────────────────────

    def _cache_key(
        self,
        evidence_id: str,
        source_nct_id: str,
        target_nct_id: str,
    ) -> ExtractionCacheKey:
        content = f"{evidence_id}:{source_nct_id}:{target_nct_id}"
        evidence_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        prompt_hash = hashlib.sha256(PROMPT_VERSION.encode()).hexdigest()[:16]
        return ExtractionCacheKey(
            evidence_hash=evidence_hash,
            prompt_hash=prompt_hash,
            model_id=self.model,
            extraction_type="document_reading",
        )

    def _read_cache(self, key: ExtractionCacheKey) -> dict | None:
        if self._cache_dir is None:
            return None
        path = self._cache_dir / key.to_filename()
        if path.exists():
            try:
                return json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                return None
        return None

    def _write_cache(self, key: ExtractionCacheKey, data: dict) -> None:
        if self._cache_dir is None:
            return
        path = self._cache_dir / key.to_filename()
        path.write_text(json.dumps(data, default=str))

    # ── LLM call ─────────────────────────────────────────────────────

    def _call_llm(self, system_prompt: str, user_message: str) -> str | None:
        """Make a single LLM call and return the text response."""
        adapter = create_adapter(self.provider)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        is_reasoning = _is_reasoning_model(self.model)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": [],  # No tools — single-call reader
        }

        if is_reasoning:
            kwargs["temperature"] = 1.0  # Ignored by adapter for reasoning models
            kwargs["max_tokens"] = 16_384
        else:
            kwargs["temperature"] = 0.0
            kwargs["max_tokens"] = 4_096

        text, _ = adapter.call(**kwargs)
        return text

    # ── Main entry point ─────────────────────────────────────────────

    def read_for_connection(
        self,
        evidence_item: EvidenceItem,
        source_trial: TrialNormalized,
        target_trial: TrialNormalized,
    ) -> DocumentReading:
        """Read a document for a single trial pair. Delegates to batch."""
        results = self.read_for_connections(
            evidence_item, [(source_trial, target_trial)],
        )
        return results[0]

    def read_for_connections(
        self,
        evidence_item: EvidenceItem,
        trial_pairs: list[tuple[TrialNormalized, TrialNormalized]],
    ) -> list[DocumentReading]:
        """Read a document for MULTIPLE trial pairs in one LLM call.

        The document is loaded once and the LLM assesses all pairs
        simultaneously, returning a structured reading per pair.
        """
        self._check_api_key()
        tier = _evidence_tier(evidence_item.evidence_type)

        # Check cache for each pair — only send uncached ones to LLM
        results: dict[tuple[str, str], DocumentReading] = {}
        uncached_pairs: list[tuple[TrialNormalized, TrialNormalized]] = []

        for source_trial, target_trial in trial_pairs:
            cache_key = self._cache_key(
                evidence_item.id,
                source_trial.nct_id,
                target_trial.nct_id,
            )
            cached = self._read_cache(cache_key)
            if cached is not None:
                try:
                    reading = DocumentReading.model_validate(cached)
                    results[(source_trial.nct_id, target_trial.nct_id)] = reading
                    continue
                except Exception:
                    pass
            uncached_pairs.append((source_trial, target_trial))

        if not uncached_pairs:
            # All cached
            return [
                results[(s.nct_id, t.nct_id)]
                for s, t in trial_pairs
            ]

        # Build document text (once for all pairs)
        doc_text = evidence_item.content_text or evidence_item.abstract or ""
        truncated = False
        if len(doc_text) > _MAX_DOC_CHARS:
            doc_text = doc_text[:_MAX_DOC_CHARS]
            truncated = True

        doc_type_label = _document_type_label(evidence_item.evidence_type)

        truncation_note = ""
        if truncated:
            truncation_note = (
                "\n\nNOTE: This document has been truncated to the first "
                f"{_MAX_DOC_CHARS:,} characters."
            )

        # Build trial pairs section
        pairs_text = ""
        for i, (src, tgt) in enumerate(uncached_pairs, 1):
            src_summary = _trial_summary_for_prompt(src)
            tgt_summary = _trial_summary_for_prompt(tgt)
            pairs_text += (
                f"\n=== PAIR {i} ===\n"
                f"Source: {json.dumps(src_summary)}\n"
                f"Target: {json.dumps(tgt_summary)}\n"
            )

        # Drug context header
        drug_context = ""
        if self.drug_name:
            drug_context = f"Drug: {self.drug_name}"
            if self.drug_synonyms:
                drug_context += (
                    f" (also known as: {', '.join(self.drug_synonyms)})"
                )
            drug_context += "\n"
            if self.indication:
                drug_context += f"Indication: {self.indication}\n"
            drug_context += "\n"

        # Document metadata
        doc_metadata = ""
        if evidence_item.metadata:
            try:
                meta_dict = (
                    evidence_item.metadata.model_dump(mode="json")
                    if hasattr(evidence_item.metadata, "model_dump")
                    else evidence_item.metadata
                )
                # Filter out None values for cleaner display
                meta_dict = {
                    k: v for k, v in meta_dict.items()
                    if v is not None
                }
                if meta_dict:
                    doc_metadata = (
                        f"Document metadata: "
                        f"{json.dumps(meta_dict, default=str)}\n"
                    )
            except Exception:
                pass

        user_message = (
            f"{drug_context}"
            f"Document type: {doc_type_label}\n"
            f"Document title: {evidence_item.title}\n"
            f"Source URL: {evidence_item.url}\n"
            f"{doc_metadata}\n"
            f"=== TRIAL PAIRS TO INVESTIGATE "
            f"({len(uncached_pairs)}) ==={pairs_text}\n\n"
            f"=== DOCUMENT TEXT ===\n"
            f"{doc_text}"
            f"{truncation_note}"
        )

        # Call LLM
        response_text = self._call_llm(SYSTEM_PROMPT, user_message)

        # Parse response
        parsed = _parse_json_response(response_text) if response_text else None

        # Extract readings array
        readings_data: list[dict] = []
        if parsed is not None:
            if isinstance(parsed, dict):
                readings_data = parsed.get("readings", [])
                # Handle single-pair legacy format
                if not readings_data and "connected" in parsed:
                    readings_data = [parsed]
            elif isinstance(parsed, list):
                readings_data = parsed

        # Index LLM readings by pair
        llm_readings: dict[tuple[str, str], dict] = {}
        for rd in readings_data:
            pair = (
                rd.get("source_nct_id", ""),
                rd.get("target_nct_id", ""),
            )
            llm_readings[pair] = rd

        # Build DocumentReading for each uncached pair
        for src, tgt in uncached_pairs:
            pair = (src.nct_id, tgt.nct_id)
            rd = llm_readings.get(pair, {})

            reading = DocumentReading(
                evidence_id=evidence_item.id,
                source_nct_id=src.nct_id,
                target_nct_id=tgt.nct_id,
                connected=bool(rd.get("connected", False)),
                relationship_type=rd.get("relationship_type"),
                edge_tags=rd.get("edge_tags", []),
                supporting_quote=rd.get("supporting_quote"),
                quote_location=rd.get("quote_location"),
                rationale=rd.get(
                    "rationale",
                    "No LLM response for this pair" if not rd else "",
                ),
                evidence_tier=tier,
                directionality=rd.get("directionality"),
            )

            # Cache each pair individually
            cache_key = self._cache_key(
                evidence_item.id, src.nct_id, tgt.nct_id,
            )
            self._write_cache(cache_key, reading.model_dump(mode="json"))
            results[pair] = reading

        # Return in same order as input
        return [
            results[(s.nct_id, t.nct_id)]
            for s, t in trial_pairs
        ]

"""Outcome extractor sub-agent for structured efficacy/safety data extraction.

Reads a single clinical document (FDA review, EMA EPAR, publication, SEC filing)
and extracts ALL efficacy and safety outcome data as structured records. Uses a
single LLM call per document (no tool-use loop).
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from pathlib import Path
from typing import Any

from trial_data.agents.providers import _is_reasoning_model, create_adapter
from trial_data.models.evidence import EvidenceItem, EvidenceType
from trial_data.models.extraction import (
    EndpointType,
    ExtractedOutcome,
    ExtractionCacheKey,
    ExtractionModel,
)
from trial_data.models.trial import TrialNormalized

logger = logging.getLogger(__name__)

PROMPT_VERSION = "outcome_extractor_v1"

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
You are a clinical data extraction specialist. Your task is to read a clinical \
development document and extract ALL efficacy and safety outcome data mentioned.

You will be given:
1. A document (FDA review, EMA EPAR, publication, SEC filing, etc.)
2. A list of clinical trials that may be referenced in the document

For EACH efficacy or safety result mentioned in the document:
- Identify the trial (match to an NCT ID from the provided list, or note "unknown")
- Extract the endpoint name and type
- Extract the result value, units, comparator arm, statistical significance, and \
confidence interval
- Classify the endpoint type
- Extract a verbatim supporting quote

Be THOROUGH — extract:
- Primary endpoint results
- Secondary endpoint results
- Subgroup analyses
- Interim analysis results
- Updated/mature results (e.g., longer follow-up)
- Safety data (adverse event rates, dose-limiting toxicities, discontinuation rates)
- Pharmacokinetic parameters (Cmax, AUC, half-life)
- Biomarker response rates
- Patient-reported outcomes / quality of life scores
- Overall survival, progression-free survival, response rates, duration of response
- Both treatment arm AND comparator arm results when available

For endpoint_type, use one of: primary_efficacy, secondary_efficacy, safety, \
pharmacokinetic, biomarker, quality_of_life

Respond with ONLY this JSON (no markdown):
{
  "outcomes": [
    {
      "trial_nct_id": "NCTxxxxxxxx",
      "endpoint_type": "primary_efficacy",
      "endpoint_name": "Progression Free Survival",
      "endpoint_description": "Time from randomization to disease progression or death",
      "result_value": "18.9 months",
      "result_unit": "months",
      "comparator": "vs 10.2 months with chemotherapy",
      "statistical_significance": "p<0.001",
      "confidence_interval": "95% CI: 15.2-23.5",
      "trial_phase": "Phase 3",
      "patient_population": "EGFR T790M-positive NSCLC, second-line",
      "timepoint": "median follow-up 12.3 months",
      "supporting_quote": "exact quote from document"
    }
  ]
}

If the document contains no extractable outcomes, return {"outcomes": []}.
Use null for any field where the information is not stated in the document. \
Do NOT infer or calculate values — only extract what is explicitly written."""


def _evidence_tier(evidence_type: EvidenceType) -> str:
    """Map evidence type to tier string."""
    if evidence_type in _TIER_1_TYPES:
        return "tier_1"
    if evidence_type in _TIER_2_TYPES:
        return "tier_2"
    if evidence_type in _TIER_3_TYPES:
        return "tier_3"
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


def _normalize_endpoint_type(raw: str | None) -> EndpointType:
    """Normalize an LLM-produced endpoint type string to EndpointType enum."""
    if raw is None:
        return EndpointType.OTHER
    raw = raw.strip().lower().replace(" ", "_").replace("-", "_")
    try:
        return EndpointType(raw)
    except ValueError:
        # Fuzzy matching for common variations
        if "primary" in raw and "efficacy" in raw:
            return EndpointType.PRIMARY_EFFICACY
        if "secondary" in raw and "efficacy" in raw:
            return EndpointType.SECONDARY_EFFICACY
        if "safety" in raw or "adverse" in raw or "toxicity" in raw:
            return EndpointType.SAFETY
        if "pk" in raw or "pharmacokinetic" in raw:
            return EndpointType.PHARMACOKINETIC
        if "biomarker" in raw:
            return EndpointType.BIOMARKER
        if "quality" in raw or "qol" in raw or "pro" in raw:
            return EndpointType.QUALITY_OF_LIFE
        return EndpointType.OTHER


class OutcomeExtractor:
    """Sub-agent that reads a single document to extract structured outcome data.

    Uses a single LLM call per document (no tool-use loop). The LLM reads the
    full document text and extracts all efficacy/safety results as structured
    records linked to specific trials.
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-5.4",
        cache_dir: Path | None = None,
        drug_name: str | None = None,
        drug_synonyms: list[str] | None = None,
    ):
        self.provider = provider
        self.model = model
        self._cache_dir = cache_dir
        self.drug_name = drug_name
        self.drug_synonyms = drug_synonyms or []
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

    def _cache_key(self, evidence_id: str) -> ExtractionCacheKey:
        content = f"{evidence_id}:outcomes"
        evidence_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        prompt_hash = hashlib.sha256(PROMPT_VERSION.encode()).hexdigest()[:16]
        return ExtractionCacheKey(
            evidence_hash=evidence_hash,
            prompt_hash=prompt_hash,
            model_id=self.model,
            extraction_type="outcome_extraction",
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
            "tools": [],  # No tools — single-call extractor
        }

        if is_reasoning:
            kwargs["temperature"] = 1.0  # Ignored by adapter for reasoning models
            kwargs["max_tokens"] = 16_384
        else:
            kwargs["temperature"] = 0.0
            kwargs["max_tokens"] = 8_192

        text, _ = adapter.call(**kwargs)
        return text

    # ── Main entry point ─────────────────────────────────────────────

    def extract_from_document(
        self,
        evidence: EvidenceItem,
        trials: list[TrialNormalized],
    ) -> list[ExtractedOutcome]:
        """Extract all efficacy/safety outcomes from a single document.

        Args:
            evidence: The document to read (with content_text or abstract).
            trials: List of trials that may be referenced in the document.

        Returns:
            List of ExtractedOutcome objects, one per extracted result.
        """
        self._check_api_key()
        tier = _evidence_tier(evidence.evidence_type)

        # Check cache
        cache_key = self._cache_key(evidence.id)
        cached = self._read_cache(cache_key)
        if cached is not None:
            try:
                return [
                    ExtractedOutcome.model_validate(item)
                    for item in cached.get("outcomes", [])
                ]
            except Exception:
                logger.warning("Cache entry invalid for %s, re-extracting", evidence.id)

        # Build document text
        doc_text = evidence.content_text or evidence.abstract or ""
        if not doc_text.strip():
            logger.info("No text content for evidence %s, skipping", evidence.id)
            return []

        truncated = False
        if len(doc_text) > _MAX_DOC_CHARS:
            doc_text = doc_text[:_MAX_DOC_CHARS]
            truncated = True

        doc_type_label = _document_type_label(evidence.evidence_type)

        # Build trial summaries section
        trials_text = ""
        if trials:
            trials_text = "\n=== TRIALS THAT MAY BE REFERENCED ===\n"
            for trial in trials:
                summary = _trial_summary_for_prompt(trial)
                trials_text += f"  {json.dumps(summary)}\n"

        # Drug context header
        drug_context = ""
        if self.drug_name:
            drug_context = f"Drug: {self.drug_name}"
            if self.drug_synonyms:
                drug_context += f" (also known as: {', '.join(self.drug_synonyms)})"
            drug_context += "\n"

        # Document metadata
        doc_metadata = ""
        if evidence.metadata:
            try:
                meta_dict = (
                    evidence.metadata.model_dump(mode="json")
                    if hasattr(evidence.metadata, "model_dump")
                    else evidence.metadata
                )
                meta_dict = {k: v for k, v in meta_dict.items() if v is not None}
                if meta_dict:
                    doc_metadata = f"Document metadata: {json.dumps(meta_dict, default=str)}\n"
            except Exception:
                pass

        truncation_note = ""
        if truncated:
            truncation_note = (
                "\n\nNOTE: This document has been truncated to the first "
                f"{_MAX_DOC_CHARS:,} characters."
            )

        user_message = (
            f"{drug_context}"
            f"Document type: {doc_type_label}\n"
            f"Document title: {evidence.title}\n"
            f"Source URL: {evidence.url}\n"
            f"Evidence tier: {tier}\n"
            f"{doc_metadata}"
            f"{trials_text}\n"
            f"=== DOCUMENT TEXT ===\n"
            f"{doc_text}"
            f"{truncation_note}"
        )

        # Call LLM
        response_text = self._call_llm(SYSTEM_PROMPT, user_message)

        # Parse response
        parsed = _parse_json_response(response_text) if response_text else None

        outcomes_data: list[dict] = []
        if parsed is not None:
            if isinstance(parsed, dict):
                outcomes_data = parsed.get("outcomes", [])
            elif isinstance(parsed, list):
                outcomes_data = parsed

        # Build extraction model metadata
        is_reasoning = _is_reasoning_model(self.model)
        extraction_model = ExtractionModel(
            provider=self.provider,
            model_id=self.model,
            temperature=1.0 if is_reasoning else 0.0,
            max_tokens=16_384 if is_reasoning else 8_192,
        )

        # Convert raw LLM output to ExtractedOutcome objects
        results: list[ExtractedOutcome] = []
        for raw in outcomes_data:
            outcome_id = f"oc_{uuid.uuid4().hex[:12]}"
            endpoint_type = _normalize_endpoint_type(raw.get("endpoint_type"))
            supporting_quote = raw.get("supporting_quote")

            try:
                outcome = ExtractedOutcome(
                    id=outcome_id,
                    evidence_id=evidence.id,
                    endpoint_type=endpoint_type,
                    endpoint_name=raw.get("endpoint_name", "Unknown endpoint"),
                    endpoint_description=raw.get("endpoint_description"),
                    result_value=raw.get("result_value"),
                    result_unit=raw.get("result_unit"),
                    comparator=raw.get("comparator"),
                    statistical_significance=raw.get("statistical_significance"),
                    confidence_interval=raw.get("confidence_interval"),
                    trial_nct_id=raw.get("trial_nct_id"),
                    trial_phase=raw.get("trial_phase"),
                    patient_population=raw.get("patient_population"),
                    timepoint=raw.get("timepoint"),
                    source_snippets=[supporting_quote] if supporting_quote else [],
                    extraction_model=extraction_model,
                )
                results.append(outcome)
            except Exception:
                logger.warning(
                    "Failed to parse outcome from evidence %s: %s",
                    evidence.id,
                    json.dumps(raw)[:200],
                    exc_info=True,
                )

        # Cache results
        cache_data = {"outcomes": [o.model_dump(mode="json") for o in results]}
        self._write_cache(cache_key, cache_data)

        logger.info(
            "Extracted %d outcomes from %s (%s)",
            len(results),
            evidence.id,
            doc_type_label,
        )
        return results

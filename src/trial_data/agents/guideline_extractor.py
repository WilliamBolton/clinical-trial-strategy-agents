"""Guideline extractor sub-agent for clinical practice guideline documents.

Reads guideline documents (PDFs/text) and extracts structured GuidelineEntry
objects describing treatment recommendations, evidence levels, and changes
from prior guideline versions. Uses a single LLM call with caching.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from trial_data.agents.providers import _is_reasoning_model, create_adapter
from trial_data.models.evidence import EvidenceItem
from trial_data.models.extraction import ExtractionCacheKey, ExtractionModel, GuidelineEntry

logger = logging.getLogger(__name__)

PROMPT_VERSION = "guideline_extractor_v1"

# Maximum document length before truncation (characters)
_MAX_DOC_CHARS = 120_000

SYSTEM_PROMPT = """\
You are extracting structured clinical practice guideline recommendations \
from a medical guideline document.

Your task is to identify ALL treatment recommendations relevant to the \
specified drug and indication. For each recommendation, capture:

1. The specific indication/setting (e.g., "EGFR+ NSCLC, first-line")
2. All recommended regimens with their preference level and evidence grade
3. What changed compared to the prior version of this guideline
4. The current standard of care for that setting

Evidence levels follow ESMO/ASCO conventions:
- Level of evidence: I (meta-analyses/RCTs), II (small RCTs/large non-randomized), \
III (prospective cohort), IV (retrospective/case series), V (expert opinion)
- Grade of recommendation: A (strong), B (moderate), C (weak), D (against), E (expert)

Common format: "I, A" means Level I evidence with Grade A recommendation.

Be precise about which setting each recommendation applies to (line of therapy, \
biomarker status, stage, histology, etc.).

Respond with ONLY this JSON (no markdown):
{
  "guidelines": [
    {
      "indication": "specific indication and setting",
      "recommended_regimens": [
        {
          "name": "regimen name",
          "preference_level": "preferred|acceptable|alternative|not_recommended",
          "evidence_level": "I, A"
        }
      ],
      "changes_from_prior": ["description of what changed from prior version"],
      "standard_of_care": "current preferred regimen for this setting"
    }
  ]
}"""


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


class GuidelineExtractor:
    """Sub-agent that reads guideline documents and extracts structured entries.

    Uses a single LLM call per document (no tool-use loop). The LLM reads
    the full guideline text and extracts all treatment recommendations
    relevant to the specified drug and indication.
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-5.4",
        cache_dir: Path | None = None,
        drug_name: str | None = None,
        indication: str | None = None,
    ):
        self.provider = provider
        self.model = model
        self._cache_dir = cache_dir
        self.drug_name = drug_name
        self.indication = indication
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    # -- .env loading --------------------------------------------------------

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

    # -- Caching -------------------------------------------------------------

    def _cache_key(self, evidence_id: str) -> ExtractionCacheKey:
        content = f"{evidence_id}:{self.drug_name}:{self.indication}"
        evidence_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        prompt_hash = hashlib.sha256(PROMPT_VERSION.encode()).hexdigest()[:16]
        return ExtractionCacheKey(
            evidence_hash=evidence_hash,
            prompt_hash=prompt_hash,
            model_id=self.model,
            extraction_type="guideline_extraction",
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

    # -- LLM call ------------------------------------------------------------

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
            "tools": [],  # No tools -- single-call extractor
        }

        if is_reasoning:
            kwargs["temperature"] = 1.0  # Ignored by adapter for reasoning models
            kwargs["max_tokens"] = 16_384
        else:
            kwargs["temperature"] = 0.0
            kwargs["max_tokens"] = 4_096

        text, _ = adapter.call(**kwargs)
        return text

    # -- Main entry point ----------------------------------------------------

    def extract_from_document(self, evidence: EvidenceItem) -> list[GuidelineEntry]:
        """Extract guideline entries from a single evidence document.

        Reads the document text, calls the LLM to extract structured
        guideline recommendations, and returns a list of GuidelineEntry
        objects. Results are cached by evidence ID + prompt version.

        Args:
            evidence: The guideline document to extract from. Should have
                content_text and/or abstract populated.

        Returns:
            List of GuidelineEntry objects extracted from the document.
            Returns an empty list if extraction fails or no guidelines found.
        """
        self._check_api_key()

        # Check cache
        cache_key = self._cache_key(evidence.id)
        cached = self._read_cache(cache_key)
        if cached is not None:
            try:
                return [
                    GuidelineEntry.model_validate(entry)
                    for entry in cached.get("guidelines", [])
                ]
            except Exception:
                pass  # Cache corrupted, re-extract

        # Build document text
        doc_text = evidence.content_text or evidence.abstract or ""
        if not doc_text:
            logger.warning(
                "No text content in evidence %s (%s), skipping",
                evidence.id,
                evidence.title,
            )
            return []

        truncated = False
        if len(doc_text) > _MAX_DOC_CHARS:
            doc_text = doc_text[:_MAX_DOC_CHARS]
            truncated = True

        # Build user message
        drug_context = ""
        if self.drug_name:
            drug_context = f"Drug of interest: {self.drug_name}\n"
        if self.indication:
            drug_context += f"Primary indication: {self.indication}\n"

        truncation_note = ""
        if truncated:
            truncation_note = (
                f"\n\nNOTE: This document has been truncated to the first "
                f"{_MAX_DOC_CHARS:,} characters."
            )

        user_message = (
            f"{drug_context}\n"
            f"Document title: {evidence.title}\n"
            f"Source URL: {evidence.url}\n\n"
            f"=== GUIDELINE DOCUMENT TEXT ===\n"
            f"{doc_text}"
            f"{truncation_note}"
        )

        # Call LLM
        response_text = self._call_llm(SYSTEM_PROMPT, user_message)

        # Parse response
        parsed = _parse_json_response(response_text) if response_text else None

        if parsed is None:
            logger.warning(
                "Failed to parse LLM response for guideline extraction from %s",
                evidence.id,
            )
            # Cache the failure to avoid re-calling
            self._write_cache(cache_key, {"guidelines": []})
            return []

        # Build GuidelineEntry objects from parsed response
        from datetime import date, datetime

        guidelines_data = parsed.get("guidelines", [])
        entries: list[GuidelineEntry] = []

        extraction_model = ExtractionModel(
            provider=self.provider,
            model_id=self.model,
            temperature=0.0 if not _is_reasoning_model(self.model) else 1.0,
        )

        # Parse publication date from evidence if available
        pub_date = date.today()
        if hasattr(evidence, "metadata") and evidence.metadata is not None:
            meta = evidence.metadata
            if hasattr(meta, "publication_date") and meta.publication_date is not None:
                pd = meta.publication_date
                if isinstance(pd, datetime):
                    pub_date = pd.date()
                elif isinstance(pd, date):
                    pub_date = pd

        for i, gl_data in enumerate(guidelines_data):
            indication = gl_data.get("indication", "")
            if not indication:
                continue

            entry_id = hashlib.sha256(
                f"{evidence.id}:{indication}:{i}".encode()
            ).hexdigest()[:16]

            entry = GuidelineEntry(
                id=entry_id,
                source="ESMO",
                indication=indication,
                publication_date=pub_date,
                recommended_regimens=gl_data.get("recommended_regimens", []),
                changes_from_prior=gl_data.get("changes_from_prior", []),
                standard_of_care=gl_data.get("standard_of_care"),
                url=evidence.url,
                evidence_id=evidence.id,
                extraction_model=extraction_model,
            )
            entries.append(entry)

        # Cache results
        cache_data = {
            "guidelines": [e.model_dump(mode="json") for e in entries],
        }
        self._write_cache(cache_key, cache_data)

        logger.info(
            "Extracted %d guideline entries from %s (%s)",
            len(entries),
            evidence.id,
            evidence.title,
        )

        return entries

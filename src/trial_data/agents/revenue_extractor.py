"""Revenue extractor sub-agent for SEC filing analysis.

Reads SEC filing text and extracts product-level revenue figures. Uses a
single LLM call (no tool-use loop) with the full filing text, following
the same pattern as DocumentReader.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from trial_data.agents.providers import _is_reasoning_model, create_adapter
from trial_data.models.evidence import EvidenceItem
from trial_data.models.extraction import ExtractionCacheKey, ExtractionModel, RevenueEntry

logger = logging.getLogger(__name__)

PROMPT_VERSION = "revenue_extractor_v1"

# Maximum document length before truncation (characters)
_MAX_DOC_CHARS = 100_000

SYSTEM_PROMPT = """\
You are a financial analyst extracting product-level revenue data from \
SEC filings (10-K, 10-Q, 20-F, 6-K).

Extract ALL product-level revenue mentions from the filing. For each \
revenue figure found, capture:

1. **Product name** — the exact branded product name (e.g., "TAGRISSO", \
"Keytruda"). Use the official product name, not the generic/INN name.
2. **Period** — the reporting period (e.g., "Q3 2024", "FY 2024", \
"H1 2024"). Use the most specific period mentioned.
3. **Revenue in USD** — the revenue figure in millions of USD. If the \
original currency is not USD, convert using the exchange rate mentioned \
in the filing if available, otherwise note the original currency.
4. **Currency** — the original reporting currency (e.g., "USD", "GBP", "EUR").
5. **Year-over-year growth** — as a decimal fraction (e.g., 0.12 for 12% \
growth, -0.05 for 5% decline). Only include if explicitly stated or \
calculable from prior-year comparisons in the filing.
6. **Geography** — the geographic scope ("global", "US", "ex-US", \
"Europe", "China", etc.). Use "global" if no geographic breakdown is given.
7. **Source snippet** — quote the EXACT text from the filing that contains \
the revenue figure.

Focus on the drug/product specified by the user, but also extract revenue \
for any other products mentioned in the same filing that may be relevant \
(e.g., combination partners, competing products from the same company).

Respond with ONLY this JSON (no markdown):
{
  "revenue_entries": [
    {
      "product_name": "TAGRISSO",
      "period": "Q3 2024",
      "revenue_usd": 1580.0,
      "currency": "USD",
      "growth_yoy": 0.12,
      "geography": "global",
      "source_snippet": "exact quote from filing"
    }
  ]
}

If no product-level revenue figures are found, return:
{"revenue_entries": []}"""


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


class RevenueExtractor:
    """Sub-agent that reads SEC filings to extract product-level revenue.

    Uses a single LLM call per filing (no tool-use loop). The LLM reads
    the full filing text and extracts all product-level revenue mentions.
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
        evidence_hash = hashlib.sha256(evidence_id.encode()).hexdigest()[:16]
        prompt_hash = hashlib.sha256(PROMPT_VERSION.encode()).hexdigest()[:16]
        return ExtractionCacheKey(
            evidence_hash=evidence_hash,
            prompt_hash=prompt_hash,
            model_id=self.model,
            extraction_type="revenue_extraction",
        )

    def _read_cache(self, key: ExtractionCacheKey) -> list[dict] | None:
        if self._cache_dir is None:
            return None
        path = self._cache_dir / key.to_filename()
        if path.exists():
            try:
                data = json.loads(path.read_text())
                if isinstance(data, list):
                    return data
                if isinstance(data, dict) and "revenue_entries" in data:
                    return data["revenue_entries"]
            except (json.JSONDecodeError, OSError):
                return None
        return None

    def _write_cache(self, key: ExtractionCacheKey, entries: list[dict]) -> None:
        if self._cache_dir is None:
            return
        path = self._cache_dir / key.to_filename()
        path.write_text(json.dumps({"revenue_entries": entries}, default=str))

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
            kwargs["max_tokens"] = 4_096

        text, _ = adapter.call(**kwargs)
        return text

    # ── Main entry point ─────────────────────────────────────────────

    def extract_from_filing(self, evidence: EvidenceItem) -> list[RevenueEntry]:
        """Extract product-level revenue entries from an SEC filing.

        Parameters
        ----------
        evidence:
            An EvidenceItem representing an SEC filing with content_text populated.

        Returns
        -------
        list[RevenueEntry]
            Extracted revenue entries, one per product-period-geography combination.
        """
        self._check_api_key()

        # Check cache
        cache_key = self._cache_key(evidence.id)
        cached = self._read_cache(cache_key)
        if cached is not None:
            try:
                return [RevenueEntry.model_validate(entry) for entry in cached]
            except Exception:
                logger.warning("Failed to validate cached revenue entries, re-extracting")

        # Build document text
        doc_text = evidence.content_text or evidence.abstract or ""
        truncated = False
        if len(doc_text) > _MAX_DOC_CHARS:
            doc_text = doc_text[:_MAX_DOC_CHARS]
            truncated = True

        if not doc_text.strip():
            logger.warning("No text content in evidence %s, skipping", evidence.id)
            return []

        # Build user message
        drug_context = ""
        if self.drug_name:
            drug_context = f"Primary drug of interest: {self.drug_name}"
            if self.drug_synonyms:
                drug_context += f" (also known as: {', '.join(self.drug_synonyms)})"
            drug_context += "\n\n"

        truncation_note = ""
        if truncated:
            truncation_note = (
                "\n\nNOTE: This filing has been truncated to the first "
                f"{_MAX_DOC_CHARS:,} characters."
            )

        # Filing metadata
        filing_metadata = ""
        if evidence.metadata:
            try:
                meta_dict = (
                    evidence.metadata.model_dump(mode="json")
                    if hasattr(evidence.metadata, "model_dump")
                    else evidence.metadata
                )
                meta_dict = {k: v for k, v in meta_dict.items() if v is not None}
                if meta_dict:
                    filing_metadata = (
                        f"Filing metadata: {json.dumps(meta_dict, default=str)}\n"
                    )
            except Exception:
                pass

        user_message = (
            f"{drug_context}"
            f"Filing title: {evidence.title}\n"
            f"Source URL: {evidence.url}\n"
            f"{filing_metadata}\n"
            f"=== FILING TEXT ===\n"
            f"{doc_text}"
            f"{truncation_note}"
        )

        # Call LLM
        response_text = self._call_llm(SYSTEM_PROMPT, user_message)

        # Parse response
        parsed = _parse_json_response(response_text) if response_text else None
        if parsed is None:
            logger.warning("No valid JSON response for evidence %s", evidence.id)
            self._write_cache(cache_key, [])
            return []

        raw_entries = parsed.get("revenue_entries", [])

        # Build extraction model metadata
        extraction_model = ExtractionModel(
            provider=self.provider,
            model_id=self.model,
            temperature=0.0 if not _is_reasoning_model(self.model) else 1.0,
        )

        # Convert to RevenueEntry models
        results: list[RevenueEntry] = []
        for entry in raw_entries:
            try:
                revenue = RevenueEntry(
                    product_name=entry.get("product_name", "Unknown"),
                    period=entry.get("period", "Unknown"),
                    revenue_usd=entry.get("revenue_usd"),
                    currency=entry.get("currency", "USD"),
                    growth_yoy=entry.get("growth_yoy"),
                    geography=entry.get("geography"),
                    source_snippet=entry.get("source_snippet", ""),
                    evidence_id=evidence.id,
                    extraction_model=extraction_model,
                )
                results.append(revenue)
            except Exception as e:
                logger.warning("Failed to parse revenue entry: %s — %s", entry, e)

        # Cache results
        cache_data = [r.model_dump(mode="json") for r in results]
        self._write_cache(cache_key, cache_data)

        logger.info(
            "Extracted %d revenue entries from %s",
            len(results),
            evidence.title,
        )
        return results

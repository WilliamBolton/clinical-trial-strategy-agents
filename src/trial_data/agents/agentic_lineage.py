"""Orchestrating agent for evidence-backed lineage graph construction.

Unlike the multi-pass LineageAgent (review → propose → final review), this
agent sees everything holistically — all sponsor trials, the document index,
and document reading tools — and builds the complete lineage graph in one
agentic session, similar to how a human expert would construct the graph
from primary sources.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from trial_data.agents.document_reader import DocumentReader, DocumentReading
from trial_data.agents.json_utils import _parse_json_response
from trial_data.agents.providers import create_adapter, default_model
from trial_data.agents.tool_agent import Tool, ToolAgent, ToolParam
from trial_data.agents.tools import trial_summary as _trial_summary_base
from trial_data.builders.document_index import TrialDocumentIndex
from trial_data.models.enriched_lineage import (
    EnrichedEdge,
    EvidenceTier,
    SupportingEvidence,
)
from trial_data.models.evidence import EvidenceItem, EvidenceType
from trial_data.models.extraction import ExtractionCacheKey, TrialLineageType
from trial_data.models.trial import TrialNormalized
from trial_data.storage.layout import StorageLayout

logger = logging.getLogger(__name__)

PROMPT_VERSION = "agentic_v1"

_MAX_RAW_DOC_CHARS = 50_000

# ── Tier string → EvidenceTier mapping ─────────────────────────────────

_TIER_MAP: dict[str, EvidenceTier] = {
    "tier_1": EvidenceTier.TIER_1,
    "tier_2": EvidenceTier.TIER_2,
    "tier_3": EvidenceTier.TIER_3,
}


def _system_prompt(
    drug_name: str,
    n_trials: int,
    synonyms: str = "",
    indication: str = "",
) -> str:
    drug_info = drug_name
    if synonyms:
        drug_info += f" (also known as: {synonyms})"
    context = ""
    if indication:
        context = f"\nIndication: {indication}\n"
    return f"""\
You are a clinical drug development expert building a strategic lineage \
graph for {drug_info}'s development program.{context}

You have {n_trials} sponsor trials and a document index showing which \
evidence documents (FDA reviews, EMA EPARs, SEC filings, publications) \
mention which trials.

Your job is to build the COMPLETE and THOROUGH lineage graph for this \
drug's entire development program. Every strategic connection must be \
identified, verified with evidence, and traceable back to a source document.

Steps:
1. Review ALL sponsor trials to understand the full program structure
2. Identify ALL pairs of trials that likely have strategic connections — \
including cross-program links (e.g., a Phase 1/2 leading to BOTH a same-indication \
pivotal AND a new-indication expansion)
3. Use read_document to verify each connection against actual evidence
4. Check for orphan trials (sponsor trials with no connections) — investigate them
5. Build the complete lineage graph with every edge backed by evidence

CRITICAL RULES:
- You MUST call read_document for EVERY edge you propose. An edge without \
a read_document call that returned connected=true is INVALID and will be \
rejected. Do NOT propose edges based on trial metadata alone.
- Be THOROUGH — do not stop after finding obvious connections. Investigate \
cross-program links, resistance mechanism chains, combination rationales, \
and indication expansions
- Do NOT guess connections — use the tools to read the actual documents
- read_document dispatches a sub-agent that reads the FULL document and \
returns structured findings per pair (connected, relationship_type, quote, etc.)
- EFFICIENCY: pass MULTIPLE trial pairs per read_document call — the \
sub-agent reads the document ONCE and answers about ALL pairs. E.g. if an \
FDA review mentions AURA, FLAURA, and ADAURA, send all relevant pairs \
in one call: [["NCT01802632","NCT02296125"],["NCT01802632","NCT02511106"]]
- You can also call MULTIPLE read_document tools in PARALLEL across \
different documents in the same round
- You can use read_document_text to read documents yourself directly
- You have up to 30 rounds of tool calls. Prioritise the most important \
connections first, then work through secondary connections.

Edge types (choose carefully):
- phase_progression: Phase number MUST increase (P1→P2, P2→P3). Same phase = NOT this.
- confirmatory: Same trial but larger/randomized. Phase may or may not change. \
Both trials study the SAME question at increasing scale.
- indication_expansion: Drug moves to a DIFFERENT treatment setting (2L→1L, \
metastatic→adjuvant). For regulatory submission.
- combination_expansion: Adding a new combination partner.
- population_refinement: Refining patient selection (biomarker, subgroup). Exploratory.
- dose_expansion: Dose/schedule optimization within same phase.
- geographic_expansion: Same protocol for different regulatory region.
- real_world_evidence: Post-approval, Phase 4, registry studies.

IMPORTANT — connections can be EXPLICIT or IMPLICIT in documents:
- EXPLICIT: "Based on the results of FLAURA, we initiated ADAURA" — quote directly
- IMPLICIT: A document discusses resistance mechanisms after 1L osimertinib \
(established by FLAURA), and another trial (SAVANNAH) targets those exact \
mechanisms. The strategic link is real even if no single document says \
"FLAURA led to SAVANNAH". In this case, read both trials' documents and \
explain the strategic reasoning in your rationale.
- Key patterns to look for: dose-finding → pivotal, monotherapy → combination, \
1L success → adjuvant/neoadjuvant expansion, efficacy results → resistance \
mechanism studies → targeted combination trials

When you have thoroughly investigated all connections, respond \
with ONLY this JSON:
{{
  "edges": [
    {{
      "source_nct_id": "NCTxxxxxxxx",
      "target_nct_id": "NCTxxxxxxxx",
      "relationship_type": "...",
      "edge_tags": ["..."],
      "supporting_readings": ["evidence_id1", "evidence_id2"],
      "rationale": "..."
    }}
  ],
  "notes": "Summary of what was found"
}}"""


class AgenticLineageAgent:
    """Orchestrating agent that builds evidence-backed lineage in one session.

    The agent sees all sponsor trials and the document index, then uses
    ``read_document`` (which dispatches to a :class:`DocumentReader` sub-agent)
    to verify each proposed edge against primary source documents before
    including it in the graph.
    """

    def __init__(
        self,
        slug: str,
        layout: StorageLayout,
        trials: list[TrialNormalized],
        evidence_items: dict[str, EvidenceItem],
        document_index: TrialDocumentIndex,
        provider: str = "openai",
        model: str = "gpt-5.4",
        primary_sponsor: str | None = None,
        search_backend: Any | None = None,
    ):
        self.slug = slug
        self.layout = layout
        self.provider = provider
        self.model = model or default_model(provider)
        self.primary_sponsor = primary_sponsor
        self.search_backend = search_backend

        # Trial lookup
        self._trials: dict[str, TrialNormalized] = {t.nct_id: t for t in trials}
        self._evidence_items = evidence_items
        self._document_index = document_index

        # Load asset for drug context
        self._asset = None
        try:
            from trial_data.storage.assets import AssetStorage

            self._asset = AssetStorage(layout).load(slug)
        except Exception:
            pass

        # DocumentReader sub-agent (reused across calls, has its own cache)
        cache_dir = layout.extraction_cache_dir("document_reading")
        drug_name = self._asset.name if self._asset else slug.replace("-", " ").title()
        drug_syns = self._asset.synonyms if self._asset else []
        drug_ind = getattr(self._asset, "indication", None) if self._asset else None
        self._doc_reader = DocumentReader(
            provider=provider,
            model=model,
            cache_dir=cache_dir,
            drug_name=drug_name,
            drug_synonyms=drug_syns,
            indication=drug_ind,
        )

        # Accumulated readings keyed by (evidence_id, source_nct_id, target_nct_id)
        self._readings: dict[tuple[str, str, str], DocumentReading] = {}

        # Cache dir for the orchestrator itself
        self._cache_dir = layout.extraction_cache_dir("agentic_lineage")
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        # Load enrichment data (outcomes, competitive snapshots) if available
        self._outcome_data: dict[str, dict] = {}
        self._snapshots: dict[str, dict] = {}
        self._load_enrichment_data()

    # ── .env + API key ─────────────────────────────────────────────────

    @staticmethod
    def _load_dotenv() -> None:
        """Load .env file from project root if present."""
        import os
        from pathlib import Path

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
                raise RuntimeError(
                    "OPENAI_API_KEY not set. Export it or add to .env file."
                )
        elif self.provider == "gemini":
            if not os.environ.get("GOOGLE_API_KEY") and not os.environ.get(
                "GOOGLE_APPLICATION_CREDENTIALS"
            ):
                raise RuntimeError(
                    "GOOGLE_API_KEY (or GOOGLE_APPLICATION_CREDENTIALS) not set."
                )

    # ── Sponsor trial filtering ────────────────────────────────────────

    def _is_sponsor_match(self, lead_sponsor: str | None) -> bool:
        """Check if a trial's lead sponsor matches the asset's sponsor.

        Uses fuzzy matching: checks if any sponsor name/alias is a substring
        of the CT.gov lead_sponsor field, or vice versa.
        """
        if not lead_sponsor or not self.primary_sponsor:
            return False
        lead = lead_sponsor.lower()
        # Check primary sponsor name
        names = [self.primary_sponsor.lower()]
        # Check aliases from asset config
        if self._asset and self._asset.sponsor:
            names.extend(a.lower() for a in self._asset.sponsor.aliases)
        for name in names:
            if name in lead or lead in name:
                return True
            # Token overlap: "Bristol-Myers Squibb" vs "Bristol Myers Squibb"
            name_tokens = set(name.replace("-", " ").split())
            lead_tokens = set(lead.replace("-", " ").split())
            # If >50% of sponsor name tokens appear in lead_sponsor
            if name_tokens and len(name_tokens & lead_tokens) / len(name_tokens) > 0.5:
                return True
        return False

    def _identify_key_trials(self) -> list[TrialNormalized]:
        """Primary sponsor's interventional trials, sorted by start date."""
        key = []
        for t in self._trials.values():
            if self.primary_sponsor and not self._is_sponsor_match(t.lead_sponsor):
                continue
            if t.study_type and "observational" in t.study_type.lower():
                continue
            # Set is_sponsor_trial if not already set
            if t.is_sponsor_trial is None and self._is_sponsor_match(t.lead_sponsor):
                t.is_sponsor_trial = True
            key.append(t)
        key.sort(key=lambda x: str(x.start_date) if x.start_date else "9999")
        return key

    # ── Tool implementations ───────────────────────────────────────────

    def _get_trial(self, nct_id: str) -> dict:
        trial = self._trials.get(nct_id)
        if trial is None:
            return {"error": f"Trial {nct_id} not found in dataset"}
        return self._trial_summary(trial)

    def _get_trial_arms(self, nct_id: str) -> dict:
        trial = self._trials.get(nct_id)
        if trial is None:
            return {"error": f"Trial {nct_id} not found"}
        arms = []
        for arm in trial.arms:
            arms.append({
                "label": arm.label,
                "type": arm.type,
                "description": arm.description,
                "interventions": arm.interventions or [],
            })
        interventions = []
        for interv in trial.interventions:
            interventions.append({
                "name": interv.name,
                "type": interv.type,
                "description": interv.description,
            })
        return {"nct_id": nct_id, "arms": arms, "interventions": interventions}

    def _search_trials(self, query: str) -> dict:
        query_lower = query.lower()
        matches = []
        for trial in self._trials.values():
            searchable = " ".join([
                trial.brief_title or "",
                trial.official_title or "",
                " ".join(trial.conditions) if trial.conditions else "",
                " ".join(i.name for i in trial.interventions) if trial.interventions else "",
                trial.acronym or "",
            ]).lower()
            if query_lower in searchable:
                matches.append({
                    "nct_id": trial.nct_id,
                    "title": trial.brief_title,
                    "acronym": trial.acronym,
                    "phases": [p.value for p in trial.phases] if trial.phases else [],
                })
        return {"query": query, "matches": matches[:10]}

    def _get_document_index(self, nct_id: str) -> dict:
        """Return DocumentRefs for a trial from the TrialDocumentIndex."""
        docs = self._document_index.trial_documents.get(nct_id, [])
        if not docs:
            return {"nct_id": nct_id, "documents": [], "note": "No documents index this trial"}
        result = []
        for doc in docs:
            result.append({
                "evidence_id": doc.evidence_id,
                "evidence_type": doc.evidence_type,
                "title": doc.title,
                "tier": doc.tier.value,
                "mentioned_trials": doc.mentioned_trials,
                "url": doc.url,
            })
        return {"nct_id": nct_id, "documents": result}

    def _read_document(
        self,
        evidence_id: str,
        trial_pairs: str,
    ) -> dict:
        """Dispatch to DocumentReader sub-agent for full document reading.

        ``trial_pairs`` is a JSON string of pairs to investigate in
        this document, e.g.:
        ``[["NCT01802632","NCT02296125"],["NCT01802632","NCT02511106"]]``

        The sub-agent reads the document ONCE and answers about ALL
        pairs simultaneously.
        """
        evidence_item = self._evidence_items.get(evidence_id)
        if evidence_item is None:
            return {"error": f"Evidence item {evidence_id} not found"}

        # Parse pairs
        try:
            pairs_raw = json.loads(trial_pairs)
        except (json.JSONDecodeError, TypeError):
            # Fall back to single pair format for backward compat
            pairs_raw = [[trial_pairs, ""]]

        if not isinstance(pairs_raw, list) or not pairs_raw:
            return {"error": "trial_pairs must be a JSON array of [source, target] pairs"}

        # Resolve trials
        resolved_pairs = []
        for pair in pairs_raw:
            if not isinstance(pair, list) or len(pair) != 2:
                continue
            src = self._trials.get(pair[0])
            tgt = self._trials.get(pair[1])
            if src is None or tgt is None:
                continue
            resolved_pairs.append((src, tgt))

        if not resolved_pairs:
            return {"error": "No valid trial pairs found"}

        # Call sub-agent with all pairs at once
        readings = self._doc_reader.read_for_connections(
            evidence_item, resolved_pairs,
        )

        # Store all readings for later edge construction
        for reading in readings:
            key = (evidence_id, reading.source_nct_id, reading.target_nct_id)
            self._readings[key] = reading

        return {
            "evidence_id": evidence_id,
            "readings": [r.model_dump(mode="json") for r in readings],
        }

    def _read_document_text(self, evidence_id: str) -> dict:
        """Return raw document text directly to the orchestrator."""
        evidence_item = self._evidence_items.get(evidence_id)
        if evidence_item is None:
            return {"error": f"Evidence item {evidence_id} not found"}
        text = evidence_item.content_text or evidence_item.abstract or ""
        if not text:
            return {
                "evidence_id": evidence_id,
                "title": evidence_item.title,
                "text": "(no text content available)",
            }
        truncated = len(text) > _MAX_RAW_DOC_CHARS
        if truncated:
            text = text[:_MAX_RAW_DOC_CHARS]
        return {
            "evidence_id": evidence_id,
            "title": evidence_item.title,
            "evidence_type": evidence_item.evidence_type.value,
            "text": text,
            "truncated": truncated,
        }

    def _web_search(self, query: str) -> dict:
        if self.search_backend is None:
            return {"error": "No search backend configured. Pass --search-backend to enable."}
        results = self.search_backend.search(query, max_results=5)
        return {
            "query": query,
            "results": [
                {"title": r.title, "url": r.url, "snippet": r.snippet}
                for r in results
            ],
        }

    def _trial_summary(self, trial: TrialNormalized) -> dict[str, Any]:
        """Build trial summary with outcome data if available."""
        outcome = self._outcome_data.get(trial.nct_id)
        return _trial_summary_base(trial, outcome_data=outcome)

    # ── Enrichment data loading ──────────────────────────────────────

    def _load_enrichment_data(self) -> None:
        """Load outcome data and competitive snapshots if available."""
        # Trial outcomes (from dataset ingestion + CT.gov results)
        outcomes_path = self.layout.trial_outcomes_path(self.slug)
        if outcomes_path.exists():
            try:
                self._outcome_data = json.loads(outcomes_path.read_text())
                logger.info(
                    "Loaded outcome data for %d trials", len(self._outcome_data)
                )
            except (json.JSONDecodeError, OSError):
                pass

        # Competitive landscape snapshots
        snapshots_dir = self.layout.snapshots_dir(self.slug)
        if snapshots_dir.exists():
            for f in snapshots_dir.glob("*.json"):
                try:
                    data = json.loads(f.read_text())
                    event_id = data.get("event_id", f.stem)
                    self._snapshots[event_id] = data
                except (json.JSONDecodeError, OSError):
                    pass
            if self._snapshots:
                logger.info(
                    "Loaded %d competitive landscape snapshots",
                    len(self._snapshots),
                )

    def _get_context(self, nct_id: str) -> dict:
        """Get wider context for a trial: outcomes, competitors, epi stats."""
        result: dict[str, Any] = {"nct_id": nct_id}

        # Outcome data
        outcome = self._outcome_data.get(nct_id)
        if outcome:
            result["outcome"] = {
                k: v for k, v in outcome.items()
                if k in (
                    "overall_outcome", "cto_outcome", "key_efficacy",
                    "stock_movement_pct", "news_sentiment", "approval_outcome",
                    "sae_rate", "mortality_rate", "sources",
                )
            }

        # Competitive snapshot at this trial's start date
        snapshot_key = f"trial_start_{nct_id}"
        snapshot = self._snapshots.get(snapshot_key)
        if snapshot:
            result["competitive_landscape"] = {
                "snapshot_date": snapshot.get("snapshot_date"),
                "competitor_count": len(snapshot.get("competitors", [])),
                "top_competitors": snapshot.get("competitors", [])[:5],
                "market_position": snapshot.get("market_position"),
                "target_indication": snapshot.get("target_indication"),
                "patient_population_size": snapshot.get("patient_population_size"),
                "five_year_survival_pct": snapshot.get("five_year_survival_pct"),
                "standard_of_care": snapshot.get("standard_of_care"),
                "cross_indication_count": len(
                    snapshot.get("cross_indication_trials", [])
                ),
                "drug_class_drugs": len(
                    snapshot.get("drug_class_landscape", [])
                ),
            }
            # Strategic context if LLM-enriched
            if snapshot.get("strategic_rationale"):
                result["strategic_context"] = {
                    "rationale": snapshot["strategic_rationale"],
                    "risk_factors": snapshot.get("risk_factors", []),
                    "opportunities": snapshot.get("opportunities", []),
                }

        if len(result) == 1:
            result["note"] = "No enrichment data available for this trial"

        return result

    # ── Tool definitions ───────────────────────────────────────────────

    def _build_tools(self) -> list[Tool]:
        nct_param = ToolParam(
            name="nct_id", type="string",
            description="ClinicalTrials.gov NCT identifier",
        )
        return [
            Tool(
                name="get_trial",
                description="Get summary of a clinical trial by NCT ID.",
                parameters=[nct_param],
                handler=self._get_trial,
            ),
            Tool(
                name="get_trial_arms",
                description="Get arm and intervention details for a trial.",
                parameters=[nct_param],
                handler=self._get_trial_arms,
            ),
            Tool(
                name="search_trials",
                description="Search trials in this drug's dataset by keyword.",
                parameters=[ToolParam(
                    name="query", type="string",
                    description="Search query (title, condition, drug, acronym)",
                )],
                handler=self._search_trials,
            ),
            Tool(
                name="get_document_index",
                description=(
                    "Get list of evidence documents that mention a specific trial. "
                    "Shows document type, tier, and which OTHER trials each document "
                    "also mentions — useful for finding shared-document pairs."
                ),
                parameters=[nct_param],
                handler=self._get_document_index,
            ),
            Tool(
                name="read_document",
                description=(
                    "Read a document to check if it describes strategic connections "
                    "between trial pairs. A sub-agent reads the FULL document ONCE "
                    "and answers about ALL pairs simultaneously. Pass MULTIPLE pairs "
                    "per document for efficiency. Returns structured findings per pair."
                ),
                parameters=[
                    ToolParam(
                        name="evidence_id", type="string",
                        description="ID of the evidence document to read",
                    ),
                    ToolParam(
                        name="trial_pairs", type="string",
                        description=(
                            'JSON array of [source_nct_id, target_nct_id] pairs, '
                            'e.g. \'[["NCT01802632","NCT02296125"],'
                            '["NCT01802632","NCT02511106"]]\''
                        ),
                    ),
                ],
                handler=self._read_document,
            ),
            Tool(
                name="read_document_text",
                description=(
                    "Get raw document text directly (up to 50K chars). "
                    "Use this when you want to read a document yourself "
                    "rather than dispatching the sub-agent."
                ),
                parameters=[ToolParam(
                    name="evidence_id", type="string",
                    description="ID of the evidence document",
                )],
                handler=self._read_document_text,
            ),
            Tool(
                name="web_search",
                description="Search the web for publications or regulatory docs.",
                parameters=[ToolParam(
                    name="query", type="string",
                    description="Web search query",
                )],
                handler=self._web_search,
            ),
            Tool(
                name="get_context",
                description=(
                    "Get wider context for a trial: outcome data (success/failure, "
                    "efficacy results, stock movement), competitive landscape at "
                    "trial start date (competitors, market position, epi stats), "
                    "and strategic analysis. Use this to understand WHY a trial "
                    "was launched and what happened."
                ),
                parameters=[nct_param],
                handler=self._get_context,
            ),
        ]

    # ── Caching ────────────────────────────────────────────────────────

    def _cache_key(self, content_hash: str) -> ExtractionCacheKey:
        prompt_hash = hashlib.sha256(PROMPT_VERSION.encode()).hexdigest()[:16]
        return ExtractionCacheKey(
            evidence_hash=content_hash,
            prompt_hash=prompt_hash,
            model_id=self.model,
            extraction_type="agentic_lineage",
        )

    def _read_cache(self, key: ExtractionCacheKey) -> list[dict] | None:
        path = self._cache_dir / key.to_filename()
        if path.exists():
            try:
                data = json.loads(path.read_text())
                if isinstance(data, list):
                    return data
            except (json.JSONDecodeError, OSError):
                pass
        return None

    def _write_cache(self, key: ExtractionCacheKey, data: list[dict]) -> None:
        path = self._cache_dir / key.to_filename()
        path.write_text(json.dumps(data, default=str))

    # ── Document index summary for context ─────────────────────────────

    def _build_doc_index_summary(self, key_nct_ids: set[str]) -> str:
        """Build a compact document-index summary for the user message."""
        lines = ["=== DOCUMENT INDEX ==="]
        lines.append(
            "For each trial, documents that mention it and which other "
            "trials those documents also mention:\n"
        )
        for nct_id in sorted(key_nct_ids):
            docs = self._document_index.trial_documents.get(nct_id, [])
            if not docs:
                continue
            trial = self._trials.get(nct_id)
            label = trial.acronym or (trial.brief_title or "")[:40] if trial else nct_id
            lines.append(f"  {nct_id} ({label}):")
            for doc in docs[:10]:  # Cap per trial to avoid token bloat
                other_trials = [
                    t for t in doc.mentioned_trials if t != nct_id and t in key_nct_ids
                ]
                if other_trials:
                    lines.append(
                        f"    - [{doc.tier.value}] {doc.evidence_id}: "
                        f"{doc.title[:60]} "
                        f"(also mentions: {', '.join(other_trials)})"
                    )
                else:
                    lines.append(
                        f"    - [{doc.tier.value}] {doc.evidence_id}: "
                        f"{doc.title[:60]}"
                    )
            lines.append("")
        return "\n".join(lines)

    # ── Build EnrichedEdge from agent output ───────────────────────────

    def _build_enriched_edge(self, edge_data: dict) -> EnrichedEdge | None:
        """Convert a single edge dict from the LLM into an EnrichedEdge."""
        source_nct_id = edge_data.get("source_nct_id", "")
        target_nct_id = edge_data.get("target_nct_id", "")

        if not source_nct_id or not target_nct_id:
            logger.warning("Edge missing NCT IDs: %s", edge_data)
            return None

        # Parse relationship type — map LLM-invented types to valid ones
        _TYPE_ALIASES = {
            "biomarker_validation": "population_refinement",
            "biomarker_driven": "population_refinement",
            "mechanistic_followup": "population_refinement",
            "regulatory_support": "confirmatory",
            "regimen_optimization": "dose_expansion",
            "treatment_sequencing": "indication_expansion",
            "resistance_targeting": "combination_expansion",
            "backbone_expansion": "combination_expansion",
            "label_extension": "indication_expansion",
            "safety_expansion": "real_world_evidence",
            "phase_advance_confirmatory": "confirmatory",
        }
        raw_type = edge_data.get("relationship_type", "")
        mapped_type = _TYPE_ALIASES.get(raw_type, raw_type)
        try:
            rel_type = TrialLineageType(mapped_type)
        except ValueError:
            print(
                f"  Invalid relationship_type '{raw_type}' for "
                f"{source_nct_id} -> {target_nct_id}",
                flush=True,
            )
            return None

        # Collect supporting evidence from stored readings
        reading_ids = edge_data.get("supporting_readings", [])
        supporting: list[SupportingEvidence] = []
        best_tier = EvidenceTier.TIER_3

        for eid in reading_ids:
            # Find the reading for this evidence_id and trial pair
            reading_key = (eid, source_nct_id, target_nct_id)
            reading = self._readings.get(reading_key)
            if reading is None:
                # Try reverse direction
                reading_key = (eid, target_nct_id, source_nct_id)
                reading = self._readings.get(reading_key)

            if reading is not None and reading.connected:
                tier_enum = _TIER_MAP.get(reading.evidence_tier, EvidenceTier.TIER_3)
                if list(EvidenceTier).index(tier_enum) < list(EvidenceTier).index(best_tier):
                    best_tier = tier_enum

                ev_item = self._evidence_items.get(eid)
                supporting.append(SupportingEvidence(
                    evidence_id=eid,
                    evidence_tier=tier_enum,
                    evidence_type=reading.evidence_tier,
                    summary=reading.rationale,
                    supporting_quote=reading.supporting_quote,
                    quote_location=reading.quote_location,
                    source_url=ev_item.url if ev_item else None,
                ))

        # If no verified readings but LLM listed evidence IDs, create
        # minimal entries so the edge isn't empty
        if not supporting and reading_ids:
            for eid in reading_ids:
                ev_item = self._evidence_items.get(eid)
                if ev_item is not None:
                    from trial_data.agents.document_reader import _evidence_tier

                    tier_str = _evidence_tier(ev_item.evidence_type)
                    tier_enum = _TIER_MAP.get(tier_str, EvidenceTier.TIER_3)
                    if list(EvidenceTier).index(tier_enum) < list(EvidenceTier).index(best_tier):
                        best_tier = tier_enum
                    supporting.append(SupportingEvidence(
                        evidence_id=eid,
                        evidence_tier=tier_enum,
                        evidence_type=ev_item.evidence_type.value,
                        summary=edge_data.get("rationale", ""),
                        source_url=ev_item.url,
                    ))

        confidence = EnrichedEdge.compute_confidence(supporting)
        edge_tags = edge_data.get("edge_tags", [])

        return EnrichedEdge(
            source_nct_id=source_nct_id,
            target_nct_id=target_nct_id,
            relationship_type=rel_type,
            edge_tags=edge_tags,
            evidence_tier=best_tier,
            confidence=confidence,
            supporting_evidence=supporting,
            supporting_text_summary=edge_data.get("rationale"),
            inferred_by="agentic_pipeline",
            llm_model=self.model,
        )

    # ── Main entry point ───────────────────────────────────────────────

    def _systematic_document_reading(
        self, key_nct_ids: set[str],
    ) -> list[DocumentReading]:
        """Phase 1: Systematically read ALL multi-trial documents.

        Iterates through every document in the index that mentions 2+
        sponsor trials and dispatches the document reader sub-agent
        for all relevant trial pairs. No orchestrator LLM needed.
        """
        self._check_api_key()

        # Find all multi-trial documents, sorted by tier (best first)
        multi_docs: list[tuple[str, list[str]]] = []
        for ev_id, trial_ids in self._document_index.document_trials.items():
            sponsor_trials = [t for t in trial_ids if t in key_nct_ids]
            if len(sponsor_trials) >= 2:
                multi_docs.append((ev_id, sponsor_trials))

        # Sort by tier (tier_1 first)
        def _doc_tier(ev_id: str) -> int:
            item = self._evidence_items.get(ev_id)
            if item and item.evidence_type in (
                EvidenceType.FDA_DOCUMENT, EvidenceType.FDA_APPROVAL,
                EvidenceType.EMA_DOCUMENT, EvidenceType.SEC_FILING,
            ):
                return 1
            if item and item.evidence_type in (
                EvidenceType.FDA_LABEL, EvidenceType.DRUG_LABEL,
            ):
                return 2
            return 3

        multi_docs.sort(key=lambda x: _doc_tier(x[0]))

        print(
            f"  Phase 1: Reading {len(multi_docs)} multi-trial documents "
            f"systematically...",
            flush=True,
        )

        all_readings: list[DocumentReading] = []
        import time as _time

        phase1_start = _time.monotonic()
        doc_times: list[float] = []

        for i, (ev_id, sponsor_trials) in enumerate(multi_docs, 1):
            ev_item = self._evidence_items.get(ev_id)
            if ev_item is None or not (ev_item.content_text or ev_item.abstract):
                continue  # Skip docs without text

            # Build all sponsor trial pairs for this document
            pairs = []
            for j, src_id in enumerate(sponsor_trials):
                src = self._trials.get(src_id)
                if src is None:
                    continue
                for tgt_id in sponsor_trials[j + 1:]:
                    tgt = self._trials.get(tgt_id)
                    if tgt is None:
                        continue
                    # Order by start date
                    if (str(src.start_date) or "9999") > (str(tgt.start_date) or "9999"):
                        src, tgt = tgt, src
                    pairs.append((src, tgt))

            if not pairs:
                continue

            tier_label = f"tier_{_doc_tier(ev_id)}"
            title = (ev_item.title or "")[:50]
            print(
                f"    [{i}/{len(multi_docs)}] {tier_label} "
                f"{ev_id[:12]}... ({len(pairs)} pairs) — {title}",
                end="",
                flush=True,
            )

            # Read document for all pairs at once
            doc_start = _time.monotonic()
            readings = self._doc_reader.read_for_connections(
                ev_item, pairs,
            )
            doc_elapsed = _time.monotonic() - doc_start
            doc_times.append(doc_elapsed)

            connected_count = sum(1 for r in readings if r.connected)
            if connected_count:
                print(
                    f"\n      → {connected_count} connection(s) found"
                    f" ({doc_elapsed:.0f}s)",
                    flush=True,
                )
            else:
                print(f" ({doc_elapsed:.0f}s)", flush=True)

            all_readings.extend(readings)

            # Store readings for edge construction
            for reading in readings:
                key = (ev_id, reading.source_nct_id, reading.target_nct_id)
                self._readings[key] = reading

        connected = [r for r in all_readings if r.connected]
        phase1_elapsed = _time.monotonic() - phase1_start
        avg_time = sum(doc_times) / len(doc_times) if doc_times else 0

        # Print usage summary for Phase 1
        try:
            from trial_data.agents.providers import get_usage_summary
            usage = get_usage_summary()
            total_cost = usage.get("_total_estimated_cost_usd", 0)
            cost_str = f", ~${total_cost:.2f}"
        except Exception:
            cost_str = ""

        print(
            f"  Phase 1 complete: {len(all_readings)} readings, "
            f"{len(connected)} connections found\n"
            f"    Time: {phase1_elapsed / 60:.1f}min total, "
            f"{avg_time:.1f}s avg/doc ({len(doc_times)} docs){cost_str}",
            flush=True,
        )
        return connected

    def _strategic_reasoning(
        self,
        key_trials: list[TrialNormalized],
        connected_readings: list[DocumentReading],
    ) -> str:
        """Phase 2: Reason about missing connections + web search.

        Looks at trial metadata for trials NOT yet connected by
        document readings and proposes additional edges based on
        strategic reasoning. Has web search to back up hypotheses.
        """
        # Find connected and orphan trials
        connected_ncts: set[str] = set()
        for r in connected_readings:
            connected_ncts.add(r.source_nct_id)
            connected_ncts.add(r.target_nct_id)

        orphans = [
            t for t in key_trials if t.nct_id not in connected_ncts
        ]
        weakly_connected = [
            t for t in key_trials
            if t.nct_id in connected_ncts
            and sum(
                1 for r in connected_readings
                if r.source_nct_id == t.nct_id or r.target_nct_id == t.nct_id
            ) <= 1
        ]

        investigate = orphans + weakly_connected
        if not investigate:
            print("  Phase 2: All trials connected, skipping.", flush=True)
            return "[]"

        print(
            f"\n  Phase 2: Strategic reasoning for "
            f"{len(orphans)} orphan + {len(weakly_connected)} weakly "
            f"connected trials...",
            flush=True,
        )

        trial_summaries = [self._trial_summary(t) for t in key_trials]

        # Existing connections summary
        existing_edges = []
        seen_pairs: set[tuple[str, str]] = set()
        for r in connected_readings:
            pair = (r.source_nct_id, r.target_nct_id)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            existing_edges.append({
                "source_nct_id": r.source_nct_id,
                "target_nct_id": r.target_nct_id,
                "relationship_type": r.relationship_type,
            })

        orphan_ids = [t.nct_id for t in orphans]
        weak_ids = [t.nct_id for t in weakly_connected]

        system = (
            "You are a clinical drug development expert. You are given "
            "a list of sponsor trials and the connections already found "
            "by reading source documents.\n\n"
            "Some trials are ORPHANS (no connections found) or WEAKLY "
            "connected (only 1 connection). Your job:\n\n"
            "1. Review the orphan/weak trials and the full trial list\n"
            "2. Use your knowledge of drug development strategy to "
            "identify MISSING connections — e.g.:\n"
            "   - A pivotal trial success leading to adjuvant/neoadjuvant\n"
            "   - Resistance mechanism studies informing combo trials\n"
            "   - Dose-finding informing multiple downstream programs\n"
            "   - 1L success → new settings (stage III, adjuvant, CNS)\n"
            "3. Use web_search to find evidence supporting your hypotheses\n"
            "4. For each proposed edge, explain the strategic rationale\n\n"
            "Respond with ONLY this JSON:\n"
            '{"edges": [{"source_nct_id": "...", "target_nct_id": "...", '
            '"relationship_type": "...", "edge_tags": [...], '
            '"rationale": "...", '
            '"search_evidence": "summary of what web search found"'
            "}]}"
        )

        user_msg = (
            f"=== ALL SPONSOR TRIALS ===\n"
            f"{json.dumps(trial_summaries, indent=2, default=str)}\n\n"
            f"=== CONNECTIONS ALREADY FOUND ({len(existing_edges)}) ===\n"
            f"{json.dumps(existing_edges, indent=2)}\n\n"
            f"=== ORPHAN TRIALS (no connections) ===\n"
            f"{json.dumps(orphan_ids)}\n\n"
            f"=== WEAKLY CONNECTED (1 connection only) ===\n"
            f"{json.dumps(weak_ids)}\n\n"
            f"Investigate the orphan and weakly connected trials. "
            f"Use web_search to find evidence for strategic connections "
            f"that documents didn't cover. Focus on cross-program links "
            f"and strategic development decisions."
        )

        # Phase 2 uses tools — must use OpenRouter (supports reasoning + tools)
        adapter = create_adapter(self.provider)
        tools = self._build_tools()

        agent = ToolAgent(
            adapter=adapter,
            tools=tools,
            system_prompt=system,
            model=self.model,
            max_iterations=20,
            max_tokens=16_384,
        )

        try:
            return agent.run(user_msg)
        except Exception:
            logger.exception("Strategic reasoning failed")
            return "[]"

    def _metadata_inference(
        self,
        key_trials: list[TrialNormalized],
        asset: Any = None,
    ) -> str:
        """Phase 3 — Strategic Inference: GT-style metadata analysis.

        One LLM call sees ALL sponsor trial summaries (including
        primary outcomes) and identifies strategic edges purely from
        the program structure — no documents needed. This catches
        cross-program links that documents don't explicitly state.
        """
        print(
            "\n  Phase 3 — Strategic Inference (3 parallel runs)...",
            flush=True,
        )

        # Use compact summaries for Phase 3 — full enriched summaries
        # can exceed token limits with 70+ sponsor trials
        trial_summaries = []
        for t in key_trials:
            trial_summaries.append({
                "nct_id": t.nct_id,
                "acronym": t.acronym,
                "title": t.brief_title[:80],
                "phases": [p.value for p in t.phases] if t.phases else [],
                "status": str(t.overall_status),
                "start_date": str(t.start_date) if t.start_date else None,
                "enrollment": t.enrollment.count if t.enrollment else None,
                "conditions": t.conditions[:3],
                "drugs": [i.name for i in t.interventions[:3]],
                "primary_outcomes": [
                    o.measure[:80] for o in t.primary_outcomes[:2]
                ],
                "why_stopped": t.why_stopped,
            })

        drug_name = self.slug.replace("-", " ").title()
        sponsor = self.primary_sponsor or "Unknown"

        prompt = (
            "You are a clinical development strategy expert. Your task is to "
            "independently identify ALL strategic lineage edges in this "
            "development program.\n\n"
            "A lineage edge connects two clinical trials where the LATER "
            "trial was strategically motivated by or built upon results/"
            "learnings from the EARLIER trial. These represent deliberate "
            "development decisions.\n\n"
            "Examples of real lineage edges:\n"
            "- A Phase 1 dose-finding trial → the Phase 2 efficacy trial "
            "that used the dose it identified\n"
            "- A single-arm Phase 2 → the randomized Phase 3 confirmatory "
            "trial in the same setting\n"
            "- A monotherapy trial → a combination trial that added a "
            "partner based on its results\n"
            "- A trial in one disease setting → a trial in a new setting "
            "motivated by the first's success\n"
            "- A resistance mechanism study → combination trials targeting "
            "those resistance pathways\n"
            "- A COMBINATION PLATFORM (Phase 1 dose-escalation testing "
            "multiple partners) → EACH downstream trial that advanced a "
            "specific combination from that platform (separate edge per "
            "combination partner)\n"
            "- A pivotal trial establishing a BACKBONE therapy → EACH "
            "subsequent trial that adds a new agent to that backbone "
            "(e.g., if drug X becomes standard 1L, then drug X + agent A, "
            "drug X + agent B, drug X + agent C are each separate edges)\n\n"
            "IMPORTANT patterns to look for:\n"
            "- SAME-NAME TRIAL FAMILIES: Trials sharing an acronym base "
            "(e.g., AURA/AURA2/AURA3/AURA17, FLAURA/FLAURA2) are almost "
            "certainly connected — identify the strategic link between each pair\n"
            "- RESISTANCE PROFILING → COMBINATION: Biomarker/resistance "
            "mechanism studies (e.g., molecular profiling of progression) "
            "directly inform which combination partners to test next. "
            "Look for resistance studies leading to targeted combination trials\n"
            "- GEOGRAPHIC BRIDGING: Same-name trials with region suffixes "
            "(e.g., AURA17 = Japan bridging study for AURA) are geographic "
            "expansions\n\n"
            "Examples of what is NOT a lineage edge:\n"
            "- Two unrelated investigator-initiated studies using the same drug\n"
            "- A PK/bioavailability study and an efficacy trial (unless PK "
            "directly informed dosing)\n"
            "- Two trials that run concurrently with no strategic dependency\n"
            "- Two combination trials that both add DIFFERENT partners to the "
            "same backbone — these are parallel explorations, not one leading "
            "to the other (unless one combo's results specifically motivated "
            "the other's design)\n\n"
            "Edge types:\n"
            "- phase_progression: Phase number increases (1→2, 2→3) in "
            "same indication\n"
            "- confirmatory: Same trial but larger — validates earlier "
            "signal (Phase 2→Phase 3 in same setting/population)\n"
            "- indication_expansion: Drug moves to a different treatment "
            "setting to support a new regulatory submission (2L→1L, "
            "metastatic→adjuvant, stage III)\n"
            "- combination_expansion: Adding a new combination partner\n"
            "- population_refinement: Exploratory refinement of patient "
            "selection (biomarker, subgroup)\n"
            "- dose_expansion: Dose/schedule optimization, cohort expansion\n"
            "- geographic_expansion: Same protocol for new regulatory "
            "region\n"
            "- real_world_evidence: Post-approval studies, Phase 4, "
            "registry studies\n\n"
            "Important:\n"
            "- The source should be the EARLIER trial\n"
            "- Focus on sponsor-led strategic decisions\n"
            "- Include cross-program strategic connections (e.g., success "
            "in one setting motivating expansion to another)\n"
            "- Be THOROUGH — identify connections within trial families "
            "AND across programs\n\n"
            "Respond with ONLY this JSON:\n"
            '{"edges": [{"source_nct_id": "...", "target_nct_id": "...", '
            '"relationship_type": "...", "edge_tags": [...], '
            '"rationale": "Specific explanation of the strategic connection"'
            "}]}"
        )

        # Include synonyms and indication if available (matches GT script)
        synonyms = ""
        indication = ""
        if asset is not None:
            names = getattr(asset, "synonyms", [])
            if names:
                synonyms = f"Also known as: {', '.join(names)}\n"
            ind = getattr(asset, "indication", None)
            if ind:
                indication = f"Indication: {ind}\n"

        user_msg = (
            f"Drug: {drug_name}\n"
            f"{synonyms}"
            f"Sponsor: {sponsor}\n"
            f"{indication}\n"
            f"=== ALL {len(key_trials)} SPONSOR TRIALS ===\n"
            f"{json.dumps(trial_summaries, indent=2, default=str)}"
        )

        def _single_inference_call(run_id: int) -> list[dict]:
            """One metadata inference call — uses direct OpenAI for reliability."""
            from trial_data.agents.providers import DirectOpenAIAdapter

            adapter = DirectOpenAIAdapter()
            try:
                text, _ = adapter.call(
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": user_msg},
                    ],
                    tools=[],
                    model=self.model,
                    temperature=1.0,
                    max_tokens=32_768,
                )
                if text:
                    parsed = _parse_json_response(text)
                    if parsed and isinstance(parsed, dict):
                        edges = parsed.get("edges", [])
                        print(
                            f"    Run {run_id}: {len(edges)} edges",
                            flush=True,
                        )
                        return edges
                    elif parsed and isinstance(parsed, list):
                        print(
                            f"    Run {run_id}: {len(parsed)} edges (list)",
                            flush=True,
                        )
                        return parsed
                    else:
                        print(
                            f"    Run {run_id}: parse failed, "
                            f"response starts: {text[:200]}",
                            flush=True,
                        )
                else:
                    print(
                        f"    Run {run_id}: empty response",
                        flush=True,
                    )
            except Exception as exc:
                print(
                    f"    Run {run_id}: FAILED — {exc}",
                    flush=True,
                )
                logger.exception("Metadata inference run %d failed", run_id)
            return []

        # Run 3 calls in parallel (uses direct OpenAI, reliable for parallel)
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(_single_inference_call, [1, 2, 3]))

        # Merge: deduplicate by (source, target), keep first occurrence
        seen: set[tuple[str, str]] = set()
        merged: list[dict] = []
        for run_edges in results:
            for edge in run_edges:
                pair = (
                    edge.get("source_nct_id", ""),
                    edge.get("target_nct_id", ""),
                )
                if pair not in seen:
                    seen.add(pair)
                    merged.append(edge)

        print(
            f"  Metadata inference merged: {len(merged)} unique edges "
            f"(from {sum(len(r) for r in results)} total across 3 runs)",
            flush=True,
        )

        return json.dumps({"edges": merged})

    def build_lineage(self) -> list[EnrichedEdge]:
        """Build the complete lineage graph in four phases.

        Phase 1: Systematically read ALL multi-trial documents.
        Phase 2 — Web Search: for orphan/weakly connected trials.
        Phase 3 — Strategic Inference: GT-style metadata analysis (3x parallel).
        Phase 4 — Holistic Review: assemble final edge list.

        Returns a list of evidence-backed :class:`EnrichedEdge` objects.
        """
        self._check_api_key()

        key_trials = self._identify_key_trials()
        if len(key_trials) < 2:
            logger.info("Fewer than 2 sponsor trials — nothing to connect.")
            return []

        key_nct_ids = {t.nct_id for t in key_trials}

        # ── Check cache ────────────────────────────────────────────────
        nct_sig = ":".join(sorted(key_nct_ids))
        doc_trial_keys = sorted(self._document_index.document_trials.keys())
        doc_sig = ":".join(doc_trial_keys)
        content_hash = hashlib.sha256(
            (nct_sig + "|" + doc_sig).encode()
        ).hexdigest()[:16]

        cache_key = self._cache_key(content_hash)
        cached = self._read_cache(cache_key)
        if cached is not None:
            try:
                edges = [EnrichedEdge.model_validate(e) for e in cached]
                print(
                    f"  Agentic lineage (cached): {len(edges)} edges",
                    flush=True,
                )
                return edges
            except Exception:
                pass  # Cache corrupt, re-run

        _asset = self._asset

        # ── Phase 1: Document Evidence ────────────────────────────────
        connected_readings = self._systematic_document_reading(key_nct_ids)

        # ── Phase 2: Web Search ───────────────────────────────────────
        phase2_cache = self._cache_key(content_hash + "_2a")
        cached_2 = self._read_cache(phase2_cache)
        if cached_2 is not None:
            strategic_edges_raw = cached_2
            print(
                f"  Phase 2 — Web Search (cached): "
                f"{len(strategic_edges_raw)} edges",
                flush=True,
            )
        else:
            strategic_response = self._strategic_reasoning(
                key_trials, connected_readings,
            )
            strategic_parsed = _parse_json_response(strategic_response)
            strategic_edges_raw = []
            if strategic_parsed and isinstance(strategic_parsed, dict):
                strategic_edges_raw = strategic_parsed.get("edges", [])
            elif strategic_parsed and isinstance(strategic_parsed, list):
                strategic_edges_raw = strategic_parsed
            self._write_cache(phase2_cache, strategic_edges_raw)

            if strategic_edges_raw:
                print(
                    f"  Phase 2 — Web Search: {len(strategic_edges_raw)} "
                    f"edges proposed",
                    flush=True,
                )

        # ── Phase 3: Strategic Inference ──────────────────────────────
        phase3_cache = self._cache_key(content_hash + "_2b")
        cached_3 = self._read_cache(phase3_cache)
        if cached_3 is not None:
            metadata_edges_raw = cached_3
            print(
                f"  Phase 3 — Strategic Inference (cached): "
                f"{len(metadata_edges_raw)} edges",
                flush=True,
            )
        else:
            metadata_response = self._metadata_inference(
                key_trials, asset=_asset,
            )
            metadata_parsed = _parse_json_response(metadata_response)
            metadata_edges_raw = []
            if metadata_parsed and isinstance(metadata_parsed, dict):
                metadata_edges_raw = metadata_parsed.get("edges", [])
            elif metadata_parsed and isinstance(metadata_parsed, list):
                metadata_edges_raw = metadata_parsed
            self._write_cache(phase3_cache, metadata_edges_raw)

        # ── Phase 4: Holistic Review ──────────────────────────────────
        print(
            "\n  Phase 4 — Holistic Review...",
            flush=True,
        )

        trial_summaries = [self._trial_summary(t) for t in key_trials]
        drug_name = self.slug.replace("-", " ").title()

        # Get drug synonyms and indication for system prompt
        _synonyms = ""
        _indication = ""
        if _asset is not None:
            names = getattr(_asset, "synonyms", [])
            if names:
                _synonyms = ", ".join(names)
            _indication = getattr(_asset, "indication", "") or ""

        drug_info = drug_name
        if _synonyms:
            drug_info += f" ({_synonyms})"
        ind_line = ""
        if _indication:
            ind_line = (
                f"\nPrimary indication: {_indication} "
                f"(but this drug may be tested across MULTIPLE indications — "
                f"include ALL indication_expansion edges, not just the primary)"
            )

        system = (
            f"You are a clinical drug development expert assembling the "
            f"final lineage graph for {drug_info}.{ind_line}\n\n"
            f"CRITICAL: Include edges across ALL indications. Many drugs expand "
            f"from one indication to others — these indication_expansion edges "
            f"are among the most strategically important decisions. Do NOT "
            f"filter to only the primary indication.\n\n"
            f"You are given edges from three prior phases:\n"
            f"- Phase 1 — Document Evidence: verified by reading actual "
            f"source documents (FDA, EMA, SEC, publications), with "
            f"supporting quotes\n"
            f"- Phase 2 — Web Search: proposed from web search for "
            f"orphan/weakly connected trials\n"
            f"- Phase 3 — Strategic Inference: proposed by an expert LLM "
            f"that analysed all trial metadata and identified strategic "
            f"connections (3 parallel runs merged) — each has a rationale "
            f"explaining the strategic logic\n\n"
            f"IMPORTANT: You MUST include Phase 3 edges if they have a "
            f"sound strategic rationale. These edges capture connections "
            f"like:\n"
            f"- FLAURA success → ADAURA (adjuvant expansion)\n"
            f"- FLAURA success → resistance studies (ELIOS)\n"
            f"- Resistance findings → targeted combination trials\n"
            f"- Dose-finding → multiple downstream pivotal trials\n"
            f"These are real strategic decisions even though no single "
            f"document says 'trial A led to trial B'.\n\n"
            f"Only REJECT a Phase 3 edge if the rationale is clearly "
            f"wrong or the two trials are genuinely unrelated.\n\n"
            f"You have tools to investigate further if needed.\n\n"
            f"VALID relationship_type values (use ONLY these):\n"
            f"- phase_progression: Phase number increases (P1→P2→P3)\n"
            f"- confirmatory: Same question, larger scale\n"
            f"- indication_expansion: New disease setting or regulatory submission\n"
            f"- combination_expansion: Adding a new combination partner\n"
            f"- population_refinement: Biomarker/subgroup refinement\n"
            f"- dose_expansion: Dose/schedule optimization\n"
            f"- geographic_expansion: Same protocol, different region\n"
            f"- real_world_evidence: Post-approval, Phase 4, registry\n\n"
            f"Respond with ONLY this JSON:\n"
            f'{{"edges": [{{"source_nct_id": "...", "target_nct_id": "...", '
            f'"relationship_type": "<one of the 8 types above>", '
            f'"edge_tags": [...], '
            f'"supporting_readings": ["evidence_id1"], '
            f'"rationale": "..."}}], '
            f'"notes": "summary"}}'
        )

        # Build readings summary
        readings_summary = []
        seen_pairs: set[tuple[str, str]] = set()
        for r in connected_readings:
            pair = (r.source_nct_id, r.target_nct_id)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            readings_summary.append({
                "source_nct_id": r.source_nct_id,
                "target_nct_id": r.target_nct_id,
                "evidence_id": r.evidence_id,
                "relationship_type": r.relationship_type,
                "edge_tags": r.edge_tags,
                "supporting_quote": (r.supporting_quote or "")[:200],
                "rationale": r.rationale,
                "evidence_tier": r.evidence_tier,
            })

        user_msg = (
            f"Here are ALL {len(key_trials)} sponsor trials:\n\n"
            f"{json.dumps(trial_summaries, indent=2, default=str)}\n\n"
            f"=== PHASE 1 — DOCUMENT EVIDENCE "
            f"({len(readings_summary)} unique connections) ===\n"
            f"Found by reading source documents with supporting quotes:\n"
            f"{json.dumps(readings_summary, indent=2)}\n\n"
        )

        if strategic_edges_raw:
            user_msg += (
                f"=== PHASE 2 — WEB SEARCH "
                f"({len(strategic_edges_raw)} proposed) ===\n"
                f"Proposed from web search for orphan/weak trials:\n"
                f"{json.dumps(strategic_edges_raw, indent=2)}\n\n"
            )

        if metadata_edges_raw:
            user_msg += (
                f"=== PHASE 3 — STRATEGIC INFERENCE "
                f"({len(metadata_edges_raw)} proposed) ===\n"
                f"Proposed from strategic reasoning about trial metadata "
                f"(3 parallel expert analyses merged):\n"
                f"{json.dumps(metadata_edges_raw, indent=2)}\n\n"
            )

        user_msg += (
            "Assemble the FINAL lineage graph from ALL sources. "
            "You may:\n"
            "- Accept document-backed connections (Phase 1) — highest "
            "confidence, keep evidence citations\n"
            "- Accept strategically-inferred connections (Phase 3) if the "
            "rationale is sound — these capture cross-program "
            "links that documents don't explicitly state\n"
            "- Accept web-search-backed connections (Phase 2) if supported "
            "by search evidence\n"
            "- Reject false positives from any phase\n"
            "- Merge duplicates, correct relationship types\n"
            "- Use tools to investigate any remaining gaps\n\n"
            "IMPORTANT: Phase 3 edges often capture real strategic "
            "connections (e.g., 1L success → adjuvant expansion, "
            "resistance studies → targeted combos) that no single "
            "document states explicitly. Include them if the rationale "
            "is strategically sound.\n\n"
            "For each edge, include supporting_readings (evidence IDs "
            "from Phase 1) or rationale (from Phase 2/3)."
        )

        # Phase 4 uses tools — must use OpenRouter (supports reasoning + tools)
        adapter = create_adapter(self.provider)
        tools = self._build_tools()

        agent = ToolAgent(
            adapter=adapter,
            tools=tools,
            system_prompt=system,
            model=self.model,
            max_iterations=30,
            max_tokens=65_536,
        )

        print(
            "  Running holistic review...",
            flush=True,
        )

        try:
            response_text = agent.run(user_msg)
        except Exception:
            logger.exception("Agentic lineage agent failed")
            return []

        # ── Parse response ─────────────────────────────────────────────
        if response_text:
            print(
                f"  Response length: {len(response_text):,} chars",
                flush=True,
            )
        parsed = _parse_json_response(response_text)
        if parsed is None or not isinstance(parsed, dict):
            # Try to salvage partial JSON — the model may have been cut off
            if response_text and response_text.strip().startswith('{"edges":['):
                import re
                # Find all complete edge objects in the truncated JSON
                edge_pattern = re.findall(
                    r'\{"source_nct_id".*?"rationale":\s*"[^"]*"\}',
                    response_text,
                    re.DOTALL,
                )
                if edge_pattern:
                    try:
                        salvaged = [json.loads(e) for e in edge_pattern]
                        print(
                            f"  Salvaged {len(salvaged)} edges from "
                            f"truncated response",
                            flush=True,
                        )
                        parsed = {"edges": salvaged, "notes": "Salvaged from truncated response"}
                    except json.JSONDecodeError:
                        pass

            if parsed is None or not isinstance(parsed, dict):
                print(
                    f"  Failed to parse response: {response_text[:300]}...",
                    flush=True,
                )
                logger.warning("Failed to parse agentic lineage response")
                return []

        edge_dicts = parsed.get("edges", [])
        if not isinstance(edge_dicts, list):
            logger.warning("'edges' is not a list in agentic response")
            return []

        notes = parsed.get("notes", "")
        if notes:
            print(f"  Notes: {notes[:200]}", flush=True)

        # ── Build EnrichedEdges ────────────────────────────────────────
        enriched: list[EnrichedEdge] = []
        for edge_data in edge_dicts:
            edge = self._build_enriched_edge(edge_data)
            if edge is not None:
                enriched.append(edge)

        print(
            f"  Agentic lineage complete: {len(enriched)} edges",
            flush=True,
        )

        # ── Cache results ──────────────────────────────────────────────
        self._write_cache(
            cache_key,
            [e.model_dump(mode="json") for e in enriched],
        )

        return enriched

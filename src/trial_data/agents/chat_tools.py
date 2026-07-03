"""Chat-specific tools for the interactive chat agent.

Builds the complete tool set: shared trial tools + evidence browsing
+ document reading + lineage queries.
"""

from __future__ import annotations

from typing import Any

from trial_data.agents.tool_agent import Tool, ToolParam
from trial_data.agents.tools import build_trial_tools
from trial_data.models.trial import TrialNormalized
from trial_data.storage.events import EventStorage
from trial_data.storage.evidence import EvidenceStorage


def _get_evidence(
    evidence_storage: EvidenceStorage,
    slug: str,
    evidence_type: str | None = None,
    nct_id: str | None = None,
    limit: int = 10,
) -> dict:
    """List/filter evidence items. Returns summaries (not full text)."""
    items = evidence_storage.list_all(slug)

    if evidence_type:
        items = [i for i in items if i.evidence_type.value == evidence_type]

    if nct_id:
        nct_lower = nct_id.lower()
        filtered = []
        for item in items:
            # Check title and content for NCT ID mention
            searchable = " ".join([
                item.title or "",
                item.abstract or "",
                # Don't load full content_text here — too expensive
            ]).lower()
            if nct_lower in searchable:
                filtered.append(item)
        items = filtered

    # Sort by date (newest first) if available
    items.sort(
        key=lambda i: str(i.provenance.fetched_at) if i.provenance else "",
        reverse=True,
    )
    items = items[:limit]

    return {
        "count": len(items),
        "evidence": [
            {
                "id": item.id,
                "evidence_type": item.evidence_type.value,
                "title": item.title,
                "url": item.url,
            }
            for item in items
        ],
    }


def _read_document(
    evidence_storage: EvidenceStorage,
    slug: str,
    evidence_id: str,
    max_chars: int = 50_000,
) -> dict:
    """Load full text of a specific evidence item."""
    try:
        item = evidence_storage.load(slug, evidence_id)
    except FileNotFoundError:
        return {"error": f"Evidence item {evidence_id} not found"}

    text = item.content_text or item.abstract or ""
    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = True

    result: dict[str, Any] = {
        "evidence_id": item.id,
        "title": item.title,
        "evidence_type": item.evidence_type.value,
        "url": item.url,
        "text": text,
    }
    if truncated:
        result["truncated"] = True
        result["truncated_at"] = max_chars
    return result


def _get_lineage(
    event_storage: EventStorage,
    slug: str,
    nct_id: str | None = None,
) -> dict:
    """Get lineage edges from the asset graph."""
    graph = event_storage.load_graph(slug)
    if graph is None:
        return {"error": "No lineage graph built yet. Run 'build-lineage' first."}

    edges = graph.edges
    if nct_id:
        edges = [
            e for e in edges
            if e.source_id == nct_id or e.target_id == nct_id
        ]

    return {
        "nct_id": nct_id,
        "total_edges": len(graph.edges),
        "filtered_edges": len(edges),
        "edges": [
            {
                "source_id": e.source_id,
                "target_id": e.target_id,
                "edge_type": e.edge_type,
                "confidence": e.confidence,
                "metadata": e.metadata,
            }
            for e in edges
        ],
    }


def build_chat_tools(
    slug: str,
    trials: dict[str, TrialNormalized],
    evidence_storage: EvidenceStorage,
    event_storage: EventStorage,
    search_backend: Any | None = None,
) -> list[Tool]:
    """Build complete tool set for the chat agent."""
    # Start with shared trial tools
    tools = build_trial_tools(trials, search_backend)

    # Add evidence browsing
    tools.append(Tool(
        name="get_evidence",
        description=(
            "List evidence items (publications, SEC filings, FDA docs, etc.) "
            "for this drug program. Optionally filter by type or trial NCT ID."
        ),
        parameters=[
            ToolParam(
                name="evidence_type", type="string",
                description=(
                    "Filter by evidence type: publication, sec_filing, fda_approval, "
                    "fda_document, fda_label, drug_label, ema_document, patent, "
                    "press_release, news_article, compound_data, conference_abstract"
                ),
                required=False,
            ),
            ToolParam(
                name="nct_id", type="string",
                description="Filter to evidence mentioning this NCT ID",
                required=False,
            ),
            ToolParam(
                name="limit", type="integer",
                description="Max results to return (default 10)",
                required=False,
            ),
        ],
        handler=lambda evidence_type=None, nct_id=None, limit=10: _get_evidence(
            evidence_storage, slug, evidence_type, nct_id, int(limit),
        ),
    ))

    # Add document reading
    tools.append(Tool(
        name="read_document",
        description=(
            "Read the full text of a specific evidence document by its ID. "
            "Use get_evidence first to find document IDs."
        ),
        parameters=[
            ToolParam(
                name="evidence_id", type="string",
                description="The evidence item ID to read",
            ),
        ],
        handler=lambda evidence_id: _read_document(
            evidence_storage, slug, evidence_id,
        ),
    ))

    # Add lineage graph queries
    tools.append(Tool(
        name="get_lineage",
        description=(
            "Get lineage edges showing strategic relationships between trials. "
            "Optionally filter to edges involving a specific trial."
        ),
        parameters=[
            ToolParam(
                name="nct_id", type="string",
                description="Filter to edges involving this NCT ID (optional)",
                required=False,
            ),
        ],
        handler=lambda nct_id=None: _get_lineage(event_storage, slug, nct_id),
    ))

    return tools


# ── Multi-drug tools ──────────────────────────────────────────────────


def _search_trials_multi(
    drugs: list[tuple[str, dict[str, TrialNormalized]]],
    query: str,
    drug_slug: str | None = None,
) -> dict:
    """Search trials across multiple drugs."""
    query_lower = query.lower()
    matches = []
    for slug, trials in drugs:
        if drug_slug and slug != drug_slug.lower():
            continue
        for trial in trials.values():
            searchable = " ".join([
                trial.brief_title or "",
                trial.official_title or "",
                " ".join(trial.conditions) if trial.conditions else "",
                " ".join(i.name for i in trial.interventions) if trial.interventions else "",
                trial.acronym or "",
            ]).lower()
            if query_lower in searchable:
                matches.append({
                    "drug": slug,
                    "nct_id": trial.nct_id,
                    "title": trial.brief_title,
                    "acronym": trial.acronym,
                    "phases": [p.value for p in trial.phases] if trial.phases else [],
                })
    return {"query": query, "drug_filter": drug_slug, "matches": matches[:20]}


def _get_trial_multi(
    drugs: list[tuple[str, dict[str, TrialNormalized]]],
    nct_id: str,
) -> dict:
    """Look up a trial across all loaded drugs."""
    from trial_data.agents.tools import trial_summary

    for slug, trials in drugs:
        trial = trials.get(nct_id)
        if trial is not None:
            result = trial_summary(trial)
            result["drug"] = slug
            return result
    return {"error": f"Trial {nct_id} not found in any loaded drug dataset"}


def _get_evidence_multi(
    evidence_storage: EvidenceStorage,
    slugs: list[str],
    evidence_type: str | None = None,
    nct_id: str | None = None,
    drug_slug: str | None = None,
    limit: int = 10,
) -> dict:
    """List evidence items across multiple drugs."""
    target_slugs = [drug_slug] if drug_slug else slugs
    all_items = []
    for s in target_slugs:
        items = evidence_storage.list_all(s)
        for item in items:
            item._drug_slug = s  # type: ignore[attr-defined]
        all_items.extend(items)

    if evidence_type:
        all_items = [i for i in all_items if i.evidence_type.value == evidence_type]

    if nct_id:
        nct_lower = nct_id.lower()
        filtered = []
        for item in all_items:
            searchable = " ".join([item.title or "", item.abstract or ""]).lower()
            if nct_lower in searchable:
                filtered.append(item)
        all_items = filtered

    all_items.sort(
        key=lambda i: str(i.provenance.fetched_at) if i.provenance else "",
        reverse=True,
    )
    all_items = all_items[:limit]

    return {
        "count": len(all_items),
        "evidence": [
            {
                "drug": getattr(item, "_drug_slug", "unknown"),
                "id": item.id,
                "evidence_type": item.evidence_type.value,
                "title": item.title,
                "url": item.url,
            }
            for item in all_items
        ],
    }


def _get_lineage_multi(
    event_storage: EventStorage,
    slugs: list[str],
    nct_id: str | None = None,
    drug_slug: str | None = None,
) -> dict:
    """Get lineage edges across multiple drugs."""
    target_slugs = [drug_slug] if drug_slug else slugs
    all_edges = []
    for s in target_slugs:
        graph = event_storage.load_graph(s)
        if graph is None:
            continue
        edges = graph.edges
        if nct_id:
            edges = [e for e in edges if e.source_id == nct_id or e.target_id == nct_id]
        for e in edges:
            all_edges.append({
                "drug": s,
                "source_id": e.source_id,
                "target_id": e.target_id,
                "edge_type": e.edge_type,
                "confidence": e.confidence,
                "metadata": e.metadata,
            })
    return {
        "nct_id": nct_id,
        "drug_filter": drug_slug,
        "total_edges": len(all_edges),
        "edges": all_edges,
    }


def build_multi_drug_chat_tools(
    drugs: list[tuple[str, dict[str, TrialNormalized]]],
    evidence_storage: EvidenceStorage,
    event_storage: EventStorage,
    search_backend: Any | None = None,
) -> list[Tool]:
    """Build tool set for multi-drug comparative chat agent."""
    slugs = [s for s, _ in drugs]
    slug_names = ", ".join(slugs)

    nct_param = ToolParam(
        name="nct_id", type="string",
        description="ClinicalTrials.gov NCT identifier",
    )
    drug_param = ToolParam(
        name="drug_slug", type="string",
        description=f"Filter to a specific drug ({slug_names}). Optional — omit to search all.",
        required=False,
    )

    tools: list[Tool] = [
        Tool(
            name="get_trial",
            description="Get summary of a clinical trial by NCT ID (searches all loaded drugs).",
            parameters=[nct_param],
            handler=lambda nct_id: _get_trial_multi(drugs, nct_id),
        ),
        Tool(
            name="get_trial_arms",
            description="Get arm and intervention details for a trial.",
            parameters=[nct_param],
            handler=lambda nct_id: _get_trial_arms_multi(drugs, nct_id),
        ),
        Tool(
            name="search_trials",
            description=(
                f"Search trials across all loaded drugs ({slug_names}) by keyword."
                " Optionally filter to one drug."
            ),
            parameters=[
                ToolParam(
                    name="query", type="string",
                    description="Search query (title, condition, drug, acronym)",
                ),
                drug_param,
            ],
            handler=lambda query, drug_slug=None: _search_trials_multi(drugs, query, drug_slug),
        ),
        Tool(
            name="get_evidence",
            description=(
                f"List evidence items across drugs ({slug_names})."
                " Filter by type, NCT ID, or drug."
            ),
            parameters=[
                ToolParam(
                    name="evidence_type", type="string",
                    description=(
                        "Filter by evidence type: publication, sec_filing, fda_approval, "
                        "fda_document, fda_label, drug_label, ema_document, patent, "
                        "press_release, news_article, compound_data, conference_abstract"
                    ),
                    required=False,
                ),
                ToolParam(
                    name="nct_id", type="string",
                    description="Filter to evidence mentioning this NCT ID",
                    required=False,
                ),
                drug_param,
                ToolParam(
                    name="limit", type="integer",
                    description="Max results to return (default 10)",
                    required=False,
                ),
            ],
            handler=lambda evidence_type=None, nct_id=None, drug_slug=None, limit=10: (
                _get_evidence_multi(
                    evidence_storage, slugs, evidence_type, nct_id, drug_slug, int(limit),
                )
            ),
        ),
        Tool(
            name="read_document",
            description="Read the full text of a specific evidence document by its ID.",
            parameters=[
                ToolParam(
                    name="evidence_id", type="string",
                    description="The evidence item ID to read",
                ),
                drug_param,
            ],
            handler=lambda evidence_id, drug_slug=None: _read_document_multi(
                evidence_storage, slugs, evidence_id, drug_slug,
            ),
        ),
        Tool(
            name="get_lineage",
            description=f"Get lineage edges across drugs ({slug_names}). Filter by trial or drug.",
            parameters=[
                ToolParam(
                    name="nct_id", type="string",
                    description="Filter to edges involving this NCT ID (optional)",
                    required=False,
                ),
                drug_param,
            ],
            handler=lambda nct_id=None, drug_slug=None: _get_lineage_multi(
                event_storage, slugs, nct_id, drug_slug,
            ),
        ),
    ]

    if search_backend is not None:
        from trial_data.agents.tools import web_search
        tools.append(Tool(
            name="web_search",
            description="Search the web for publications or regulatory docs.",
            parameters=[ToolParam(
                name="query", type="string",
                description="Web search query",
            )],
            handler=lambda query: web_search(search_backend, query),
        ))

    return tools


def _get_trial_arms_multi(
    drugs: list[tuple[str, dict[str, TrialNormalized]]],
    nct_id: str,
) -> dict:
    """Get arm/intervention details across all loaded drugs."""
    for slug, trials in drugs:
        trial = trials.get(nct_id)
        if trial is not None:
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
            return {"drug": slug, "nct_id": nct_id, "arms": arms, "interventions": interventions}
    return {"error": f"Trial {nct_id} not found in any loaded drug dataset"}


def _read_document_multi(
    evidence_storage: EvidenceStorage,
    slugs: list[str],
    evidence_id: str,
    drug_slug: str | None = None,
    max_chars: int = 50_000,
) -> dict:
    """Read a document, searching across all drugs if needed."""
    target_slugs = [drug_slug] if drug_slug else slugs
    for s in target_slugs:
        try:
            return _read_document(evidence_storage, s, evidence_id, max_chars)
        except FileNotFoundError:
            continue
    return {"error": f"Evidence item {evidence_id} not found"}

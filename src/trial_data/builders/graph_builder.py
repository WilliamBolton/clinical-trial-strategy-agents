"""Build a trial-centric AssetGraph combining trials, evidence, lineage, and events."""

from __future__ import annotations

import re
from collections import Counter

from trial_data.builders.document_index import TrialDocumentIndex
from trial_data.builders.trial_role import classify_trial_roles
from trial_data.models.asset import Asset
from trial_data.models.derived import (
    AssetGraph,
    AssetInfo,
    DocumentNode,
    GraphEdge,
    MilestoneNode,
    TrialEvent,
    TrialNode,
)
from trial_data.models.event import EventLog, EventType
from trial_data.models.evidence import (
    DrugLabelMetadata,
    EMAMetadata,
    EvidenceItem,
    EvidenceType,
    FDAMetadata,
    NewsMetadata,
    PublicationMetadata,
    SECMetadata,
)
from trial_data.models.extraction import TrialLineage
from trial_data.models.trial import TrialNormalized, TrialPhase

_NCT_RE = re.compile(r"NCT\d{8}")

# ---------------------------------------------------------------------------
# Phase helpers
# ---------------------------------------------------------------------------

PHASE_SHORT: dict[TrialPhase, str] = {
    TrialPhase.EARLY_PHASE_1: "EP1",
    TrialPhase.PHASE_1: "P1",
    TrialPhase.PHASE_1_2: "P1/2",
    TrialPhase.PHASE_2: "P2",
    TrialPhase.PHASE_2_3: "P2/3",
    TrialPhase.PHASE_3: "P3",
    TrialPhase.PHASE_4: "P4",
}

PHASE_VALUE: dict[TrialPhase, float] = {
    TrialPhase.EARLY_PHASE_1: 0.5,
    TrialPhase.PHASE_1: 1.0,
    TrialPhase.PHASE_1_2: 1.5,
    TrialPhase.PHASE_2: 2.0,
    TrialPhase.PHASE_2_3: 2.5,
    TrialPhase.PHASE_3: 3.0,
    TrialPhase.PHASE_4: 4.0,
}

_LIFECYCLE_TYPES = {
    EventType.TRIAL_REGISTERED,
    EventType.TRIAL_STARTED,
    EventType.TRIAL_PRIMARY_COMPLETED,
    EventType.TRIAL_COMPLETED,
    EventType.TRIAL_TERMINATED,
    EventType.TRIAL_SUSPENDED,
    EventType.FULL_RESULTS_POSTED,
}

_DRUG_INTERVENTION_TYPES = {"Drug", "Biological"}

_FDA_EVIDENCE_TYPES = {
    EvidenceType.FDA_APPROVAL,
    EvidenceType.FDA_LABEL,
    EvidenceType.FDA_DOCUMENT,
}


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------


class GraphBuilder:
    """Construct an :class:`AssetGraph` from trials, evidence, lineage and events."""

    def build_graph(
        self,
        trials: list[TrialNormalized],
        evidence: list[EvidenceItem],
        lineage: list[TrialLineage],
        event_log: EventLog,
        asset: Asset | None = None,
        document_index: TrialDocumentIndex | None = None,
    ) -> AssetGraph:
        """Build the full asset graph.

        Parameters
        ----------
        trials:
            Normalized trial records for the asset.
        evidence:
            Evidence items (publications, FDA docs, etc.).
        lineage:
            Inferred trial-to-trial lineage links.
        event_log:
            Event log with lifecycle and regulatory events.
        asset:
            Optional asset config for metadata.
        document_index:
            Optional pre-built document index for trial-document links.

        Returns
        -------
        AssetGraph
            The assembled trial-centric graph.
        """

        # Step 1 -- trial nodes
        trial_nodes: dict[str, TrialNode] = {}
        for trial in trials:
            trial_nodes[trial.nct_id] = _build_trial_node(trial, event_log)

        trial_node_ids = set(trial_nodes)

        # Step 2 -- milestone nodes
        milestone_nodes = _build_milestone_nodes(evidence)

        # Step 3 -- document nodes
        document_nodes = _build_document_nodes(evidence, document_index)

        # Step 4 -- edges
        edges = _build_edges(trials, evidence, lineage, trial_node_ids)

        # Step 5 -- document edges
        edges.extend(_build_document_edges(document_nodes, trial_node_ids))

        # Step 6 -- summary stats
        edge_counts = Counter(e.edge_type for e in edges)
        dates = [n.start_date for n in trial_nodes.values() if n.start_date]

        asset_info = None
        if asset:
            asset_info = AssetInfo(
                name=asset.name,
                slug=asset.slug,
                synonyms=asset.synonyms,
                sponsor_name=asset.sponsor.name,
                sponsor_ticker=asset.sponsor.ticker,
                indication=asset.indication,
                fda_application_number=asset.fda_application_number,
                ema_product_slug=asset.ema_product_slug,
                description=asset.description,
            )

        return AssetGraph(
            asset_slug=event_log.asset_slug,
            asset_info=asset_info,
            trial_nodes=trial_nodes,
            milestone_nodes=milestone_nodes,
            document_nodes=document_nodes,
            edges=edges,
            trial_count=len(trial_nodes),
            milestone_count=len(milestone_nodes),
            edge_counts=dict(edge_counts),
            date_range_start=min(dates) if dates else None,
            date_range_end=max(dates) if dates else None,
        )


# ---------------------------------------------------------------------------
# Trial node construction
# ---------------------------------------------------------------------------


def _build_trial_node(
    trial: TrialNormalized,
    event_log: EventLog,
) -> TrialNode:
    return TrialNode(
        nct_id=trial.nct_id,
        acronym=trial.acronym,
        phase=_get_phase_label(trial),
        phase_value=_get_phase_value(trial),
        title=trial.brief_title or trial.nct_id,
        status=trial.overall_status.value,
        lead_sponsor=trial.lead_sponsor,
        start_date=(trial.start_date.isoformat() if trial.start_date else None),
        completion_date=(trial.completion_date.isoformat() if trial.completion_date else None),
        enrollment=(trial.enrollment.count if trial.enrollment else None),
        primary_endpoint=(trial.primary_outcomes[0].measure if trial.primary_outcomes else None),
        arm_count=len(trial.arms) if trial.arms else None,
        conditions=trial.conditions,
        drugs=[i.name for i in trial.interventions if i.type in _DRUG_INTERVENTION_TYPES],
        countries=trial.location_countries,
        trial_roles=[r.value for r in classify_trial_roles(trial)],
        is_sponsor_trial=trial.is_sponsor_trial,
        events=_get_trial_events(trial, event_log),
    )


def _get_phase_label(trial: TrialNormalized) -> str:
    """Return the short phase label for a trial (e.g. ``"P3"``)."""
    if not trial.phases:
        return "?"
    # Use the highest phase when multiple phases are listed
    best: TrialPhase | None = None
    for phase in trial.phases:
        if phase in PHASE_SHORT:
            if best is None or PHASE_VALUE.get(phase, 0) > PHASE_VALUE.get(best, 0):
                best = phase
    if best is not None:
        return PHASE_SHORT[best]
    return "?"


def _get_phase_value(trial: TrialNormalized) -> float:
    """Return a numeric phase value for sorting/layout."""
    if not trial.phases:
        return 0.0
    return max(PHASE_VALUE.get(p, 0.0) for p in trial.phases)


def _get_trial_events(
    trial: TrialNormalized,
    event_log: EventLog,
) -> list[TrialEvent]:
    """Get lifecycle events for a trial from the event log."""
    trial_events = event_log.get_events_for_trial(trial.nct_id)
    result: list[TrialEvent] = []
    for event in sorted(trial_events, key=lambda e: e.event_date):
        if event.event_type in _LIFECYCLE_TYPES:
            result.append(
                TrialEvent(
                    event_type=event.event_type.value,
                    date=event.event_date.isoformat(),
                    title=event.title,
                    description=event.description,
                )
            )
    return result


# ---------------------------------------------------------------------------
# Milestone node construction
# ---------------------------------------------------------------------------

_MILESTONE_TYPE_MAP: dict[EvidenceType, str] = {
    EvidenceType.FDA_APPROVAL: "fda_approval",
    EvidenceType.FDA_LABEL: "fda_label",
    EvidenceType.DRUG_LABEL: "fda_label",
    EvidenceType.FDA_DOCUMENT: "fda_document",
    EvidenceType.EMA_DOCUMENT: "ema_authorization",
    EvidenceType.PUBLICATION: "publication",
}


def _build_milestone_nodes(
    evidence: list[EvidenceItem],
) -> dict[str, MilestoneNode]:
    nodes: dict[str, MilestoneNode] = {}
    for item in evidence:
        node_type = _MILESTONE_TYPE_MAP.get(item.evidence_type)
        if node_type is None:
            continue

        # Publications: only include if they have linked NCT IDs
        if item.evidence_type == EvidenceType.PUBLICATION and not _get_linked_nct_ids(item):
            continue

        nodes[item.id] = MilestoneNode(
            id=item.id,
            node_type=node_type,
            title=item.title,
            date=_extract_evidence_date(item),
            url=item.url,
            metadata=_extract_milestone_metadata(item),
        )
    return nodes


def _extract_evidence_date(
    item: EvidenceItem,
) -> str | None:
    """Extract the most relevant date from evidence metadata."""
    meta = item.metadata
    if isinstance(meta, FDAMetadata) and meta.approval_date:
        return str(meta.approval_date)[:10]
    if isinstance(meta, EMAMetadata) and meta.authorization_date:
        return str(meta.authorization_date)[:10]
    if isinstance(meta, DrugLabelMetadata) and meta.effective_date:
        return str(meta.effective_date)[:10]
    if isinstance(meta, PublicationMetadata):
        if meta.publication_date:
            return meta.publication_date.date().isoformat()
    if isinstance(meta, NewsMetadata) and meta.seendate:
        return meta.seendate.date().isoformat()
    return None


def _extract_milestone_metadata(
    item: EvidenceItem,
) -> dict[str, str]:
    """Extract key metadata fields as a flat string dict."""
    meta = item.metadata
    result: dict[str, str] = {}

    if isinstance(meta, FDAMetadata):
        if meta.application_number:
            result["application_number"] = meta.application_number
        if meta.submission_type:
            result["submission_type"] = meta.submission_type
        if meta.review_priority:
            result["review_priority"] = meta.review_priority

    elif isinstance(meta, EMAMetadata):
        if meta.product_number:
            result["product_number"] = meta.product_number
        if meta.active_substance:
            result["active_substance"] = meta.active_substance
        if meta.therapeutic_area:
            result["therapeutic_area"] = meta.therapeutic_area

    elif isinstance(meta, DrugLabelMetadata):
        if meta.set_id:
            result["set_id"] = meta.set_id
        if meta.labeler:
            result["labeler"] = meta.labeler
        if meta.dosage_form:
            result["dosage_form"] = meta.dosage_form

    elif isinstance(meta, PublicationMetadata):
        if meta.journal:
            result["journal"] = meta.journal
        if meta.doi:
            result["doi"] = meta.doi
        if meta.cited_by_count is not None:
            result["cited_by_count"] = str(meta.cited_by_count)

    return result


# ---------------------------------------------------------------------------
# Edge construction
# ---------------------------------------------------------------------------


def _build_edges(
    trials: list[TrialNormalized],
    evidence: list[EvidenceItem],
    lineage: list[TrialLineage],
    trial_node_ids: set[str],
) -> list[GraphEdge]:
    edges: list[GraphEdge] = []

    # --- strategic edges (from lineage) ---
    strategic_pairs: set[tuple[str, str]] = set()
    for link in lineage:
        pair = _ordered_pair(link.source_nct_id, link.target_nct_id)
        strategic_pairs.add(pair)
        metadata = {
            "evidence": ", ".join(link.connection_evidence),
        }
        if link.edge_tags:
            metadata["tags"] = ", ".join(link.edge_tags)

        # Use structured evidence if available, else fall back to strings
        if hasattr(link, "supporting_evidence_data") and link.supporting_evidence_data:
            supporting_evidence = link.supporting_evidence_data
        else:
            supporting_evidence = [
                {"summary": ev} for ev in link.connection_evidence
            ]

        # Use first evidence summary as rationale
        if supporting_evidence:
            rationale = supporting_evidence[0].get("summary", "")
        elif link.connection_evidence:
            rationale = link.connection_evidence[0]
        else:
            rationale = None

        # Read evidence_tier if present on the lineage object
        evidence_tier = getattr(link, "evidence_tier", None)

        edges.append(
            GraphEdge(
                source_id=link.source_nct_id,
                target_id=link.target_nct_id,
                edge_type=link.lineage_type.value,
                edge_category="strategic",
                confidence=link.confidence,
                evidence_tier=evidence_tier,
                edge_tags=list(link.edge_tags),
                supporting_evidence=supporting_evidence,
                rationale=rationale,
                inferred_by=link.inferred_by,
                metadata=metadata,
            )
        )

    # --- milestone edges (evidence -> trials) ---
    edges.extend(_build_milestone_edges(evidence, trial_node_ids))

    # --- indication expansion edges (milestone -> milestone) ---
    edges.extend(_build_indication_expansion_edges(evidence))

    return edges


def _build_milestone_edges(
    evidence: list[EvidenceItem],
    trial_node_ids: set[str],
) -> list[GraphEdge]:
    """Create edges between evidence milestones and trials."""
    edges: list[GraphEdge] = []
    for item in evidence:
        nct_ids = _get_linked_nct_ids(item)
        if not nct_ids:
            continue
        for nct_id in nct_ids:
            if nct_id not in trial_node_ids:
                continue
            if (
                item.evidence_type in _FDA_EVIDENCE_TYPES
                or item.evidence_type == EvidenceType.EMA_DOCUMENT
            ):
                edge_type = "regulatory_reference"
            else:
                edge_type = "publication_reference"
            edges.append(
                GraphEdge(
                    source_id=item.id,
                    target_id=nct_id,
                    edge_type=edge_type,
                    edge_category="milestone",
                )
            )
    return edges


# ---------------------------------------------------------------------------
# Document node + edge construction
# ---------------------------------------------------------------------------

_HIDDEN_EVIDENCE_TYPES: set[EvidenceType] = {
    EvidenceType.COMPOUND_DATA,
    EvidenceType.ADVERSE_EVENT_REPORT,
}

_DOC_NODE_TYPE_MAP: dict[EvidenceType, str] = {
    EvidenceType.FDA_DOCUMENT: "fda_review",
    EvidenceType.FDA_APPROVAL: "fda_approval",
    EvidenceType.FDA_LABEL: "fda_label",
    EvidenceType.EMA_DOCUMENT: "ema_epar",
    EvidenceType.SEC_FILING: "sec_filing",
    EvidenceType.PUBLICATION: "publication",
    EvidenceType.CONFERENCE_ABSTRACT: "conference",
    EvidenceType.PRESS_RELEASE: "press_release",
    EvidenceType.NEWS_ARTICLE: "news",
    EvidenceType.DRUG_LABEL: "drug_label",
    EvidenceType.PATENT: "patent",
}

_TIER_1_DOC_TYPES: set[EvidenceType] = {
    EvidenceType.FDA_DOCUMENT,
    EvidenceType.FDA_APPROVAL,
    EvidenceType.EMA_DOCUMENT,
    EvidenceType.SEC_FILING,
}

_TIER_2_DOC_TYPES: set[EvidenceType] = {
    EvidenceType.FDA_LABEL,
    EvidenceType.DRUG_LABEL,
}

_REGULATORY_DOC_TYPES: set[EvidenceType] = {
    EvidenceType.FDA_DOCUMENT,
    EvidenceType.FDA_APPROVAL,
    EvidenceType.FDA_LABEL,
    EvidenceType.EMA_DOCUMENT,
    EvidenceType.SEC_FILING,
}

_PUBLICATION_DOC_TYPES: set[EvidenceType] = {
    EvidenceType.PUBLICATION,
    EvidenceType.CONFERENCE_ABSTRACT,
}


def _doc_evidence_tier(
    evidence_type: EvidenceType,
) -> str:
    """Return the evidence tier string for a document."""
    if evidence_type in _TIER_1_DOC_TYPES:
        return "tier_1"
    if evidence_type in _TIER_2_DOC_TYPES:
        return "tier_2"
    return "tier_3"


def _normalize_date(raw: str) -> str | None:
    """Convert any date string to ISO format YYYY-MM-DD."""
    s = str(raw).strip()[:10]
    # Already ISO: 2024-09-25
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return s
    # YYYYMMDD: 20180423
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    # YYYY-MM: 2024-09
    if len(s) == 7 and s[4] == "-":
        return f"{s}-01"
    # YYYY: 2024
    if len(s) == 4 and s.isdigit():
        return f"{s}-06-01"
    # Try datetime parsing
    try:
        from datetime import datetime

        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y"):
            try:
                return datetime.strptime(s, fmt).date().isoformat()
            except ValueError:
                continue
    except Exception:
        pass
    return s if len(s) >= 10 else None


def _extract_doc_date(item: EvidenceItem) -> str | None:
    """Extract the most relevant date from evidence metadata."""
    meta = item.metadata

    # Handle Pydantic models
    if isinstance(meta, FDAMetadata) and meta.approval_date:
        return _normalize_date(meta.approval_date)
    if isinstance(meta, EMAMetadata) and meta.authorization_date:
        return _normalize_date(meta.authorization_date)
    if isinstance(meta, SECMetadata) and meta.filed_date:
        return str(meta.filed_date.date())
    if isinstance(meta, PublicationMetadata):
        if meta.publication_date:
            return str(meta.publication_date.date())
    if isinstance(meta, DrugLabelMetadata) and meta.effective_date:
        return _normalize_date(meta.effective_date)
    if isinstance(meta, NewsMetadata) and meta.seendate:
        return str(meta.seendate.date())

    # Handle plain dict metadata (loaded from JSON)
    if isinstance(meta, dict):
        for key in (
            "approval_date",
            "authorization_date",
            "filed_date",
            "publication_date",
            "effective_date",
            "grant_date",
            "document_date",
            "seendate",
        ):
            val = meta.get(key)
            if val:
                return _normalize_date(val)

        # publication_year fallback (OpenAlex)
        pub_year = meta.get("publication_year")
        if pub_year:
            return f"{pub_year}-01-01"

    # Try to extract date from title (e.g., "6-K (2025-09-17)")
    title = item.title or ""
    # ISO date pattern
    m = re.search(r"(\d{4}-\d{2}-\d{2})", title)
    if m:
        return m.group(1)
    # Year-month pattern like "2024" or "WCLC 2024"
    m = re.search(r"\b(20[12]\d)\b", title)
    if m:
        return f"{m.group(1)}-06-01"  # Approximate to mid-year

    # Do NOT fall back to provenance fetch date — that's not the
    # document date, it's when we scraped it
    return None


def _extract_doc_metadata(
    item: EvidenceItem,
) -> dict[str, str]:
    """Extract key metadata fields as a flat string dict."""
    meta = item.metadata
    result: dict[str, str] = {}

    if isinstance(meta, FDAMetadata):
        if meta.application_number:
            result["application_number"] = meta.application_number
        if meta.submission_type:
            result["submission_type"] = meta.submission_type
        if meta.review_priority:
            result["review_priority"] = meta.review_priority

    elif isinstance(meta, EMAMetadata):
        if meta.product_number:
            result["product_number"] = meta.product_number
        if meta.active_substance:
            result["active_substance"] = meta.active_substance
        if meta.therapeutic_area:
            result["therapeutic_area"] = meta.therapeutic_area

    elif isinstance(meta, SECMetadata):
        result["filing_type"] = str(meta.filing_type)
        result["accession_number"] = meta.accession_number
        result["company_name"] = meta.company_name

    elif isinstance(meta, DrugLabelMetadata):
        if meta.set_id:
            result["set_id"] = meta.set_id
        if meta.labeler:
            result["labeler"] = meta.labeler

    elif isinstance(meta, PublicationMetadata):
        if meta.journal:
            result["journal"] = meta.journal
        if meta.doi:
            result["doi"] = meta.doi
        if meta.cited_by_count is not None:
            result["cited_by_count"] = str(meta.cited_by_count)

    return result


def _build_document_nodes(
    evidence: list[EvidenceItem],
    document_index: TrialDocumentIndex | None = None,
) -> dict[str, DocumentNode]:
    """Build document nodes from evidence items.

    Skips hidden types (COMPOUND_DATA, ADVERSE_EVENT_REPORT).
    Uses *document_index* to populate ``mentioned_trials`` when available.
    """
    nodes: dict[str, DocumentNode] = {}

    # Pre-build lookup from document_index
    doc_trials: dict[str, list[str]] = {}
    if document_index is not None:
        doc_trials = document_index.document_trials

    for item in evidence:
        if item.evidence_type in _HIDDEN_EVIDENCE_TYPES:
            continue

        node_type = _DOC_NODE_TYPE_MAP.get(item.evidence_type, item.evidence_type.value)
        tier = _doc_evidence_tier(item.evidence_type)
        mentioned = doc_trials.get(item.id, [])

        nodes[item.id] = DocumentNode(
            id=item.id,
            node_type=node_type,
            title=item.title,
            date=_extract_doc_date(item),
            url=item.url,
            evidence_type=item.evidence_type.value,
            evidence_tier=tier,
            mentioned_trials=mentioned,
            has_text=bool(item.content_text),
            metadata=_extract_doc_metadata(item),
        )

    return nodes


def _build_document_edges(
    document_nodes: dict[str, DocumentNode],
    trial_node_ids: set[str],
) -> list[GraphEdge]:
    """Create edges between document nodes and the trials they mention."""
    edges: list[GraphEdge] = []
    for doc in document_nodes.values():
        if not doc.mentioned_trials:
            continue
        for nct_id in doc.mentioned_trials:
            if nct_id not in trial_node_ids:
                continue

            ev_type = EvidenceType(doc.evidence_type)
            if ev_type in _REGULATORY_DOC_TYPES:
                edge_type = "regulatory_reference"
            elif ev_type in _PUBLICATION_DOC_TYPES:
                edge_type = "publication_reference"
            else:
                edge_type = "document_reference"

            edges.append(
                GraphEdge(
                    source_id=doc.id,
                    target_id=nct_id,
                    edge_type=edge_type,
                    edge_category="document",
                    evidence_tier=doc.evidence_tier,
                )
            )
    return edges


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _get_linked_nct_ids(
    item: EvidenceItem,
) -> list[str]:
    """Extract linked NCT IDs from evidence metadata or text content.

    For publications, uses the structured ``linked_nct_ids`` field.
    For FDA/EMA/label evidence, scans abstract and content_text
    for NCT ID references so regulatory milestones can link to trials.
    """
    if isinstance(item.metadata, PublicationMetadata):
        return item.metadata.linked_nct_ids

    # For regulatory/label evidence, scan text for NCT ID mentions
    if item.evidence_type in (
        _FDA_EVIDENCE_TYPES | {EvidenceType.EMA_DOCUMENT, EvidenceType.DRUG_LABEL}
    ):
        found: list[str] = []
        seen: set[str] = set()
        for text in (item.abstract, item.content_text):
            if not text:
                continue
            for match in _NCT_RE.findall(text):
                if match not in seen:
                    seen.add(match)
                    found.append(match)
        return found

    return []


def _build_indication_expansion_edges(
    evidence: list[EvidenceItem],
) -> list[GraphEdge]:
    """Connect sequential regulatory milestones as indication_expansion edges.

    Groups FDA approvals by application number and EMA authorizations
    by product number. Within each group, sorts by date and connects
    sequential pairs — each earlier approval is the source, later is
    the target.
    """
    regulatory_types = {
        EvidenceType.FDA_APPROVAL,
        EvidenceType.EMA_DOCUMENT,
    }

    # Group by (regulatory_body, grouping_key)
    groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for item in evidence:
        if item.evidence_type not in regulatory_types:
            continue

        meta = item.metadata
        if isinstance(meta, FDAMetadata):
            body = "fda"
            group_key = meta.application_number or ""
            date_str = meta.approval_date
        elif isinstance(meta, EMAMetadata):
            body = "ema"
            group_key = meta.product_number or ""
            date_str = meta.authorization_date
        else:
            continue

        if not group_key or not date_str:
            continue

        groups.setdefault((body, group_key), []).append((date_str, item.id))

    edges: list[GraphEdge] = []
    for (body, group_key), items in groups.items():
        if len(items) < 2:
            continue
        # Sort by date string (ISO format sorts correctly)
        items.sort(key=lambda x: x[0])
        for i in range(len(items) - 1):
            edges.append(
                GraphEdge(
                    source_id=items[i][1],
                    target_id=items[i + 1][1],
                    edge_type="indication_expansion",
                    edge_category="milestone",
                    metadata={
                        "regulatory_body": body,
                        "group_key": group_key,
                    },
                )
            )

    return edges


def _ordered_pair(a: str, b: str) -> tuple[str, str]:
    """Return an ordered pair for consistent deduplication."""
    return (a, b) if a <= b else (b, a)

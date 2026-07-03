"""Shared tool implementations for trial data agents.

Extracted from lineage_agent.py so both LineageAgent and ChatAgent
can reuse the same trial lookup / search logic.
"""

from __future__ import annotations

from typing import Any

from trial_data.agents.tool_agent import Tool, ToolParam
from trial_data.models.trial import TrialNormalized


def trial_summary(
    trial: TrialNormalized,
    outcome_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Curated trial summary for LLM context (avoids token bloat).

    If outcome_data is provided (from TrialOutcomeSummary or dataset ingestion),
    it's included to give the LLM actual results context.
    """
    from trial_data.builders.trial_role import classify_trial_roles

    phases = [p.value for p in trial.phases] if trial.phases else []
    conditions = trial.conditions[:5] if trial.conditions else []
    drugs = [i.name for i in trial.interventions[:5]] if trial.interventions else []
    primary_outcomes = [
        o.measure[:120] for o in trial.primary_outcomes[:3]
    ] if trial.primary_outcomes else []

    summary: dict[str, Any] = {
        "nct_id": trial.nct_id,
        "brief_title": trial.brief_title,
        "acronym": trial.acronym,
        "org_study_id": trial.org_study_id,
        "phases": phases,
        "status": trial.overall_status,
        "primary_purpose": trial.primary_purpose,
        "start_date": str(trial.start_date) if trial.start_date else None,
        "completion_date": (
            str(trial.primary_completion_date) if trial.primary_completion_date else None
        ),
        "enrollment": (
            trial.enrollment.count if trial.enrollment else None
        ),
        "conditions": conditions,
        "drugs": drugs,
        "primary_outcomes": primary_outcomes,
        "lead_sponsor": trial.lead_sponsor,
        "lead_sponsor_class": trial.lead_sponsor_class,
        "is_sponsor_trial": trial.is_sponsor_trial,
        "collaborators": trial.collaborators[:3] if trial.collaborators else [],
        "study_type": trial.study_type,
        "trial_roles": [r.value for r in classify_trial_roles(trial)],
    }

    # Why stopped (for terminated/withdrawn trials)
    if trial.why_stopped:
        summary["why_stopped"] = trial.why_stopped

    # CT.gov structured results (if parsed)
    if trial.has_results and trial.results_tables:
        results_brief = []
        for table in trial.results_tables[:3]:
            entry = {"endpoint": table.measure, "type": table.outcome_type}
            if table.analyses:
                a = table.analyses[0]
                if a.param_value:
                    entry["result"] = f"{a.param_type}: {a.param_value}"
                if a.p_value:
                    entry["p_value"] = a.p_value
                if a.ci_lower and a.ci_upper:
                    entry["ci"] = f"{a.ci_pct}% CI: {a.ci_lower}-{a.ci_upper}"
            results_brief.append(entry)
        summary["results"] = results_brief

    # External outcome data (from datasets or aggregation)
    if outcome_data:
        od: dict[str, Any] = {}
        if outcome_data.get("overall_outcome"):
            od["outcome"] = outcome_data["overall_outcome"]
        if outcome_data.get("key_efficacy"):
            od["key_efficacy"] = outcome_data["key_efficacy"][:3]
        if outcome_data.get("stock_movement_pct") is not None:
            od["stock_movement_pct"] = outcome_data["stock_movement_pct"]
        if od:
            summary["outcome_data"] = od

    return summary


def get_trial(trials: dict[str, TrialNormalized], nct_id: str) -> dict:
    """Get trial summary by NCT ID."""
    trial = trials.get(nct_id)
    if trial is None:
        return {"error": f"Trial {nct_id} not found in dataset"}
    return trial_summary(trial)


def get_trial_arms(trials: dict[str, TrialNormalized], nct_id: str) -> dict:
    """Get detailed arm/intervention data for a trial."""
    trial = trials.get(nct_id)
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


def search_trials(trials: dict[str, TrialNormalized], query: str) -> dict:
    """Keyword search within an asset's trial set."""
    query_lower = query.lower()
    matches = []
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
                "nct_id": trial.nct_id,
                "title": trial.brief_title,
                "acronym": trial.acronym,
                "phases": [p.value for p in trial.phases] if trial.phases else [],
            })
    return {"query": query, "matches": matches[:10]}


def web_search(search_backend: Any | None, query: str) -> dict:
    """Web search using a configured search backend."""
    if search_backend is None:
        return {"error": "No search backend configured. Pass --search-backend to enable."}
    results = search_backend.search(query, max_results=5)
    return {
        "query": query,
        "results": [
            {"title": r.title, "url": r.url, "snippet": r.snippet}
            for r in results
        ],
    }


def build_trial_tools(
    trials: dict[str, TrialNormalized],
    search_backend: Any | None = None,
) -> list[Tool]:
    """Build the standard trial exploration tools."""
    nct_param = ToolParam(
        name="nct_id", type="string",
        description="ClinicalTrials.gov NCT identifier",
    )
    return [
        Tool(
            name="get_trial",
            description="Get summary of a clinical trial by NCT ID.",
            parameters=[nct_param],
            handler=lambda nct_id: get_trial(trials, nct_id),
        ),
        Tool(
            name="get_trial_arms",
            description="Get arm and intervention details for a trial.",
            parameters=[nct_param],
            handler=lambda nct_id: get_trial_arms(trials, nct_id),
        ),
        Tool(
            name="search_trials",
            description="Search trials in this drug's dataset by keyword.",
            parameters=[ToolParam(
                name="query", type="string",
                description="Search query (title, condition, drug, acronym)",
            )],
            handler=lambda query: search_trials(trials, query),
        ),
        Tool(
            name="web_search",
            description="Search the web for publications or regulatory docs.",
            parameters=[ToolParam(
                name="query", type="string",
                description="Web search query",
            )],
            handler=lambda query: web_search(search_backend, query),
        ),
    ]

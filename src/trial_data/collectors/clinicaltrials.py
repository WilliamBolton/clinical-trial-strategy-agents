"""ClinicalTrials.gov API v2 collector."""

from collections.abc import Iterator
from datetime import date, datetime
from typing import Any

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.provenance import ContentHash, Provenance, RawFetch
from trial_data.models.trial import (
    Arm,
    Enrollment,
    Intervention,
    Location,
    OutcomeGroup,
    OutcomeMeasure,
    OutcomeResult,
    OutcomeTable,
    StatisticalAnalysis,
    StudyType,
    TrialNormalized,
    TrialPhase,
    TrialStatus,
)
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

CTGOV_API_BASE = "https://clinicaltrials.gov/api/v2"

console = Console()


def parse_ctgov_date(date_str: str | None) -> date | None:
    """Parse ClinicalTrials.gov date formats."""
    if not date_str:
        return None

    # Try various formats
    for fmt in ["%Y-%m-%d", "%Y-%m", "%Y", "%B %d, %Y", "%B %Y"]:
        try:
            return datetime.strptime(date_str, fmt).date()
        except ValueError:
            continue
    return None


def parse_phase(phases: list[str] | None) -> list[TrialPhase]:
    """Parse phase strings to TrialPhase enum."""
    if not phases:
        return []

    # Map API values (uppercase, no spaces) to enum values
    phase_map = {
        "PHASE1": TrialPhase.PHASE_1,
        "PHASE2": TrialPhase.PHASE_2,
        "PHASE3": TrialPhase.PHASE_3,
        "PHASE4": TrialPhase.PHASE_4,
        "EARLY_PHASE1": TrialPhase.EARLY_PHASE_1,
        "NA": TrialPhase.NOT_APPLICABLE,
        # Also support mixed case from older API versions
        "Phase 1": TrialPhase.PHASE_1,
        "Phase 2": TrialPhase.PHASE_2,
        "Phase 3": TrialPhase.PHASE_3,
        "Phase 4": TrialPhase.PHASE_4,
        "Phase 1/Phase 2": TrialPhase.PHASE_1_2,
        "Phase 2/Phase 3": TrialPhase.PHASE_2_3,
        "Early Phase 1": TrialPhase.EARLY_PHASE_1,
        "Not Applicable": TrialPhase.NOT_APPLICABLE,
        "N/A": TrialPhase.NOT_APPLICABLE,
    }

    result = []
    for phase in phases:
        if phase in phase_map:
            result.append(phase_map[phase])
        else:
            # Try direct enum lookup as fallback
            try:
                result.append(TrialPhase(phase))
            except ValueError:
                pass  # Skip unrecognized phases
    return result


def parse_status(status: str | None) -> TrialStatus:
    """Parse status string to TrialStatus enum."""
    if not status:
        return TrialStatus.UNKNOWN

    # Map API values (uppercase) to enum values
    status_map = {
        "NOT_YET_RECRUITING": TrialStatus.NOT_YET_RECRUITING,
        "RECRUITING": TrialStatus.RECRUITING,
        "ENROLLING_BY_INVITATION": TrialStatus.ENROLLING_BY_INVITATION,
        "ACTIVE_NOT_RECRUITING": TrialStatus.ACTIVE_NOT_RECRUITING,
        "SUSPENDED": TrialStatus.SUSPENDED,
        "TERMINATED": TrialStatus.TERMINATED,
        "COMPLETED": TrialStatus.COMPLETED,
        "WITHDRAWN": TrialStatus.WITHDRAWN,
        "UNKNOWN_STATUS": TrialStatus.UNKNOWN,
        # Also support mixed case
        "Not yet recruiting": TrialStatus.NOT_YET_RECRUITING,
        "Recruiting": TrialStatus.RECRUITING,
        "Enrolling by invitation": TrialStatus.ENROLLING_BY_INVITATION,
        "Active, not recruiting": TrialStatus.ACTIVE_NOT_RECRUITING,
        "Suspended": TrialStatus.SUSPENDED,
        "Terminated": TrialStatus.TERMINATED,
        "Completed": TrialStatus.COMPLETED,
        "Withdrawn": TrialStatus.WITHDRAWN,
    }

    if status in status_map:
        return status_map[status]

    # Fallback: try lowercase matching
    status_lower = status.lower()
    if "not" in status_lower and "recruiting" in status_lower:
        return TrialStatus.NOT_YET_RECRUITING
    if "recruiting" in status_lower:
        return TrialStatus.RECRUITING
    if "completed" in status_lower:
        return TrialStatus.COMPLETED
    if "terminated" in status_lower:
        return TrialStatus.TERMINATED

    return TrialStatus.UNKNOWN


def parse_study_type(study_type: str | None) -> StudyType:
    """Parse study type string to StudyType enum."""
    if not study_type:
        return StudyType.INTERVENTIONAL

    # Map API values (uppercase) to enum values
    type_map = {
        "INTERVENTIONAL": StudyType.INTERVENTIONAL,
        "OBSERVATIONAL": StudyType.OBSERVATIONAL,
        "EXPANDED_ACCESS": StudyType.EXPANDED_ACCESS,
        # Also support mixed case
        "Interventional": StudyType.INTERVENTIONAL,
        "Observational": StudyType.OBSERVATIONAL,
        "Expanded Access": StudyType.EXPANDED_ACCESS,
    }

    if study_type in type_map:
        return type_map[study_type]

    # Fallback
    if "observational" in study_type.lower():
        return StudyType.OBSERVATIONAL
    if "expanded" in study_type.lower():
        return StudyType.EXPANDED_ACCESS
    return StudyType.INTERVENTIONAL


def parse_results_section(results_section: dict[str, Any]) -> list[OutcomeTable]:
    """Parse CT.gov resultsSection into structured OutcomeTable objects.

    The resultsSection contains outcomeMeasuresModule with outcome measures,
    each having groups, rows of data, and statistical analyses.
    """
    if not results_section:
        return []

    outcome_measures = (
        results_section.get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
    )
    if not outcome_measures:
        return []

    tables: list[OutcomeTable] = []
    for measure in outcome_measures:
        # Parse groups (treatment arms)
        groups = []
        for group in measure.get("groups", []):
            groups.append(
                OutcomeGroup(
                    group_id=group.get("id", ""),
                    title=group.get("title", ""),
                    description=group.get("description"),
                    results=[],
                )
            )

        # Parse result rows — each class has rows of measurements per group
        classes = measure.get("classes", [])
        for cls in classes:
            categories = cls.get("categories", [])
            for cat in categories:
                measurements = cat.get("measurements", [])
                for meas in measurements:
                    group_id = meas.get("groupId", "")
                    # Find matching group and add result
                    for g in groups:
                        if g.group_id == group_id:
                            g.results.append(
                                OutcomeResult(
                                    value=meas.get("value"),
                                    spread=meas.get("spread"),
                                    lower_limit=meas.get("lowerLimit"),
                                    upper_limit=meas.get("upperLimit"),
                                    num_participants=(
                                        int(meas["numParticipants"])
                                        if meas.get("numParticipants")
                                        else None
                                    ),
                                    description=cat.get("title"),
                                )
                            )
                            break

        # Parse statistical analyses
        analyses = []
        for analysis in measure.get("analyses", []):
            group_ids = analysis.get("groupIds", [])
            ci_info = analysis.get("ciNumSides")
            analyses.append(
                StatisticalAnalysis(
                    group_ids=group_ids,
                    method=analysis.get("statisticalMethod"),
                    param_type=analysis.get("paramType"),
                    param_value=analysis.get("paramValue"),
                    ci_lower=analysis.get("ciLowerLimit"),
                    ci_upper=analysis.get("ciUpperLimit"),
                    ci_pct=analysis.get("ciPctValue"),
                    p_value=analysis.get("pValue"),
                    estimation_comment=analysis.get("estimateComment"),
                )
            )

        tables.append(
            OutcomeTable(
                outcome_type=measure.get("type", "OTHER"),
                measure=measure.get("title", ""),
                description=measure.get("description"),
                time_frame=measure.get("timeFrame"),
                population=measure.get("populationDescription"),
                groups=groups,
                analyses=analyses,
            )
        )

    return tables


class ClinicalTrialsCollector:
    """
    Collector for ClinicalTrials.gov API v2.

    API docs: https://clinicaltrials.gov/data-api/api
    """

    def __init__(self, client: HttpClient | None = None):
        self.client = client or HttpClient(
            rate_limit=RateLimit.clinicaltrials(),
            user_agent="TrialTimelinesBot/1.0 (research; clinical-trial-timeline-builder)",
        )
        self._owns_client = client is None

    def close(self) -> None:
        """Close the HTTP client if we own it."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "ClinicalTrialsCollector":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def search_studies(
        self,
        query: str,
        filters: dict[str, str] | None = None,
        max_results: int = 100,
    ) -> Iterator[tuple[dict[str, Any], Provenance]]:
        """
        Search for studies matching query.

        Yields (study_data, provenance) tuples.
        """
        page_size = min(max_results, 100)
        next_page_token = None
        total_fetched = 0

        while total_fetched < max_results:
            params: dict[str, Any] = {
                "query.term": query,
                "pageSize": page_size,
                "format": "json",
            }

            if next_page_token:
                params["pageToken"] = next_page_token

            # Add filters
            if filters:
                if "sponsor" in filters:
                    params["query.spons"] = filters["sponsor"]
                if "status" in filters:
                    params["filter.overallStatus"] = filters["status"]

            url = f"{CTGOV_API_BASE}/studies"
            data, provenance = self.client.fetch_json(url, params=params)

            studies = data.get("studies", [])
            if not studies:
                break

            for study in studies:
                if total_fetched >= max_results:
                    break
                yield study, provenance
                total_fetched += 1

            next_page_token = data.get("nextPageToken")
            if not next_page_token:
                break

    def get_study(self, nct_id: str) -> tuple[dict[str, Any], Provenance]:
        """
        Get a specific study by NCT ID.

        Returns (study_data, provenance).
        """
        url = f"{CTGOV_API_BASE}/studies/{nct_id}"
        params = {"format": "json"}
        return self.client.fetch_json(url, params=params)

    def collect_for_asset(
        self,
        asset: Asset,
        max_per_query: int = 100,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """
        Collect studies for an asset.

        Yields RawFetch objects containing raw API responses.

        **kwargs accepts ``known_urls`` dict mapping URL to content hash for
        skipping previously downloaded content.
        """
        import json

        known_urls: dict[str, str] = kwargs.get("known_urls", {})
        seen_nct_ids: set[str] = set()

        # Collect by known NCT IDs first
        for nct_id in asset.nct_ids:
            if nct_id in seen_nct_ids:
                continue

            study_url = f"{CTGOV_API_BASE}/studies/{nct_id}"
            if study_url in known_urls:
                seen_nct_ids.add(nct_id)
                continue

            try:
                data, provenance = self.get_study(nct_id)
                seen_nct_ids.add(nct_id)
                content = json.dumps(data).encode("utf-8")
                yield RawFetch(
                    provenance=provenance,
                    content=content,
                    source_type="clinicaltrials",
                )
            except Exception as e:
                console.print(f"[yellow]Warning: Failed to fetch {nct_id}: {e}[/yellow]")

        # Search by queries
        queries = asset.get_queries_for_source("clinicaltrials")
        for seed_query in queries:
            console.print(f"[dim]Searching CT.gov: {seed_query.query}[/dim]")

            for data, provenance in self.search_studies(
                query=seed_query.query,
                filters=seed_query.filters,
                max_results=max_per_query,
            ):
                # Extract NCT ID
                protocol_section = data.get("protocolSection", {})
                id_module = protocol_section.get("identificationModule", {})
                nct_id = id_module.get("nctId")

                if not nct_id or nct_id in seen_nct_ids:
                    continue

                study_url = f"{CTGOV_API_BASE}/studies/{nct_id}"
                if study_url in known_urls:
                    seen_nct_ids.add(nct_id)
                    continue

                seen_nct_ids.add(nct_id)
                content = json.dumps(data).encode("utf-8")
                # Override provenance URL to point to the specific study
                study_provenance = Provenance(
                    url=study_url,
                    fetched_at=provenance.fetched_at,
                    content_hash=ContentHash.from_bytes(content),
                    http_status=provenance.http_status,
                    content_type=provenance.content_type,
                )
                yield RawFetch(
                    provenance=study_provenance,
                    content=content,
                    source_type="clinicaltrials",
                )

        # Also search by name and synonyms
        for name in asset.get_all_names():
            console.print(f"[dim]Searching CT.gov: {name}[/dim]")

            for data, provenance in self.search_studies(
                query=name,
                max_results=max_per_query,
            ):
                protocol_section = data.get("protocolSection", {})
                id_module = protocol_section.get("identificationModule", {})
                nct_id = id_module.get("nctId")

                if not nct_id or nct_id in seen_nct_ids:
                    continue

                study_url = f"{CTGOV_API_BASE}/studies/{nct_id}"
                if study_url in known_urls:
                    seen_nct_ids.add(nct_id)
                    continue

                seen_nct_ids.add(nct_id)
                content = json.dumps(data).encode("utf-8")
                study_provenance = Provenance(
                    url=study_url,
                    fetched_at=provenance.fetched_at,
                    content_hash=ContentHash.from_bytes(content),
                    http_status=provenance.http_status,
                    content_type=provenance.content_type,
                )
                yield RawFetch(
                    provenance=study_provenance,
                    content=content,
                    source_type="clinicaltrials",
                )

    def normalize_study(
        self,
        raw_data: dict[str, Any],
        provenance: Provenance,
    ) -> TrialNormalized:
        """
        Normalize raw CT.gov study data to TrialNormalized schema.
        """
        protocol = raw_data.get("protocolSection", {})

        # Identification
        id_module = protocol.get("identificationModule", {})
        nct_id = id_module.get("nctId", "")
        org_study_id = id_module.get("orgStudyIdInfo", {}).get("id")
        secondary_ids = [
            s.get("id", "") for s in id_module.get("secondaryIdInfos", []) if s.get("id")
        ]

        # Titles
        brief_title = id_module.get("briefTitle", "")
        official_title = id_module.get("officialTitle")
        acronym = id_module.get("acronym")

        # Status
        status_module = protocol.get("statusModule", {})
        overall_status = parse_status(status_module.get("overallStatus"))
        start_date = parse_ctgov_date(status_module.get("startDateStruct", {}).get("date"))
        primary_completion = parse_ctgov_date(
            status_module.get("primaryCompletionDateStruct", {}).get("date")
        )
        completion_date = parse_ctgov_date(
            status_module.get("completionDateStruct", {}).get("date")
        )

        # Dates module
        dates = protocol.get("statusModule", {})
        first_posted = parse_ctgov_date(dates.get("studyFirstPostDateStruct", {}).get("date"))
        last_update = parse_ctgov_date(dates.get("lastUpdatePostDateStruct", {}).get("date"))
        results_posted = parse_ctgov_date(dates.get("resultsFirstPostDateStruct", {}).get("date"))

        # Design
        design_module = protocol.get("designModule", {})
        study_type = parse_study_type(design_module.get("studyType"))
        phases = parse_phase(design_module.get("phases", []))

        enrollment_info = design_module.get("enrollmentInfo", {})
        enrollment = None
        if enrollment_info:
            enrollment = Enrollment(
                count=enrollment_info.get("count"),
                type=enrollment_info.get("type"),
            )

        # Design details
        design_info = design_module.get("designInfo", {})
        allocation = design_info.get("allocation")
        intervention_model = design_info.get("interventionModel")
        masking = design_info.get("maskingInfo", {}).get("masking")
        primary_purpose = design_info.get("primaryPurpose")

        # Oversight
        oversight = protocol.get("oversightModule", {})
        has_dmc = oversight.get("oversightHasDmc")
        is_fda_regulated = (
            oversight.get("isFdaRegulatedDrug", False)
            or oversight.get("isFdaRegulatedDevice", False)
        ) or None  # None if neither is True

        # Description
        description_module = protocol.get("descriptionModule", {})
        brief_summary = description_module.get("briefSummary")

        # Why stopped (for terminated/withdrawn trials)
        why_stopped = status_module.get("whyStopped")

        # Conditions
        conditions_module = protocol.get("conditionsModule", {})
        conditions = conditions_module.get("conditions", [])

        # Interventions
        interventions_module = protocol.get("armsInterventionsModule", {})
        interventions = []
        for interv in interventions_module.get("interventions", []):
            interventions.append(
                Intervention(
                    type=interv.get("type", "Drug"),
                    name=interv.get("name", ""),
                    description=interv.get("description"),
                    arm_group_labels=interv.get("armGroupLabels", []),
                )
            )

        # Arms
        arms = []
        for arm in interventions_module.get("armGroups", []):
            arms.append(
                Arm(
                    label=arm.get("label", ""),
                    type=arm.get("type"),
                    description=arm.get("description"),
                    interventions=arm.get("interventionNames", []),
                )
            )

        # Outcomes
        outcomes_module = protocol.get("outcomesModule", {})
        primary_outcomes = []
        for outcome in outcomes_module.get("primaryOutcomes", []):
            primary_outcomes.append(
                OutcomeMeasure(
                    measure=outcome.get("measure", ""),
                    description=outcome.get("description"),
                    time_frame=outcome.get("timeFrame"),
                )
            )

        secondary_outcomes = []
        for outcome in outcomes_module.get("secondaryOutcomes", []):
            secondary_outcomes.append(
                OutcomeMeasure(
                    measure=outcome.get("measure", ""),
                    description=outcome.get("description"),
                    time_frame=outcome.get("timeFrame"),
                )
            )

        # Eligibility
        eligibility = protocol.get("eligibilityModule", {})
        eligibility_criteria = eligibility.get("eligibilityCriteria")
        minimum_age = eligibility.get("minimumAge")
        maximum_age = eligibility.get("maximumAge")
        sex = eligibility.get("sex")
        healthy_volunteers_raw = eligibility.get("healthyVolunteers")
        if isinstance(healthy_volunteers_raw, bool):
            healthy_volunteers = healthy_volunteers_raw
        elif healthy_volunteers_raw:
            healthy_volunteers = str(healthy_volunteers_raw).lower() == "yes"
        else:
            healthy_volunteers = None

        # Sponsor
        sponsor_module = protocol.get("sponsorCollaboratorsModule", {})
        lead_sponsor_info = sponsor_module.get("leadSponsor", {})
        lead_sponsor = lead_sponsor_info.get("name")
        lead_sponsor_class = lead_sponsor_info.get("class")  # INDUSTRY, NIH, OTHER, etc.
        collaborators = [
            c.get("name", "") for c in sponsor_module.get("collaborators", []) if c.get("name")
        ]

        # Locations
        contacts_module = protocol.get("contactsLocationsModule", {})
        locations = []
        for loc in contacts_module.get("locations", []):
            locations.append(
                Location(
                    facility=loc.get("facility"),
                    city=loc.get("city"),
                    state=loc.get("state"),
                    country=loc.get("country"),
                    status=loc.get("status"),
                )
            )

        location_countries = list(set(loc.country for loc in locations if loc.country))

        # References
        references = []
        refs_module = protocol.get("referencesModule", {})
        for ref in refs_module.get("references", []):
            if pmid := ref.get("pmid"):
                references.append(pmid)

        # Results section (actual outcome data for completed trials)
        results_section = raw_data.get("resultsSection", {})
        results_tables = parse_results_section(results_section)
        has_results = bool(results_tables)

        return TrialNormalized(
            nct_id=nct_id,
            org_study_id=org_study_id,
            secondary_ids=secondary_ids,
            brief_title=brief_title,
            official_title=official_title,
            acronym=acronym,
            overall_status=overall_status,
            start_date=start_date,
            primary_completion_date=primary_completion,
            completion_date=completion_date,
            first_posted=first_posted,
            last_update_posted=last_update,
            results_first_posted=results_posted,
            study_type=study_type,
            phases=phases,
            enrollment=enrollment,
            allocation=allocation,
            intervention_model=intervention_model,
            masking=masking,
            primary_purpose=primary_purpose,
            has_dmc=has_dmc,
            is_fda_regulated=is_fda_regulated or None,
            brief_summary=brief_summary,
            why_stopped=why_stopped,
            conditions=conditions,
            interventions=interventions,
            arms=arms,
            primary_outcomes=primary_outcomes,
            secondary_outcomes=secondary_outcomes,
            has_results=has_results,
            results_tables=results_tables,
            eligibility_criteria=eligibility_criteria,
            minimum_age=minimum_age,
            maximum_age=maximum_age,
            sex=sex,
            healthy_volunteers=healthy_volunteers,
            lead_sponsor=lead_sponsor,
            lead_sponsor_class=lead_sponsor_class,
            collaborators=collaborators,
            locations=locations,
            location_countries=location_countries,
            references=references,
            provenance=provenance,
        )

    def search_by_condition(
        self,
        condition: str,
        active_on: date | None = None,
        exclude_nct_ids: set[str] | None = None,
        max_results: int = 200,
    ) -> Iterator[tuple[dict[str, Any], Provenance]]:
        """Search CT.gov for all trials targeting a condition (for competitive landscape).

        Unlike collect_for_asset which searches by drug name, this searches by
        disease/condition to find ALL drugs being developed for that indication.

        Parameters
        ----------
        condition:
            Disease or condition to search for (e.g., "NSCLC", "EGFR positive lung cancer").
        active_on:
            If provided, filter to trials that were active around this date.
        exclude_nct_ids:
            NCT IDs to exclude from results (e.g., the asset's own trials).
        max_results:
            Maximum number of studies to return.
        """
        exclude_nct_ids = exclude_nct_ids or set()
        page_size = min(max_results, 100)
        next_page_token = None
        total_fetched = 0

        while total_fetched < max_results:
            params: dict[str, Any] = {
                "query.cond": condition,
                "pageSize": page_size,
                "format": "json",
                "filter.overallStatus": (
                    "RECRUITING,ACTIVE_NOT_RECRUITING,"
                    "COMPLETED,ENROLLING_BY_INVITATION"
                ),
            }

            if next_page_token:
                params["pageToken"] = next_page_token

            # Date range filter if specified
            if active_on:
                # Find trials that started before and completed after the target date
                # Use advanced filter syntax
                end_str = active_on.strftime("%Y-%m-%d")
                params["filter.advanced"] = (
                    f"AREA[StartDate]RANGE[MIN,{end_str}]"
                )

            url = f"{CTGOV_API_BASE}/studies"
            data, provenance = self.client.fetch_json(url, params=params)

            studies = data.get("studies", [])
            if not studies:
                break

            for study in studies:
                if total_fetched >= max_results:
                    break

                protocol_section = study.get("protocolSection", {})
                id_module = protocol_section.get("identificationModule", {})
                nct_id = id_module.get("nctId")

                if nct_id and nct_id in exclude_nct_ids:
                    continue

                yield study, provenance
                total_fetched += 1

            next_page_token = data.get("nextPageToken")
            if not next_page_token:
                break

    def search_by_intervention(
        self,
        intervention: str,
        active_on: date | None = None,
        exclude_nct_ids: set[str] | None = None,
        max_results: int = 200,
    ) -> Iterator[tuple[dict[str, Any], Provenance]]:
        """Search CT.gov for all trials using a specific drug or drug class.

        Unlike search_by_condition which finds all drugs for one disease,
        this finds all trials for one drug/class across ALL indications.
        Useful for cross-indication landscape analysis.

        Parameters
        ----------
        intervention:
            Drug name or drug class to search for (e.g., "osimertinib", "EGFR TKI").
        active_on:
            If provided, filter to trials that were active around this date.
        exclude_nct_ids:
            NCT IDs to exclude from results (e.g., the asset's own trials).
        max_results:
            Maximum number of studies to return.
        """
        exclude_nct_ids = exclude_nct_ids or set()
        page_size = min(max_results, 100)
        next_page_token = None
        total_fetched = 0

        while total_fetched < max_results:
            params: dict[str, Any] = {
                "query.term": intervention,
                "pageSize": page_size,
                "format": "json",
                "filter.overallStatus": (
                    "RECRUITING,ACTIVE_NOT_RECRUITING,"
                    "COMPLETED,ENROLLING_BY_INVITATION"
                ),
            }

            if next_page_token:
                params["pageToken"] = next_page_token

            # Date range filter if specified
            if active_on:
                end_str = active_on.strftime("%Y-%m-%d")
                params["filter.advanced"] = (
                    f"AREA[StartDate]RANGE[MIN,{end_str}]"
                )

            url = f"{CTGOV_API_BASE}/studies"
            data, provenance = self.client.fetch_json(url, params=params)

            studies = data.get("studies", [])
            if not studies:
                break

            for study in studies:
                if total_fetched >= max_results:
                    break

                protocol_section = study.get("protocolSection", {})
                id_module = protocol_section.get("identificationModule", {})
                nct_id = id_module.get("nctId")

                if nct_id and nct_id in exclude_nct_ids:
                    continue

                yield study, provenance
                total_fetched += 1

            next_page_token = data.get("nextPageToken")
            if not next_page_token:
                break

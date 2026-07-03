"""Build competitive landscape snapshots at trial decision points.

For each sponsor trial start date, queries CT.gov for competing trials
in the same indication and builds a ContextualSnapshot capturing
what the competitive landscape looked like at that moment.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from trial_data.collectors.clinicaltrials import ClinicalTrialsCollector
from trial_data.collectors.seer import SEERCollector
from trial_data.models.asset import Asset
from trial_data.models.extraction import CancerEpidemiology, ContextualSnapshot
from trial_data.models.trial import TrialNormalized
from trial_data.storage.layout import StorageLayout

logger = logging.getLogger(__name__)


def _trial_to_competitor_entry(study: dict) -> dict:
    """Convert a raw CT.gov study dict to a compact competitor entry."""
    protocol = study.get("protocolSection", {})
    id_mod = protocol.get("identificationModule", {})
    status_mod = protocol.get("statusModule", {})
    design_mod = protocol.get("designModule", {})
    sponsor_mod = protocol.get("sponsorCollaboratorsModule", {})
    arms_mod = protocol.get("armsInterventionsModule", {})

    interventions = [
        i.get("name", "") for i in arms_mod.get("interventions", [])
        if i.get("type") in ("Drug", "Biological", "Combination Product")
    ]
    phases = design_mod.get("phases", [])

    return {
        "nct_id": id_mod.get("nctId", ""),
        "title": id_mod.get("briefTitle", ""),
        "acronym": id_mod.get("acronym"),
        "sponsor": sponsor_mod.get("leadSponsor", {}).get("name"),
        "phase": phases[0] if phases else None,
        "status": status_mod.get("overallStatus"),
        "drugs": interventions[:5],
        "enrollment": design_mod.get("enrollmentInfo", {}).get("count"),
    }


def _extract_condition(study: dict) -> str | None:
    """Extract primary condition from a CT.gov study dict."""
    protocol = study.get("protocolSection", {})
    cond_mod = protocol.get("conditionsModule", {})
    conditions = cond_mod.get("conditions", [])
    return conditions[0] if conditions else None


def _study_to_cross_indication_entry(study: dict) -> dict:
    """Convert a CT.gov study to a cross-indication entry."""
    protocol = study.get("protocolSection", {})
    id_mod = protocol.get("identificationModule", {})
    status_mod = protocol.get("statusModule", {})
    design_mod = protocol.get("designModule", {})
    cond_mod = protocol.get("conditionsModule", {})

    phases = design_mod.get("phases", [])
    conditions = cond_mod.get("conditions", [])

    return {
        "nct_id": id_mod.get("nctId", ""),
        "indication": conditions[0] if conditions else None,
        "phase": phases[0] if phases else None,
        "status": status_mod.get("overallStatus"),
        "enrollment": design_mod.get("enrollmentInfo", {}).get("count"),
    }


def _study_to_drug_class_entry(study: dict) -> dict:
    """Convert a CT.gov study to a drug class landscape entry."""
    protocol = study.get("protocolSection", {})
    id_mod = protocol.get("identificationModule", {})
    status_mod = protocol.get("statusModule", {})
    design_mod = protocol.get("designModule", {})
    sponsor_mod = protocol.get("sponsorCollaboratorsModule", {})
    cond_mod = protocol.get("conditionsModule", {})
    arms_mod = protocol.get("armsInterventionsModule", {})

    phases = design_mod.get("phases", [])
    conditions = cond_mod.get("conditions", [])
    interventions = [
        i.get("name", "") for i in arms_mod.get("interventions", [])
        if i.get("type") in ("Drug", "Biological", "Combination Product")
    ]

    return {
        "nct_id": id_mod.get("nctId", ""),
        "drug": interventions[0] if interventions else None,
        "sponsor": sponsor_mod.get("leadSponsor", {}).get("name"),
        "indication": conditions[0] if conditions else None,
        "phase": phases[0] if phases else None,
        "status": status_mod.get("overallStatus"),
    }


class CompetitiveLandscapeBuilder:
    """Build competitive landscape snapshots for an asset's trials."""

    def __init__(self, layout: StorageLayout, asset: Asset | None = None):
        self.layout = layout
        self.asset = asset

    # ── Cross-indication context ──

    def _build_cross_indication_context(
        self,
        drug_name: str,
        own_nct_ids: set[str],
    ) -> list[dict]:
        """Find all trials using this drug across ALL indications.

        Queries CT.gov by drug name and groups results by condition.
        """
        results: list[dict] = []
        try:
            with ClinicalTrialsCollector() as collector:
                for study, _prov in collector.search_studies(
                    query=drug_name,
                    max_results=200,
                ):
                    entry = _study_to_cross_indication_entry(study)
                    nct_id = entry.get("nct_id", "")
                    if nct_id and nct_id not in own_nct_ids:
                        results.append(entry)
        except Exception:
            logger.warning(
                "Failed to query cross-indication trials for %s",
                drug_name, exc_info=True,
            )

        # Group by indication
        by_indication: dict[str, list[dict]] = {}
        for entry in results:
            ind = entry.get("indication") or "Unknown"
            by_indication.setdefault(ind, []).append(entry)

        grouped: list[dict] = []
        for indication, trials in sorted(by_indication.items()):
            grouped.append({
                "indication": indication,
                "trial_count": len(trials),
                "trials": trials[:10],  # Cap per indication
            })

        return grouped

    # ── Drug class landscape ──

    def _build_drug_class_landscape(
        self,
        drug_class_names: list[str],
        own_nct_ids: set[str],
    ) -> list[dict]:
        """Find trials for all drugs in the same drug class.

        Queries CT.gov for each drug class name and groups by drug + indication.
        """
        all_entries: list[dict] = []
        seen_nct_ids: set[str] = set()

        try:
            with ClinicalTrialsCollector() as collector:
                for class_name in drug_class_names:
                    for study, _prov in collector.search_studies(
                        query=class_name,
                        max_results=100,
                    ):
                        entry = _study_to_drug_class_entry(study)
                        nct_id = entry.get("nct_id", "")
                        if nct_id and nct_id not in own_nct_ids and nct_id not in seen_nct_ids:
                            seen_nct_ids.add(nct_id)
                            all_entries.append(entry)
        except Exception:
            logger.warning(
                "Failed to query drug class landscape for %s",
                drug_class_names, exc_info=True,
            )

        # Group by drug + indication
        by_drug: dict[str, list[dict]] = {}
        for entry in all_entries:
            drug = entry.get("drug") or "Unknown"
            by_drug.setdefault(drug, []).append(entry)

        grouped: list[dict] = []
        for drug, trials in sorted(by_drug.items()):
            indications = {t.get("indication") or "Unknown" for t in trials}
            grouped.append({
                "drug": drug,
                "trial_count": len(trials),
                "indications": sorted(indications),
                "trials": trials[:10],
            })

        return grouped

    # ── Indication alternatives with epi stats ──

    def _build_indication_alternatives(
        self,
        cross_indication_trials: list[dict],
        drug_class_landscape: list[dict],
        seer: SEERCollector,
    ) -> list[dict]:
        """Build indication alternatives with SEER epi stats and competitor counts.

        Collects all unique indications from cross-indication and drug class data,
        then enriches each with SEER epidemiology statistics.
        """
        # Collect unique indications and competitor counts
        indication_counts: dict[str, int] = {}
        for group in cross_indication_trials:
            ind = group.get("indication", "Unknown")
            if ind != "Unknown":
                indication_counts[ind] = (
                    indication_counts.get(ind, 0) + group.get("trial_count", 0)
                )
        for group in drug_class_landscape:
            for trial in group.get("trials", []):
                ind = trial.get("indication")
                if ind and ind != "Unknown":
                    indication_counts[ind] = indication_counts.get(ind, 0) + 1

        alternatives: list[dict] = []
        for indication, count in sorted(indication_counts.items()):
            epi_stats: dict | None = None
            seer_site = seer.map_indication(indication)
            if seer_site:
                stats = seer.get_cancer_stats(seer_site)
                if stats:
                    epi_stats = stats.model_dump()

            alternatives.append({
                "indication": indication,
                "epi_stats": epi_stats,
                "competitor_count": count,
            })

        return alternatives

    @staticmethod
    def _format_prior_results(snapshot: ContextualSnapshot) -> str:
        if snapshot.key_prior_results:
            return "; ".join(snapshot.key_prior_results[:3])
        return "None"

    # ── LLM synthesis ──

    def enrich_snapshot_with_llm(
        self,
        snapshot: ContextualSnapshot,
    ) -> ContextualSnapshot:
        """Use LLM to synthesize strategic_rationale, risk_factors, opportunities.

        Takes the assembled snapshot with all deterministic data and adds
        LLM-generated strategic analysis. Results are cached by content hash.
        """
        # Build cache key from snapshot content (excluding LLM fields)
        snapshot_data = snapshot.model_dump(
            exclude={"strategic_rationale", "risk_factors", "opportunities", "extraction_model"}
        )
        content_hash = hashlib.sha256(
            json.dumps(snapshot_data, sort_keys=True, default=str).encode()
        ).hexdigest()[:16]

        cache_dir = self.layout.extraction_cache_dir("competitive_landscape")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{content_hash}.json"

        # Check cache
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text())
                snapshot.strategic_rationale = cached.get("strategic_rationale")
                snapshot.risk_factors = cached.get("risk_factors", [])
                snapshot.opportunities = cached.get("opportunities", [])
                return snapshot
            except (json.JSONDecodeError, OSError):
                pass

        try:
            from trial_data.agents.providers import create_adapter
            from trial_data.models.extraction import ExtractionModel

            adapter = create_adapter("openai")

            # Build a concise summary for the LLM
            competitor_summary = ""
            if snapshot.competitors:
                competitor_summary = f"\n{len(snapshot.competitors)} competing trials."
                top_sponsors = {}
                for c in snapshot.competitors[:20]:
                    s = c.get("sponsor", "Unknown")
                    top_sponsors[s] = top_sponsors.get(s, 0) + 1
                ranked = sorted(
                    top_sponsors.items(), key=lambda x: -x[1]
                )[:5]
                sponsor_str = ", ".join(
                    f"{s} ({n})" for s, n in ranked
                )
                competitor_summary += f" Top sponsors: {sponsor_str}"

            cross_ind_summary = ""
            if snapshot.cross_indication_trials:
                inds = [g.get("indication", "?") for g in snapshot.cross_indication_trials[:5]]
                cross_ind_summary = (
                    f"\nCross-indication activity: {', '.join(inds)}"
                )

            epi_summary = ""
            if snapshot.epidemiology:
                epi = snapshot.epidemiology
                epi_summary = (
                    f"\nEpidemiology ({snapshot.target_indication}): "
                    f"{epi.get('new_cases_us', '?')} new cases/yr US, "
                    f"{epi.get('five_year_survival_pct', '?')}% 5yr survival."
                )

            prompt = (
                f"Analyze this competitive landscape snapshot for a clinical trial decision.\n\n"
                f"Drug stage: {snapshot.drug_development_stage}\n"
                f"Target indication: {snapshot.target_indication}\n"
                f"Date: {snapshot.snapshot_date.isoformat()}\n"
                f"Ongoing own trials: {snapshot.ongoing_trials_count}\n"
                f"Prior results: {self._format_prior_results(snapshot)}\n"
                f"{competitor_summary}{cross_ind_summary}{epi_summary}\n\n"
                f"Provide a JSON response with exactly these fields:\n"
                f'{{"strategic_rationale": "2-3 sentence analysis of why this trial at this time",'
                f' "risk_factors": ["risk1", "risk2", ...],'
                f' "opportunities": ["opp1", "opp2", ...]}}'
            )

            messages = [{"role": "user", "content": prompt}]
            response = adapter.chat(
                model="gpt-4o",
                messages=messages,
                temperature=0.0,
                max_tokens=500,
            )
            result_text = response.choices[0].message.content.strip()

            # Parse JSON from response (handle markdown code blocks)
            if result_text.startswith("```"):
                result_text = result_text.split("```")[1]
                if result_text.startswith("json"):
                    result_text = result_text[4:]
            result_text = result_text.strip()

            parsed = json.loads(result_text)
            snapshot.strategic_rationale = parsed.get("strategic_rationale")
            snapshot.risk_factors = parsed.get("risk_factors", [])
            snapshot.opportunities = parsed.get("opportunities", [])
            snapshot.extraction_model = ExtractionModel(
                provider="openai",
                model_id="gpt-4o",
                temperature=0.0,
            )

            # Cache the result
            try:
                cache_path.write_text(json.dumps({
                    "strategic_rationale": snapshot.strategic_rationale,
                    "risk_factors": snapshot.risk_factors,
                    "opportunities": snapshot.opportunities,
                }, indent=2))
            except OSError:
                pass

        except Exception:
            logger.warning(
                "LLM enrichment failed for snapshot %s", snapshot.id, exc_info=True,
            )

        return snapshot

    # ── Main snapshot builder ──

    def build_snapshot(
        self,
        slug: str,
        trial: TrialNormalized,
        all_trials: list[TrialNormalized],
        indication: str,
        *,
        skip_llm: bool = True,
    ) -> ContextualSnapshot | None:
        """Build a competitive landscape snapshot for a single trial's start date.

        Includes same-indication competitors, cross-indication trials for the
        same drug, drug class landscape, SEER epidemiology, and optionally
        LLM-synthesized strategic analysis.
        """
        if not trial.start_date:
            logger.warning("Trial %s has no start date, skipping snapshot", trial.nct_id)
            return None

        snapshot_date = trial.start_date
        sponsor_name = self.asset.sponsor.name.lower() if self.asset and self.asset.sponsor else ""

        # Split trials into own-program vs competitors using local data
        own_trials = [t for t in all_trials if t.is_sponsor_trial]
        competitor_trials = [t for t in all_trials if not t.is_sponsor_trial]

        completed_own = [
            t for t in own_trials
            if t.completion_date and t.completion_date < snapshot_date
        ]
        ongoing_own = [
            t for t in own_trials
            if t.start_date and t.start_date < snapshot_date
            and (not t.completion_date or t.completion_date >= snapshot_date)
        ]

        # Same-indication competitors from LOCAL collected data (no API calls)
        # These are non-sponsor trials in our dataset that were active at this date
        competitors: list[dict] = []
        for t in competitor_trials:
            if not t.start_date or t.start_date > snapshot_date:
                continue
            if t.completion_date and t.completion_date < snapshot_date:
                # Already completed — still relevant as context
                pass
            competitors.append({
                "nct_id": t.nct_id,
                "title": t.brief_title[:80] if t.brief_title else "",
                "acronym": t.acronym,
                "sponsor": t.lead_sponsor,
                "phase": t.get_phase_str(),
                "status": str(t.overall_status),
                "drugs": [i.name for i in t.interventions[:3]],
                "enrollment": t.enrollment.count if t.enrollment else None,
                "conditions": t.conditions[:3],
            })

        sponsors: dict[str, list[dict]] = {}
        for c in competitors:
            s = c.get("sponsor") or "Unknown"
            sponsors.setdefault(s, []).append(c)

        recent_events = [
            f"{c['sponsor']}: {c['acronym'] or c['nct_id']} "
            f"({c['phase']}, {c['status']})"
            for c in competitors[:10]
        ]

        # Cross-indication: own-program trials in OTHER indications
        cross_indication_trials: list[dict] = []
        target_conditions = {c.lower() for c in trial.conditions} if trial.conditions else set()
        for t in own_trials:
            if t.nct_id == trial.nct_id:
                continue
            if not t.start_date or t.start_date > snapshot_date:
                continue
            trial_conditions = {c.lower() for c in t.conditions} if t.conditions else set()
            if not trial_conditions & target_conditions:
                # Different indication — cross-indication
                cross_indication_trials.append({
                    "nct_id": t.nct_id,
                    "indication": t.conditions[0] if t.conditions else None,
                    "phase": t.get_phase_str(),
                    "status": str(t.overall_status),
                    "enrollment": t.enrollment.count if t.enrollment else None,
                })

        # Drug class: competitor trials using same drug class
        drug_class_landscape: list[dict] = []
        drug_class_names = self.asset.drug_class_names if self.asset else []
        if drug_class_names:
            class_terms = {n.lower() for n in drug_class_names}
            for t in competitor_trials:
                if not t.start_date or t.start_date > snapshot_date:
                    continue
                drug_names = {i.name.lower() for i in t.interventions}
                # Check if any intervention matches drug class terms
                if any(term in " ".join(drug_names) for term in class_terms):
                    drug_class_landscape.append({
                        "nct_id": t.nct_id,
                        "drug": t.interventions[0].name if t.interventions else None,
                        "sponsor": t.lead_sponsor,
                        "indication": t.conditions[0] if t.conditions else None,
                        "phase": t.get_phase_str(),
                    })

        # SEER epidemiology stats
        epi_data: CancerEpidemiology | None = None
        epi_dict: dict | None = None
        indication_alternatives: list[dict] = []
        seer_cache = self.layout.seer_cache_dir()
        with SEERCollector(cache_dir=seer_cache) as seer:
            seer_site = seer.map_indication(indication)
            if seer_site:
                epi_data = seer.get_cancer_stats(seer_site)
                if epi_data:
                    epi_dict = epi_data.model_dump()

            # Indication alternatives with epi stats
            if cross_indication_trials or drug_class_landscape:
                indication_alternatives = self._build_indication_alternatives(
                    cross_indication_trials, drug_class_landscape, seer,
                )

        event_id = f"trial_start_{trial.nct_id}"
        snapshot_id = hashlib.sha256(
            f"{slug}_{event_id}_{trial.start_date}".encode()
        ).hexdigest()[:12]

        key_prior_results = [
            f"{t.acronym or t.nct_id}: "
            f"{t.primary_outcomes[0].measure if t.primary_outcomes else 'N/A'}"
            for t in completed_own[:5]
        ]

        snapshot = ContextualSnapshot(
            id=snapshot_id,
            event_id=event_id,
            snapshot_date=datetime.combine(trial.start_date, datetime.min.time(), tzinfo=UTC),
            drug_development_stage=(
                f"Phase {trial.phases[0].value}" if trial.phases else "Unknown"
            ),
            prior_approvals=[],
            ongoing_trials_count=len(ongoing_own),
            key_prior_results=key_prior_results,
            competitors=competitors[:50],
            recent_competitor_events=recent_events,
            market_position=f"{len(sponsors)} competing sponsors in {indication}",
            target_indication=indication,
            # New fields
            cross_indication_trials=cross_indication_trials,
            drug_class_landscape=drug_class_landscape,
            indication_alternatives=indication_alternatives,
            incidence_rate_per_100k=epi_data.incidence_rate_per_100k if epi_data else None,
            mortality_rate_per_100k=epi_data.mortality_rate_per_100k if epi_data else None,
            five_year_survival_pct=epi_data.five_year_survival_pct if epi_data else None,
            patient_population_size=(
                str(epi_data.new_cases_us)
                if epi_data and epi_data.new_cases_us
                else None
            ),
            epidemiology=epi_dict,
        )

        # LLM synthesis if requested
        if not skip_llm:
            snapshot = self.enrich_snapshot_with_llm(snapshot)

        return snapshot

    def build_completion_snapshot(
        self,
        slug: str,
        trial: TrialNormalized,
        all_trials: list[TrialNormalized],
        indication: str,
        *,
        skip_llm: bool = True,
    ) -> ContextualSnapshot | None:
        """Build a snapshot at trial completion — "what do we know now?"

        This captures the decision context for choosing the NEXT trial:
        what results are available, what competitors have done, what's changed.
        """
        completion_date = trial.primary_completion_date or trial.completion_date
        if not completion_date:
            return None

        # Temporarily swap start_date with completion_date for the builder
        original_start = trial.start_date
        trial.start_date = completion_date
        snapshot = self.build_snapshot(
            slug, trial, all_trials, indication, skip_llm=skip_llm,
        )
        trial.start_date = original_start

        if snapshot:
            snapshot.event_id = f"trial_complete_{trial.nct_id}"
            snapshot.id = hashlib.sha256(
                f"{slug}_{snapshot.event_id}_{completion_date}".encode()
            ).hexdigest()[:12]

        return snapshot

    def build_all_snapshots(
        self,
        slug: str,
        trials: list[TrialNormalized],
        indication: str,
        sponsor_only: bool = True,
        *,
        skip_llm: bool = True,
    ) -> list[ContextualSnapshot]:
        """Build snapshots at both start and completion dates for sponsor trials."""
        target_trials = trials
        if sponsor_only:
            target_trials = [t for t in trials if t.is_sponsor_trial]

        target_trials = sorted(
            [t for t in target_trials if t.start_date],
            key=lambda t: t.start_date,
        )

        snapshots: list[ContextualSnapshot] = []
        for trial in target_trials:
            # Snapshot at trial start — "why did we launch this?"
            start_snap = self.build_snapshot(
                slug, trial, trials, indication, skip_llm=skip_llm,
            )
            if start_snap:
                snapshots.append(start_snap)

            # Snapshot at trial completion — "what should we do next?"
            completion_snap = self.build_completion_snapshot(
                slug, trial, trials, indication, skip_llm=skip_llm,
            )
            if completion_snap:
                snapshots.append(completion_snap)

        logger.info(
            "Built %d snapshots (%d start + %d completion) for %s",
            len(snapshots),
            sum(1 for s in snapshots if s.event_id.startswith("trial_start")),
            sum(1 for s in snapshots if s.event_id.startswith("trial_complete")),
            slug,
        )
        return snapshots

    def save_snapshots(
        self,
        slug: str,
        snapshots: list[ContextualSnapshot],
    ) -> list[Path]:
        """Save snapshots to the derived snapshots directory."""
        snapshots_dir = self.layout.snapshots_dir(slug)
        snapshots_dir.mkdir(parents=True, exist_ok=True)

        paths: list[Path] = []
        for snapshot in snapshots:
            path = snapshots_dir / f"{snapshot.event_id}.json"
            path.write_text(snapshot.model_dump_json(indent=2))
            paths.append(path)

        logger.info("Saved %d snapshots to %s", len(paths), snapshots_dir)
        return paths

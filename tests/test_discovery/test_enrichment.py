"""Tests for auto-discovery enrichment."""

import httpx
import respx

from trial_data.collectors.clinicaltrials import ClinicalTrialsCollector
from trial_data.collectors.sec_edgar import SECEdgarCollector
from trial_data.discovery.enrichment import (
    _extract_synonym_candidates,
    _is_phase2_or_later,
    discover_from_ctgov,
    discover_sec_info,
)

# --- Test fixtures ---

SEC_TICKERS = {
    "0": {"cik_str": 901832, "ticker": "AZN", "title": "ASTRAZENECA PLC"},
    "1": {"cik_str": 123456, "ticker": "GILD", "title": "GILEAD SCIENCES INC"},
    "2": {"cik_str": 789012, "ticker": "ASTX", "title": "ASTERIAS BIOTHERAPEUTICS INC"},
}


def _make_study(
    sponsor: str,
    phases: list[str],
    study_type: str = "Interventional",
    conditions: list[str] | None = None,
    interventions: list[dict] | None = None,
) -> dict:
    """Helper to build a minimal CT.gov study structure."""
    return {
        "protocolSection": {
            "designModule": {
                "studyType": study_type,
                "phases": phases,
            },
            "sponsorCollaboratorsModule": {
                "leadSponsor": {"name": sponsor},
            },
            "conditionsModule": {
                "conditions": conditions or ["Non-Small Cell Lung Cancer"],
            },
            "armsInterventionsModule": {
                "interventions": interventions or [
                    {"type": "Drug", "name": "osimertinib"},
                ],
            },
        }
    }


CTGOV_DISCOVERY_RESPONSE = {
    "studies": [
        _make_study("AstraZeneca", ["Phase 3"]),
        _make_study("AstraZeneca", ["Phase 3"]),
        _make_study("AstraZeneca", ["Phase 2"]),
        _make_study("AstraZeneca", ["Phase 3"], interventions=[
            {"type": "Drug", "name": "osimertinib"},
            {"type": "Drug", "name": "AZD9291"},
        ]),
        _make_study("Seoul National University Hospital", ["Phase 2"]),
        # Phase 1 — should be filtered out
        _make_study("AstraZeneca", ["Phase 1"]),
        # Observational — should be filtered out
        _make_study("AstraZeneca", ["Phase 3"], study_type="Observational"),
    ],
    "nextPageToken": None,
}


# --- Phase filtering tests ---


class TestPhaseFiltering:
    """Tests for _is_phase2_or_later."""

    def test_phase3_passes(self):
        assert _is_phase2_or_later(["Phase 3"]) is True

    def test_phase2_passes(self):
        assert _is_phase2_or_later(["Phase 2"]) is True

    def test_phase4_passes(self):
        assert _is_phase2_or_later(["Phase 4"]) is True

    def test_phase1_fails(self):
        assert _is_phase2_or_later(["Phase 1"]) is False

    def test_early_phase1_fails(self):
        assert _is_phase2_or_later(["Early Phase 1"]) is False
        assert _is_phase2_or_later(["EARLY_PHASE1"]) is False

    def test_phase1_2_combined_passes(self):
        """Phase 1/2 studies include Phase 2, so they should pass."""
        assert _is_phase2_or_later(["Phase 1", "Phase 2"]) is True

    def test_empty_phases_fails(self):
        assert _is_phase2_or_later([]) is False

    def test_na_fails(self):
        assert _is_phase2_or_later(["NA"]) is False
        assert _is_phase2_or_later(["N/A"]) is False


# --- Synonym extraction tests ---


class TestSynonymExtraction:
    """Tests for _extract_synonym_candidates."""

    def test_excludes_drug_name_itself(self):
        interventions = [
            {"type": "Drug", "name": "TAGRISSO"},
            {"type": "Drug", "name": "TAGRISSO"},
        ]
        result = _extract_synonym_candidates("TAGRISSO", interventions)
        assert "TAGRISSO" not in result

    def test_excludes_names_containing_drug(self):
        """Names that contain the drug name as substring are excluded."""
        interventions = [
            {"type": "Drug", "name": "TAGRISSO 80mg"},
            {"type": "Drug", "name": "TAGRISSO 80mg"},
        ]
        result = _extract_synonym_candidates("TAGRISSO", interventions)
        assert len(result) == 0

    def test_excludes_combination_names(self):
        interventions = [
            {"type": "Drug", "name": "osimertinib + bevacizumab"},
            {"type": "Drug", "name": "osimertinib + bevacizumab"},
            {"type": "Drug", "name": "osimertinib"},
            {"type": "Drug", "name": "osimertinib"},
        ]
        result = _extract_synonym_candidates("TAGRISSO", interventions)
        assert not any("+" in s for s in result)
        assert "osimertinib" in [s.lower() for s in result]

    def test_requires_minimum_frequency(self):
        """Synonyms must appear in at least 2 trials."""
        interventions = [{"type": "Drug", "name": "osimertinib"}]
        result = _extract_synonym_candidates("TAGRISSO", interventions)
        assert "osimertinib" not in result

    def test_filters_non_drug_interventions(self):
        interventions = [
            {"type": "Procedure", "name": "biopsy"},
            {"type": "Procedure", "name": "biopsy"},
        ]
        result = _extract_synonym_candidates("TAGRISSO", interventions)
        assert "biopsy" not in result

    def test_caps_at_five(self):
        interventions = []
        for i in range(10):
            interventions.append({"type": "Drug", "name": f"drug{i}"})
            interventions.append({"type": "Drug", "name": f"drug{i}"})
        result = _extract_synonym_candidates("TAGRISSO", interventions)
        assert len(result) <= 5

    def test_skips_long_names(self):
        long_name = "A" * 50
        interventions = [
            {"type": "Drug", "name": long_name},
            {"type": "Drug", "name": long_name},
        ]
        result = _extract_synonym_candidates("TAGRISSO", interventions)
        assert long_name not in result


# --- CT.gov discovery tests ---


class TestDiscoverFromCTGov:
    """Tests for discover_from_ctgov."""

    @respx.mock
    def test_discovers_sponsor(self):
        respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
            return_value=httpx.Response(200, json=CTGOV_DISCOVERY_RESPONSE)
        )
        with ClinicalTrialsCollector() as collector:
            result = discover_from_ctgov("TAGRISSO", collector)

        assert result.sponsor is not None
        assert result.sponsor.name == "AstraZeneca"
        assert result.sponsor.trial_count >= 3

    @respx.mock
    def test_discovers_indication(self):
        respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
            return_value=httpx.Response(200, json=CTGOV_DISCOVERY_RESPONSE)
        )
        with ClinicalTrialsCollector() as collector:
            result = discover_from_ctgov("TAGRISSO", collector)

        assert result.indication is not None
        assert "Lung Cancer" in result.indication.name

    @respx.mock
    def test_discovers_synonyms(self):
        respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
            return_value=httpx.Response(200, json=CTGOV_DISCOVERY_RESPONSE)
        )
        with ClinicalTrialsCollector() as collector:
            result = discover_from_ctgov("TAGRISSO", collector)

        synonym_lower = [s.lower() for s in result.suggested_synonyms]
        # osimertinib appears in 4+ studies, AZD9291 in only 1 — might not pass 2+ threshold
        assert "osimertinib" in synonym_lower

    @respx.mock
    def test_filters_phase1_and_observational(self):
        respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
            return_value=httpx.Response(200, json=CTGOV_DISCOVERY_RESPONSE)
        )
        with ClinicalTrialsCollector() as collector:
            result = discover_from_ctgov("TAGRISSO", collector)

        # 7 studies total, 5 are Phase 2+ interventional
        assert result.total_studies_searched == 5

    @respx.mock
    def test_handles_empty_results(self):
        respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
            return_value=httpx.Response(200, json={"studies": []})
        )
        with ClinicalTrialsCollector() as collector:
            result = discover_from_ctgov("NONEXISTENTDRUG", collector)

        assert result.sponsor is None
        assert result.indication is None
        assert result.total_studies_searched == 0

    @respx.mock
    def test_handles_api_failure(self):
        respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
            side_effect=httpx.ConnectError("Connection refused")
        )
        with ClinicalTrialsCollector() as collector:
            result = discover_from_ctgov("TAGRISSO", collector)

        assert result.sponsor is None
        assert result.total_studies_searched == 0


# --- SEC discovery tests ---


class TestDiscoverSECInfo:
    """Tests for SEC company name lookup."""

    @respx.mock
    def test_finds_company_by_name(self):
        respx.get("https://www.sec.gov/files/company_tickers.json").mock(
            return_value=httpx.Response(200, json=SEC_TICKERS)
        )
        with SECEdgarCollector() as collector:
            result = discover_sec_info("AstraZeneca", collector)

        assert result is not None
        assert result.ticker == "AZN"
        assert result.cik == "0000901832"
        assert "ASTRAZENECA" in result.company_title.upper()

    @respx.mock
    def test_case_insensitive_match(self):
        respx.get("https://www.sec.gov/files/company_tickers.json").mock(
            return_value=httpx.Response(200, json=SEC_TICKERS)
        )
        with SECEdgarCollector() as collector:
            result = discover_sec_info("astrazeneca", collector)

        assert result is not None
        assert result.ticker == "AZN"

    @respx.mock
    def test_no_match_returns_none(self):
        respx.get("https://www.sec.gov/files/company_tickers.json").mock(
            return_value=httpx.Response(200, json=SEC_TICKERS)
        )
        with SECEdgarCollector() as collector:
            result = discover_sec_info("NonexistentPharma", collector)

        assert result is None

    @respx.mock
    def test_handles_sec_failure(self):
        respx.get("https://www.sec.gov/files/company_tickers.json").mock(
            side_effect=httpx.ConnectError("Connection refused")
        )
        with SECEdgarCollector() as collector:
            result = discover_sec_info("AstraZeneca", collector)

        assert result is None

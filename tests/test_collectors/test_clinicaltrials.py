"""Tests for ClinicalTrials.gov collector."""

import json

import httpx
import respx

from trial_data.collectors.clinicaltrials import (
    ClinicalTrialsCollector,
    parse_ctgov_date,
    parse_phase,
    parse_status,
)
from trial_data.models.trial import TrialPhase, TrialStatus


def test_parse_ctgov_date():
    """Test parsing various date formats."""
    assert parse_ctgov_date("2024-01-15") is not None
    assert parse_ctgov_date("2024-01") is not None
    assert parse_ctgov_date("2024") is not None
    assert parse_ctgov_date("January 15, 2024") is not None
    assert parse_ctgov_date("January 2024") is not None
    assert parse_ctgov_date(None) is None
    assert parse_ctgov_date("invalid") is None


def test_parse_phase():
    """Test parsing phase strings."""
    assert TrialPhase.PHASE_3 in parse_phase(["Phase 3"])
    assert TrialPhase.PHASE_1 in parse_phase(["Phase 1"])
    assert TrialPhase.PHASE_1_2 in parse_phase(["Phase 1/Phase 2"])
    assert parse_phase(None) == []
    assert parse_phase([]) == []


def test_parse_status():
    """Test parsing status strings."""
    assert parse_status("Completed") == TrialStatus.COMPLETED
    assert parse_status("Recruiting") == TrialStatus.RECRUITING
    assert parse_status("Terminated") == TrialStatus.TERMINATED
    assert parse_status(None) == TrialStatus.UNKNOWN
    assert parse_status("Unknown") == TrialStatus.UNKNOWN


@respx.mock
def test_get_study(ctgov_study_response):
    """Test fetching a single study."""
    respx.get("https://clinicaltrials.gov/api/v2/studies/NCT02151981").mock(
        return_value=httpx.Response(200, json=ctgov_study_response)
    )

    with ClinicalTrialsCollector() as collector:
        data, provenance = collector.get_study("NCT02151981")

    assert data["protocolSection"]["identificationModule"]["nctId"] == "NCT02151981"
    assert provenance.http_status == 200


@respx.mock
def test_search_studies(ctgov_search_response):
    """Test searching for studies."""
    respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
        return_value=httpx.Response(200, json=ctgov_search_response)
    )

    with ClinicalTrialsCollector() as collector:
        results = list(collector.search_studies("osimertinib", max_results=10))

    assert len(results) == 1
    data, provenance = results[0]
    assert data["protocolSection"]["identificationModule"]["nctId"] == "NCT02151981"


@respx.mock
def test_normalize_study(ctgov_study_response, sample_provenance):
    """Test normalizing a study response."""
    with ClinicalTrialsCollector() as collector:
        trial = collector.normalize_study(ctgov_study_response, sample_provenance)

    assert trial.nct_id == "NCT02151981"
    assert trial.brief_title == "FLAURA: AZD9291 vs Standard of Care EGFR-TKI"
    assert trial.overall_status == TrialStatus.COMPLETED
    assert TrialPhase.PHASE_3 in trial.phases
    assert trial.lead_sponsor == "AstraZeneca"
    assert "Non-Small Cell Lung Cancer" in trial.conditions


@respx.mock
def test_collect_for_asset(sample_asset, ctgov_search_response, ctgov_study_response):
    """Test collecting studies for an asset."""
    # Mock search endpoint
    respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
        return_value=httpx.Response(200, json=ctgov_search_response)
    )

    # Mock individual study endpoints
    respx.get("https://clinicaltrials.gov/api/v2/studies/NCT02151981").mock(
        return_value=httpx.Response(200, json=ctgov_study_response)
    )
    respx.get("https://clinicaltrials.gov/api/v2/studies/NCT02296125").mock(
        return_value=httpx.Response(200, json=ctgov_study_response)
    )

    with ClinicalTrialsCollector() as collector:
        raw_fetches = list(collector.collect_for_asset(sample_asset, max_per_query=5))

    # Should have fetched at least some studies
    assert len(raw_fetches) > 0

    # Check that raw fetches contain valid data
    for fetch in raw_fetches:
        data = json.loads(fetch.content)
        assert "protocolSection" in data

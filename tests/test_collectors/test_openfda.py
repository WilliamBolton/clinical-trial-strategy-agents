"""Tests for OpenFDA collector."""

import json

import httpx
import respx

from trial_data.collectors.openfda import OpenFDACollector
from trial_data.models.evidence import EvidenceType

# ── Sample mock responses ──────────────────────────────────────────

DRUGSFDA_RESPONSE = {
    "results": [
        {
            "application_number": "NDA208065",
            "products": [{"brand_name": "TAGRISSO"}],
            "submissions": [
                {
                    "submission_type": "ORIG",
                    "submission_number": "1",
                    "submission_status_date": "20151113",
                    "submission_status": "AP",
                    "review_priority": "PRIORITY",
                }
            ],
        }
    ]
}

LABEL_RESPONSE = {
    "results": [
        {
            "openfda": {
                "brand_name": ["TAGRISSO"],
                "application_number": ["NDA208065"],
            },
            "indications_and_usage": ["TAGRISSO is indicated for treatment of..."],
            "clinical_studies": ["The efficacy was demonstrated in..."],
        }
    ]
}

EVENT_RESPONSE = {
    "results": [
        {"term": "DIARRHOEA", "count": 1500},
        {"term": "NAUSEA", "count": 1200},
    ]
}


# ── Tests ──────────────────────────────────────────────────────────


@respx.mock
def test_collect_for_asset(sample_asset):
    """Test collecting FDA data for an asset across all 3 endpoints."""
    respx.get("https://api.fda.gov/drug/drugsfda.json").mock(
        return_value=httpx.Response(200, json=DRUGSFDA_RESPONSE)
    )
    respx.get("https://api.fda.gov/drug/label.json").mock(
        return_value=httpx.Response(200, json=LABEL_RESPONSE)
    )
    respx.get("https://api.fda.gov/drug/event.json").mock(
        return_value=httpx.Response(200, json=EVENT_RESPONSE)
    )

    with OpenFDACollector() as collector:
        raw_fetches = list(collector.collect_for_asset(sample_asset))

    # Asset has 3 names (TAGRISSO, osimertinib, AZD9291), each hitting
    # 3 endpoints. But respx returns the same URL each time so
    # deduplication by URL kicks in. We should get at least 3 (one per
    # endpoint) and all should have source_type "openfda".
    assert len(raw_fetches) >= 3

    for fetch in raw_fetches:
        assert fetch.source_type == "openfda"
        data = json.loads(fetch.content)
        assert "fda_endpoint" in data
        assert "results" in data


@respx.mock
def test_collect_for_asset_handles_empty_results(sample_asset):
    """Test that empty result sets are skipped without error."""
    empty = {"results": []}
    respx.get("https://api.fda.gov/drug/drugsfda.json").mock(
        return_value=httpx.Response(200, json=empty)
    )
    respx.get("https://api.fda.gov/drug/label.json").mock(
        return_value=httpx.Response(200, json=empty)
    )
    respx.get("https://api.fda.gov/drug/event.json").mock(
        return_value=httpx.Response(200, json=empty)
    )

    with OpenFDACollector() as collector:
        raw_fetches = list(collector.collect_for_asset(sample_asset))

    assert len(raw_fetches) == 0


def test_raw_to_evidence_approval(sample_provenance):
    """drugsfda.json data should produce an FDA_APPROVAL evidence item."""
    raw_data = {
        "fda_endpoint": "drugsfda.json",
        "results": DRUGSFDA_RESPONSE["results"],
    }

    with OpenFDACollector() as collector:
        evidence = collector.raw_to_evidence(raw_data, "tagrisso", sample_provenance)

    assert evidence.evidence_type == EvidenceType.FDA_APPROVAL
    assert "TAGRISSO" in evidence.title
    assert evidence.asset_slug == "tagrisso"
    assert evidence.metadata.application_number == "NDA208065"
    assert evidence.metadata.submission_type == "ORIG"
    assert evidence.metadata.review_priority == "PRIORITY"
    assert evidence.content_text is not None
    assert "ORIG1" in evidence.content_text


def test_raw_to_evidence_label(sample_provenance):
    """label.json data should produce an FDA_LABEL evidence item."""
    raw_data = {
        "fda_endpoint": "label.json",
        "results": LABEL_RESPONSE["results"],
    }

    with OpenFDACollector() as collector:
        evidence = collector.raw_to_evidence(raw_data, "tagrisso", sample_provenance)

    assert evidence.evidence_type == EvidenceType.FDA_LABEL
    assert "TAGRISSO" in evidence.title
    assert evidence.asset_slug == "tagrisso"
    assert evidence.metadata.application_number == "NDA208065"
    assert evidence.abstract is not None
    assert "TAGRISSO is indicated" in evidence.abstract
    assert evidence.content_text is not None
    assert "Indications And Usage" in evidence.content_text


def test_raw_to_evidence_adverse_event(sample_provenance):
    """event.json data should produce an ADVERSE_EVENT_REPORT evidence item."""
    raw_data = {
        "fda_endpoint": "event.json",
        "results": EVENT_RESPONSE["results"],
    }

    with OpenFDACollector() as collector:
        evidence = collector.raw_to_evidence(raw_data, "tagrisso", sample_provenance)

    assert evidence.evidence_type == EvidenceType.ADVERSE_EVENT_REPORT
    assert evidence.asset_slug == "tagrisso"
    assert evidence.content_text is not None
    assert "DIARRHOEA: 1500" in evidence.content_text
    assert "NAUSEA: 1200" in evidence.content_text

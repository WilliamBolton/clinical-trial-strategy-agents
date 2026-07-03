"""Tests for PatentsView collector."""

import json

import httpx
import respx

from trial_data.collectors.patentsview import PatentsViewCollector
from trial_data.models.evidence import EvidenceType, PatentMetadata

PATENTSVIEW_RESPONSE = {
    "patents": [
        {
            "patent_number": "10555932",
            "patent_title": "Pyrimidine compounds for treatment of EGFR mutations",
            "patent_date": "2020-02-11",
            "patent_abstract": "Osimertinib compounds for treating cancer...",
            "assignees": [{"assignee_organization": "AstraZeneca AB"}],
            "inventors": [
                {"inventor_first_name": "John", "inventor_last_name": "Smith"},
            ],
            "cpcs": [{"cpc_group_id": "A61K31/517"}],
            "applications": [{"app_date": "2015-06-30"}],
        }
    ],
    "count": 1,
    "total_patent_count": 1,
}


@respx.mock
def test_collect_for_asset(sample_asset):
    """Test collecting patents for an asset."""
    respx.get("https://api.patentsview.org/patents/query").mock(
        return_value=httpx.Response(200, json=PATENTSVIEW_RESPONSE)
    )

    with PatentsViewCollector() as collector:
        raw_fetches = list(collector.collect_for_asset(sample_asset))

    # Should yield at least one RawFetch (deduplicated across queries)
    assert len(raw_fetches) >= 1

    fetch = raw_fetches[0]
    assert fetch.source_type == "patentsview"

    # Verify content is valid JSON with expected fields
    data = json.loads(fetch.content)
    assert data["patent_number"] == "10555932"
    assert data["patent_title"] == "Pyrimidine compounds for treatment of EGFR mutations"

    # Verify provenance
    assert fetch.provenance.http_status == 200


def test_raw_to_evidence(sample_provenance):
    """Test converting raw PatentsView data to EvidenceItem."""
    raw_data = PATENTSVIEW_RESPONSE["patents"][0]

    with PatentsViewCollector() as collector:
        evidence = collector.raw_to_evidence(raw_data, "tagrisso", sample_provenance)

    assert evidence.evidence_type == EvidenceType.PATENT
    assert evidence.asset_slug == "tagrisso"
    assert "US10555932" in evidence.title
    assert "Pyrimidine compounds" in evidence.title
    assert "patents.google.com/patent/US10555932" in evidence.url
    assert evidence.abstract == "Osimertinib compounds for treating cancer..."

    # Verify metadata fields
    meta = evidence.metadata
    assert isinstance(meta, PatentMetadata)
    assert meta.patent_number == "10555932"
    assert meta.grant_date == "2020-02-11"
    assert meta.filing_date == "2015-06-30"
    assert meta.assignee == "AstraZeneca AB"
    assert "John Smith" in meta.inventors
    assert "A61K31/517" in meta.cpc_codes

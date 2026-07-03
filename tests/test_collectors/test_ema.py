"""Tests for EMA collector."""

import json

import httpx
import respx

from trial_data.collectors.ema import EMA_MEDICINES_URL, EMACollector
from trial_data.models.evidence import EMAMetadata, EvidenceType

# The EMA catalogue is a flat list of medicines (no wrapper key)
EMA_CATALOGUE = [
    {
        "product_number": "EMEA/H/C/004124",
        "medicine_name": "Tagrisso",
        "active_substance": "osimertinib mesylate",
        "authorization_date": "2016-02-02",
        "therapeutic_area": "Oncology",
        "atc_code": "L01EB04",
        "authorization_status": "Authorised",
        "condition": "Non-small cell lung cancer",
        "url": "https://www.ema.europa.eu/en/medicines/human/EPAR/tagrisso",
    },
    {
        "product_number": "EMEA/H/C/000000",
        "medicine_name": "Unrelated Medicine",
        "active_substance": "something else",
    },
]

# Keep dict-wrapped version for backward-compat format test
EMA_RESPONSE = {"results": [EMA_CATALOGUE[0]]}


@respx.mock
def test_collect_for_asset(sample_asset):
    """Test collecting EMA medicine records for an asset."""
    respx.get(EMA_MEDICINES_URL).mock(
        return_value=httpx.Response(200, json=EMA_CATALOGUE)
    )

    with EMACollector() as collector:
        raw_fetches = list(collector.collect_for_asset(sample_asset))

    # Should yield at least one RawFetch (deduplicated across synonym searches)
    assert len(raw_fetches) >= 1

    fetch = raw_fetches[0]
    assert fetch.source_type == "ema"

    # Verify content is valid JSON with expected fields
    data = json.loads(fetch.content)
    assert data["product_number"] == "EMEA/H/C/004124"
    assert data["medicine_name"] == "Tagrisso"

    # Verify provenance
    assert fetch.provenance.http_status == 200


def test_raw_to_evidence(sample_provenance):
    """Test converting raw EMA data to EvidenceItem."""
    raw_data = EMA_RESPONSE["results"][0]

    with EMACollector() as collector:
        evidence = collector.raw_to_evidence(raw_data, "tagrisso", sample_provenance)

    assert evidence.evidence_type == EvidenceType.EMA_DOCUMENT
    assert evidence.asset_slug == "tagrisso"
    assert evidence.title == "Tagrisso"
    assert "tagrisso" in evidence.url.lower()

    # Verify metadata fields
    meta = evidence.metadata
    assert isinstance(meta, EMAMetadata)
    assert meta.product_number == "EMEA/H/C/004124"
    assert meta.active_substance == "osimertinib mesylate"
    assert meta.authorization_date == "2016-02-02"
    assert meta.therapeutic_area == "Oncology"
    assert meta.atc_code == "L01EB04"
    assert meta.authorization_status == "Authorised"
    assert meta.condition == "Non-small cell lung cancer"


@respx.mock
def test_load_medicines_handles_response_formats():
    """Test _load_medicines handles multiple response shapes from the catalogue."""
    medicine = {"medicine_name": "Tagrisso"}

    # Direct list (expected format)
    respx.get(EMA_MEDICINES_URL).mock(
        return_value=httpx.Response(200, json=[medicine])
    )
    collector = EMACollector()
    assert collector._load_medicines() == [medicine]
    collector.close()

    # Dict with "results" key
    respx.get(EMA_MEDICINES_URL).mock(
        return_value=httpx.Response(200, json={"results": [medicine]})
    )
    collector = EMACollector()
    assert collector._load_medicines() == [medicine]
    collector.close()

    # Dict with "data" key
    respx.get(EMA_MEDICINES_URL).mock(
        return_value=httpx.Response(200, json={"data": [medicine]})
    )
    collector = EMACollector()
    assert collector._load_medicines() == [medicine]
    collector.close()

    # Dict with "medicines" key
    respx.get(EMA_MEDICINES_URL).mock(
        return_value=httpx.Response(200, json={"medicines": [medicine]})
    )
    collector = EMACollector()
    assert collector._load_medicines() == [medicine]
    collector.close()

    # Empty / unrecognized dict
    respx.get(EMA_MEDICINES_URL).mock(
        return_value=httpx.Response(200, json={"unknown_key": [medicine]})
    )
    collector = EMACollector()
    assert collector._load_medicines() == []
    collector.close()


@respx.mock
def test_search_medicines_filters_by_name():
    """Test search_medicines filters the catalogue by name substring."""
    respx.get(EMA_MEDICINES_URL).mock(
        return_value=httpx.Response(200, json=EMA_CATALOGUE)
    )

    with EMACollector() as collector:
        # Search for Tagrisso — should match
        matches = collector.search_medicines("tagrisso")
        assert len(matches) == 1
        assert matches[0]["medicine_name"] == "Tagrisso"

        # Search for osimertinib (active substance) — should match
        matches = collector.search_medicines("osimertinib")
        assert len(matches) == 1

        # Search for something not in catalogue
        matches = collector.search_medicines("nonexistent_drug_xyz")
        assert len(matches) == 0

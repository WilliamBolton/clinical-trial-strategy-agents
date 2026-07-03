"""Tests for DailyMed collector."""

import json

import httpx
import respx

from trial_data.collectors.dailymed import (
    DailyMedCollector,
    _extract_spl_sections,
)
from trial_data.models.evidence import DrugLabelMetadata, EvidenceType

DAILYMED_RESPONSE = {
    "data": [
        {
            "setid": "abc-123-def",
            "spl_version": "3",
            "title": "TAGRISSO- osimertinib tablet, film coated",
            "published_date": "2024-01-15",
            "products": [
                {
                    "active_ingredients": [
                        {"name": "OSIMERTINIB MESYLATE", "strength": "80 mg/1"}
                    ],
                    "route": "ORAL",
                    "dosage_form": "TABLET, FILM COATED",
                    "product_type": "HUMAN PRESCRIPTION DRUG",
                    "labeler": "AstraZeneca Pharmaceuticals LP",
                }
            ],
        }
    ],
    "metadata": {"total_elements": 1},
}

# Minimal SPL XML for testing section extraction
SAMPLE_SPL_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<document xmlns="urn:hl7-org:v3">
  <component>
    <structuredBody>
      <component>
        <section>
          <title>INDICATIONS AND USAGE</title>
          <text>
            <paragraph>TAGRISSO is indicated for the treatment of patients
            with metastatic EGFR T790M mutation-positive NSCLC.</paragraph>
          </text>
        </section>
      </component>
      <component>
        <section>
          <title>CLINICAL STUDIES</title>
          <text>
            <paragraph>The efficacy of TAGRISSO was demonstrated in FLAURA,
            a multicenter, international, randomized trial.</paragraph>
          </text>
        </section>
      </component>
      <component>
        <section>
          <title>DOSAGE AND ADMINISTRATION</title>
          <text>
            <paragraph>The recommended dosage is 80 mg taken orally
            once daily.</paragraph>
          </text>
        </section>
      </component>
      <component>
        <section>
          <title>HOW SUPPLIED</title>
          <text>
            <paragraph>Tablets in bottles of 30.</paragraph>
          </text>
        </section>
      </component>
    </structuredBody>
  </component>
</document>
"""


@respx.mock
def test_collect_for_asset_yields_xml_and_json(sample_asset):
    """Test collecting DailyMed SPL entries yields both XML and JSON."""
    respx.get(
        "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json"
    ).mock(return_value=httpx.Response(200, json=DAILYMED_RESPONSE))

    respx.get(
        "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/abc-123-def.xml"
    ).mock(
        return_value=httpx.Response(
            200, content=SAMPLE_SPL_XML, headers={"Content-Type": "application/xml"}
        )
    )

    with DailyMedCollector() as collector:
        raw_fetches = list(collector.collect_for_asset(sample_asset))

    # Should yield XML + JSON per unique SPL (deduplicated across synonyms)
    xml_fetches = [f for f in raw_fetches if f.source_type == "dailymed_xml"]
    json_fetches = [f for f in raw_fetches if f.source_type == "dailymed"]

    assert len(xml_fetches) >= 1
    assert len(json_fetches) >= 1

    # Verify XML fetch
    xml_fetch = xml_fetches[0]
    assert b"INDICATIONS AND USAGE" in xml_fetch.content
    assert xml_fetch.provenance.http_status == 200

    # Verify JSON fetch includes extracted_text
    json_fetch = json_fetches[0]
    data = json.loads(json_fetch.content)
    assert data["setid"] == "abc-123-def"
    assert data["title"] == "TAGRISSO- osimertinib tablet, film coated"
    assert "extracted_text" in data
    assert "INDICATIONS AND USAGE" in data["extracted_text"]
    assert "CLINICAL STUDIES" in data["extracted_text"]
    assert json_fetch.provenance.http_status == 200


@respx.mock
def test_collect_for_asset_graceful_xml_failure(sample_asset):
    """Test that collection continues when XML fetch fails."""
    respx.get(
        "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json"
    ).mock(return_value=httpx.Response(200, json=DAILYMED_RESPONSE))

    # XML endpoint fails
    respx.get(
        "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/abc-123-def.xml"
    ).mock(return_value=httpx.Response(500))

    with DailyMedCollector() as collector:
        raw_fetches = list(collector.collect_for_asset(sample_asset))

    # Should still yield the metadata JSON even without XML
    json_fetches = [f for f in raw_fetches if f.source_type == "dailymed"]
    assert len(json_fetches) >= 1

    data = json.loads(json_fetches[0].content)
    assert data["setid"] == "abc-123-def"
    # No extracted_text when XML fails
    assert "extracted_text" not in data


def test_extract_spl_sections():
    """Test XML section extraction picks up key sections only."""
    sections = _extract_spl_sections(SAMPLE_SPL_XML)

    assert "INDICATIONS AND USAGE" in sections
    assert "CLINICAL STUDIES" in sections
    assert "DOSAGE AND ADMINISTRATION" in sections
    # HOW SUPPLIED should NOT be extracted (not in key sections list)
    assert "HOW SUPPLIED" not in sections

    assert "TAGRISSO" in sections["INDICATIONS AND USAGE"]
    assert "FLAURA" in sections["CLINICAL STUDIES"]


def test_extract_spl_sections_invalid_xml():
    """Test that invalid XML returns empty dict."""
    sections = _extract_spl_sections(b"not valid xml at all")
    assert sections == {}


def test_raw_to_evidence(sample_provenance):
    """Test converting raw DailyMed data to EvidenceItem."""
    raw_data = DAILYMED_RESPONSE["data"][0]

    with DailyMedCollector() as collector:
        evidence = collector.raw_to_evidence(raw_data, "tagrisso", sample_provenance)

    assert evidence.evidence_type == EvidenceType.DRUG_LABEL
    assert evidence.asset_slug == "tagrisso"
    assert "TAGRISSO" in evidence.title
    assert "abc-123-def" in evidence.url

    # No extracted_text in this raw_data, so content_text should be None
    assert evidence.content_text is None

    # Verify metadata fields
    meta = evidence.metadata
    assert isinstance(meta, DrugLabelMetadata)
    assert meta.set_id == "abc-123-def"
    assert meta.version == 3
    assert meta.effective_date == "2024-01-15"
    assert meta.labeler == "AstraZeneca Pharmaceuticals LP"
    assert meta.product_type == "HUMAN PRESCRIPTION DRUG"
    assert "OSIMERTINIB MESYLATE" in meta.active_ingredients
    assert meta.route == "ORAL"
    assert meta.dosage_form == "TABLET, FILM COATED"


def test_raw_to_evidence_with_extracted_text(sample_provenance):
    """Test that extracted_text flows through to content_text."""
    raw_data = dict(DAILYMED_RESPONSE["data"][0])
    raw_data["extracted_text"] = "## CLINICAL STUDIES\n\nFLAURA trial results..."

    with DailyMedCollector() as collector:
        evidence = collector.raw_to_evidence(raw_data, "tagrisso", sample_provenance)

    assert evidence.content_text is not None
    assert "FLAURA" in evidence.content_text

"""Tests for PubChem collector."""

import json

import httpx
import respx

from trial_data.collectors.pubchem import PubChemCollector
from trial_data.models.evidence import CompoundMetadata, EvidenceType

CID_RESPONSE = {"IdentifierList": {"CID": [135398513]}}

PROPERTIES_RESPONSE = {
    "PC_Compounds": [
        {
            "id": {"id": {"cid": 135398513}},
            "props": [
                {
                    "urn": {"label": "IUPAC Name", "name": "Preferred"},
                    "value": {
                        "sval": (
                            "N-[2-[2-(dimethylamino)ethyl-methylamino]-4-methoxy-5-"
                            "[[4-(1-methylindol-3-yl)pyrimidin-2-yl]amino]phenyl]"
                            "prop-2-enamide"
                        )
                    },
                },
                {
                    "urn": {"label": "Molecular Formula"},
                    "value": {"sval": "C28H33N7O2"},
                },
                {
                    "urn": {"label": "Molecular Weight"},
                    "value": {"fval": 499.6},
                },
                {
                    "urn": {"label": "SMILES", "name": "Canonical"},
                    "value": {
                        "sval": ("CN(C)CCN(C)c1cc(NC(=O)C=C)c(OC)cc1Nc1nccc(-c2c[nH]c3ccccc23)n1")
                    },
                },
                {
                    "urn": {"label": "InChIKey"},
                    "value": {"sval": "DUYJMQONPNNFPI-UHFFFAOYSA-N"},
                },
            ],
        }
    ]
}

SYNONYMS_RESPONSE = {
    "InformationList": {
        "Information": [
            {
                "CID": 135398513,
                "Synonym": [
                    "osimertinib",
                    "AZD9291",
                    "TAGRISSO",
                    "1421373-65-0",
                ],
            }
        ]
    }
}

XREFS_RESPONSE = {
    "InformationList": {
        "Information": [
            {
                "CID": 135398513,
                "RegistryID": ["1421373-65-0"],
            }
        ]
    }
}


def _mock_all_pubchem_endpoints():
    """Set up respx mocks for all PubChem endpoints used during collection."""
    # CID lookups for each name/synonym
    respx.get("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/TAGRISSO/cids/JSON").mock(
        return_value=httpx.Response(200, json=CID_RESPONSE)
    )
    respx.get("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/osimertinib/cids/JSON").mock(
        return_value=httpx.Response(200, json=CID_RESPONSE)
    )
    respx.get("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/AZD9291/cids/JSON").mock(
        return_value=httpx.Response(200, json=CID_RESPONSE)
    )

    # Compound data endpoints (properties, synonyms, xrefs)
    respx.get("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/135398513/JSON").mock(
        return_value=httpx.Response(200, json=PROPERTIES_RESPONSE)
    )
    respx.get(
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/135398513/synonyms/JSON"
    ).mock(return_value=httpx.Response(200, json=SYNONYMS_RESPONSE))
    respx.get(
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/135398513/xrefs/RegistryID/JSON"
    ).mock(return_value=httpx.Response(200, json=XREFS_RESPONSE))


@respx.mock
def test_resolve_name_to_cid():
    """Test resolving a drug name to a PubChem CID."""
    respx.get("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/osimertinib/cids/JSON").mock(
        return_value=httpx.Response(200, json=CID_RESPONSE)
    )

    with PubChemCollector() as collector:
        cid, provenance = collector.resolve_name_to_cid("osimertinib")

    assert cid == 135398513
    assert provenance is not None
    assert provenance.http_status == 200


@respx.mock
def test_collect_for_asset(sample_asset):
    """Test collecting PubChem compound data for an asset."""
    _mock_all_pubchem_endpoints()

    with PubChemCollector() as collector:
        raw_fetches = list(collector.collect_for_asset(sample_asset))

    # All synonyms resolve to the same CID, so dedup should yield exactly 1 fetch
    assert len(raw_fetches) == 1

    fetch = raw_fetches[0]
    assert fetch.source_type == "pubchem"

    # Verify content is valid JSON with expected merged structure
    data = json.loads(fetch.content)
    assert data["cid"] == 135398513
    assert data["resolved_name"] == "TAGRISSO"  # First name tried
    assert "osimertinib" in data["synonyms"]
    assert "RegistryID" in data["xrefs"]

    # Verify provenance
    assert fetch.provenance.http_status == 200


def test_raw_to_evidence(sample_provenance):
    """Test converting raw PubChem data to EvidenceItem."""
    raw_data = {
        "cid": 135398513,
        "resolved_name": "TAGRISSO",
        "properties": PROPERTIES_RESPONSE["PC_Compounds"][0],
        "synonyms": ["osimertinib", "AZD9291", "TAGRISSO", "1421373-65-0"],
        "xrefs": {"RegistryID": ["1421373-65-0"]},
    }

    with PubChemCollector() as collector:
        evidence = collector.raw_to_evidence(raw_data, "tagrisso", sample_provenance)

    assert evidence.evidence_type == EvidenceType.COMPOUND_DATA
    assert evidence.asset_slug == "tagrisso"
    assert "TAGRISSO" in evidence.title
    assert "135398513" in evidence.title
    assert "pubchem.ncbi.nlm.nih.gov/compound/135398513" in evidence.url

    # Verify metadata fields
    meta = evidence.metadata
    assert isinstance(meta, CompoundMetadata)
    assert meta.pubchem_cid == 135398513
    assert meta.molecular_formula == "C28H33N7O2"
    assert meta.molecular_weight == 499.6
    assert meta.inchi_key == "DUYJMQONPNNFPI-UHFFFAOYSA-N"
    assert meta.canonical_smiles is not None
    assert meta.iupac_name is not None
    assert "osimertinib" in meta.synonyms
    assert "RegistryID" in meta.xrefs

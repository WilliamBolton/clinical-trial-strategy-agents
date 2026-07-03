"""Tests for PubMed collector."""

import json

import httpx
import respx

from trial_data.collectors.pubmed import PubMedCollector
from trial_data.models.evidence import EvidenceType

# ── Sample data ────────────────────────────────────────────────────

SAMPLE_XML = b"""<?xml version="1.0" ?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>29151359</PMID>
      <Article>
        <ArticleTitle>Osimertinib in Untreated EGFR-Mutated NSCLC</ArticleTitle>
        <Abstract>
          <AbstractText>BACKGROUND: Osimertinib is an oral third-generation EGFR-TKI.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author>
            <LastName>Soria</LastName>
            <ForeName>Jean-Charles</ForeName>
          </Author>
        </AuthorList>
        <Journal>
          <Title>The New England journal of medicine</Title>
          <JournalIssue>
            <PubDate>
              <Year>2018</Year>
              <Month>Jan</Month>
              <Day>11</Day>
            </PubDate>
          </JournalIssue>
        </Journal>
        <PublicationTypeList>
          <PublicationType>Clinical Trial, Phase III</PublicationType>
        </PublicationTypeList>
        <DataBankList>
          <DataBank>
            <DataBankName>ClinicalTrials.gov</DataBankName>
            <AccessionNumberList>
              <AccessionNumber>NCT02151981</AccessionNumber>
            </AccessionNumberList>
          </DataBank>
        </DataBankList>
      </Article>
      <MeshHeadingList>
        <MeshHeading>
          <DescriptorName>Carcinoma, Non-Small-Cell Lung</DescriptorName>
        </MeshHeading>
      </MeshHeadingList>
    </MedlineCitation>
    <PubmedData>
      <ArticleIdList>
        <ArticleId IdType="doi">10.1056/NEJMoa1713137</ArticleId>
      </ArticleIdList>
    </PubmedData>
  </PubmedArticle>
</PubmedArticleSet>"""

ESEARCH_RESPONSE = {
    "esearchresult": {
        "count": "1",
        "idlist": ["29151359"],
    }
}


# ── Tests ──────────────────────────────────────────────────────────


def test_parse_articles_from_xml():
    """Test XML parsing produces correct article fields without HTTP mocking."""
    collector = PubMedCollector()

    articles = collector._parse_articles_from_xml(SAMPLE_XML)

    assert len(articles) == 1
    article = articles[0]

    assert article["pmid"] == "29151359"
    assert article["title"] == "Osimertinib in Untreated EGFR-Mutated NSCLC"
    assert article["abstract"] is not None
    assert "EGFR-TKI" in article["abstract"]
    assert article["authors"] == ["Jean-Charles Soria"]
    assert article["journal"] == "The New England journal of medicine"
    assert article["doi"] == "10.1056/NEJMoa1713137"
    assert "Carcinoma, Non-Small-Cell Lung" in article["mesh_terms"]
    assert "Clinical Trial, Phase III" in article["publication_types"]
    assert "NCT02151981" in article["linked_nct_ids"]
    assert article["publication_date"] == "2018-Jan-11"


def test_parse_articles_from_xml_empty():
    """Test that invalid XML returns an empty list instead of raising."""
    collector = PubMedCollector()

    articles = collector._parse_articles_from_xml(b"not xml at all")
    assert articles == []


@respx.mock
def test_collect_for_asset(sample_asset):
    """Test collecting PubMed articles for an asset (esearch + efetch)."""
    respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi").mock(
        return_value=httpx.Response(200, json=ESEARCH_RESPONSE)
    )
    respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi").mock(
        return_value=httpx.Response(200, content=SAMPLE_XML)
    )

    with PubMedCollector() as collector:
        raw_fetches = list(collector.collect_for_asset(sample_asset, max_per_query=10))

    # Should yield at least 1 article (PMID dedup collapses repeats)
    assert len(raw_fetches) >= 1

    for fetch in raw_fetches:
        assert fetch.source_type == "pubmed"
        data = json.loads(fetch.content)
        assert "pmid" in data
        assert "title" in data

    # Verify the first fetch contains the expected PMID
    first_data = json.loads(raw_fetches[0].content)
    assert first_data["pmid"] == "29151359"
    assert first_data["title"] == "Osimertinib in Untreated EGFR-Mutated NSCLC"


@respx.mock
def test_collect_for_asset_no_results(sample_asset):
    """Test that empty esearch results produce no raw fetches."""
    empty_esearch = {"esearchresult": {"count": "0", "idlist": []}}
    respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi").mock(
        return_value=httpx.Response(200, json=empty_esearch)
    )

    with PubMedCollector() as collector:
        raw_fetches = list(collector.collect_for_asset(sample_asset, max_per_query=10))

    assert len(raw_fetches) == 0


def test_raw_to_evidence(sample_provenance):
    """Test conversion of a parsed article dict to an EvidenceItem."""
    raw_data = {
        "pmid": "29151359",
        "title": "Osimertinib in Untreated EGFR-Mutated NSCLC",
        "abstract": "BACKGROUND: Osimertinib is an oral third-generation EGFR-TKI.",
        "authors": ["Jean-Charles Soria"],
        "journal": "The New England journal of medicine",
        "doi": "10.1056/NEJMoa1713137",
        "mesh_terms": ["Carcinoma, Non-Small-Cell Lung"],
        "publication_types": ["Clinical Trial, Phase III"],
        "linked_nct_ids": ["NCT02151981"],
        "publication_date": "2018-Jan-11",
    }

    collector = PubMedCollector()
    evidence = collector.raw_to_evidence(raw_data, "tagrisso", sample_provenance)

    assert evidence.evidence_type == EvidenceType.PUBLICATION
    assert evidence.title == "Osimertinib in Untreated EGFR-Mutated NSCLC"
    assert evidence.asset_slug == "tagrisso"
    assert "29151359" in evidence.url
    assert evidence.abstract is not None
    assert "EGFR-TKI" in evidence.abstract

    # Check publication metadata
    meta = evidence.metadata
    assert meta.pmid == "29151359"
    assert meta.doi == "10.1056/NEJMoa1713137"
    assert meta.journal == "The New England journal of medicine"
    assert meta.authors == ["Jean-Charles Soria"]
    assert "NCT02151981" in meta.linked_nct_ids
    assert "Carcinoma, Non-Small-Cell Lung" in meta.mesh_terms
    assert "Clinical Trial, Phase III" in meta.publication_types
    assert meta.publication_date is not None
    assert meta.publication_date.year == 2018

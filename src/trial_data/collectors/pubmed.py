"""PubMed collector for biomedical publications via NCBI E-utilities.

Fetches article metadata from PubMed and, when available, full text from
PubMed Central (PMC) via efetch.  Full text is extracted from the PMC XML
and stored alongside the abstract in the article record.
"""

import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from typing import Any

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.evidence import (
    EvidenceItem,
    EvidenceType,
    PublicationMetadata,
)
from trial_data.models.provenance import ContentHash, Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

PUBMED_API_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

# Cap full text at 200KB to keep storage manageable
_MAX_FULL_TEXT_BYTES = 200_000

console = Console()


def _extract_text_from_pmc_xml(xml_bytes: bytes) -> str | None:
    """Extract plain text from PMC full-text XML.

    Walks ``<body>`` elements and concatenates all text content,
    preserving paragraph breaks.  Returns ``None`` on parse failure.
    """
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return None

    # PMC XML uses <body> inside <article>
    body = root.find(".//{http://jats.nlm.nih.gov}body")
    if body is None:
        body = root.find(".//body")
    if body is None:
        return None

    paragraphs: list[str] = []
    for elem in body.iter():
        if elem.tag in (
            "p",
            "{http://jats.nlm.nih.gov}p",
            "title",
            "{http://jats.nlm.nih.gov}title",
        ):
            text = "".join(elem.itertext()).strip()
            if text:
                paragraphs.append(text)

    if not paragraphs:
        return None

    full = "\n\n".join(paragraphs)

    # Cap at _MAX_FULL_TEXT_BYTES
    encoded = full.encode("utf-8")
    if len(encoded) > _MAX_FULL_TEXT_BYTES:
        full = encoded[:_MAX_FULL_TEXT_BYTES].decode("utf-8", errors="ignore")

    return full


class PubMedCollector:
    """
    Collector for PubMed publications via NCBI E-utilities.

    Uses a two-step process:
    1. esearch - search for PMIDs matching a query (returns JSON)
    2. efetch  - fetch full article records by PMID list (returns XML)

    When articles have a PMCID (PubMed Central ID), a third step fetches
    the full text from PMC via efetch with ``db=pmc``.

    API docs: https://www.ncbi.nlm.nih.gov/books/NBK25500/
    Rate limit: 3 requests/sec without API key, 10 with key.
    """

    def __init__(self, client: HttpClient | None = None):
        self.client = client or HttpClient(
            rate_limit=RateLimit.pubmed(),
            user_agent="TrialTimelinesBot/1.0 (research)",
        )
        self._owns_client = client is None

    def close(self) -> None:
        """Close the HTTP client if we own it."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "PubMedCollector":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _esearch(self, query: str, max_results: int = 100) -> list[str]:
        """
        Search PubMed and return a list of PMIDs.

        The esearch endpoint returns JSON.
        """
        url = f"{PUBMED_API_BASE}esearch.fcgi"
        params = {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": max_results,
        }

        try:
            data, _provenance = self.client.fetch_json(url, params=params)
        except Exception as e:
            console.print(f"[yellow]Warning: PubMed esearch failed: {e}[/yellow]")
            return []

        result = data.get("esearchresult", {})
        return result.get("idlist", [])

    def _efetch_xml(self, pmids: list[str]) -> tuple[bytes, Provenance] | None:
        """
        Fetch full article records as XML for a list of PMIDs.

        Returns (xml_bytes, provenance) or None on failure.
        """
        if not pmids:
            return None

        url = f"{PUBMED_API_BASE}efetch.fcgi"
        params = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml",
        }

        try:
            content, provenance = self.client.fetch(url, params=params)
            return content, provenance
        except Exception as e:
            console.print(f"[yellow]Warning: PubMed efetch failed: {e}[/yellow]")
            return None

    def _fetch_pmc_full_text(self, pmcid: str) -> str | None:
        """Fetch full text from PMC via efetch for a given PMCID.

        Returns extracted plain text or ``None`` on failure.
        Uses a 0.5s delay to respect NCBI rate limits (3 req/sec without key).
        """
        # Extra delay for PMC fetches on top of normal rate limiting
        time.sleep(0.5)

        url = f"{PUBMED_API_BASE}efetch.fcgi"
        params = {
            "db": "pmc",
            "id": pmcid,
            "rettype": "xml",
        }

        try:
            xml_bytes, _prov = self.client.fetch(url, params=params)
        except Exception as e:
            console.print(f"[yellow]Warning: PMC full text fetch failed for {pmcid}: {e}[/yellow]")
            return None

        text = _extract_text_from_pmc_xml(xml_bytes)
        if text:
            console.print(f"[dim]Fetched PMC full text for {pmcid} ({len(text):,} chars)[/dim]")
        return text

    def _parse_articles_from_xml(self, xml_bytes: bytes) -> list[dict[str, Any]]:
        """
        Parse PubMed XML into a list of article dicts.

        Each dict contains extracted fields from a single
        <PubmedArticle> element.
        """
        try:
            root = ET.fromstring(xml_bytes)
        except ET.ParseError as e:
            console.print(f"[yellow]Warning: XML parse error: {e}[/yellow]")
            return []

        articles = []
        for article_elem in root.findall(".//PubmedArticle"):
            article = self._parse_single_article(article_elem)
            if article:
                articles.append(article)
        return articles

    def _parse_single_article(self, elem: ET.Element) -> dict[str, Any] | None:
        """Parse a single <PubmedArticle> element into a dict."""
        citation = elem.find(".//MedlineCitation")
        if citation is None:
            return None

        article_el = citation.find("Article")
        if article_el is None:
            return None

        # PMID
        pmid_el = citation.find("PMID")
        pmid = pmid_el.text if pmid_el is not None else None

        # Title
        title_el = article_el.find("ArticleTitle")
        title = title_el.text if title_el is not None and title_el.text else ""

        # Abstract (may have multiple parts)
        abstract_parts = []
        abstract_el = article_el.find("Abstract")
        if abstract_el is not None:
            for text_el in abstract_el.findall("AbstractText"):
                label = text_el.get("Label", "")
                # Use itertext to handle mixed content elements
                full_text = "".join(text_el.itertext()).strip()
                if label:
                    abstract_parts.append(f"{label}: {full_text}")
                else:
                    abstract_parts.append(full_text)
        abstract = "\n".join(abstract_parts) if abstract_parts else None

        # Authors
        authors = []
        author_list = article_el.find("AuthorList")
        if author_list is not None:
            for author_el in author_list.findall("Author"):
                last = author_el.find("LastName")
                fore = author_el.find("ForeName")
                if last is not None and last.text:
                    name = last.text
                    if fore is not None and fore.text:
                        name = f"{fore.text} {last.text}"
                    authors.append(name)

        # Journal
        journal = None
        journal_el = article_el.find("Journal")
        if journal_el is not None:
            journal_title_el = journal_el.find("Title")
            if journal_title_el is not None:
                journal = journal_title_el.text

        # DOI and PMCID from ArticleIdList
        doi = None
        pmcid = None
        pubmed_data = elem.find("PubmedData")
        if pubmed_data is not None:
            id_list = pubmed_data.find("ArticleIdList")
            if id_list is not None:
                for aid in id_list.findall("ArticleId"):
                    if aid.get("IdType") == "doi":
                        doi = aid.text
                    elif aid.get("IdType") == "pmc":
                        pmcid = aid.text

        # MeSH terms
        mesh_terms = []
        mesh_list = citation.find("MeshHeadingList")
        if mesh_list is not None:
            for heading in mesh_list.findall("MeshHeading"):
                desc = heading.find("DescriptorName")
                if desc is not None and desc.text:
                    mesh_terms.append(desc.text)

        # Publication types
        pub_types = []
        pub_type_list = article_el.find("PublicationTypeList")
        if pub_type_list is not None:
            for pt in pub_type_list.findall("PublicationType"):
                if pt.text:
                    pub_types.append(pt.text)

        # Linked NCT IDs from DataBankList
        nct_ids = []
        databank_list = article_el.find("DataBankList")
        if databank_list is not None:
            for databank in databank_list.findall("DataBank"):
                db_name = databank.find("DataBankName")
                if db_name is not None and db_name.text == "ClinicalTrials.gov":
                    acc_list = databank.find("AccessionNumberList")
                    if acc_list is not None:
                        for acc in acc_list.findall("AccessionNumber"):
                            if acc.text:
                                nct_ids.append(acc.text)

        # Publication date
        pub_date_str = None
        if journal_el is not None:
            journal_issue = journal_el.find("JournalIssue")
            if journal_issue is not None:
                pub_date_el = journal_issue.find("PubDate")
                if pub_date_el is not None:
                    year = pub_date_el.find("Year")
                    month = pub_date_el.find("Month")
                    day = pub_date_el.find("Day")
                    parts = []
                    if year is not None and year.text:
                        parts.append(year.text)
                    if month is not None and month.text:
                        parts.append(month.text)
                    if day is not None and day.text:
                        parts.append(day.text)
                    pub_date_str = "-".join(parts) if parts else None

        return {
            "pmid": pmid,
            "pmcid": pmcid,
            "title": title,
            "abstract": abstract,
            "full_text": None,  # Populated later if PMCID is available
            "authors": authors,
            "journal": journal,
            "doi": doi,
            "mesh_terms": mesh_terms,
            "publication_types": pub_types,
            "linked_nct_ids": nct_ids,
            "publication_date": pub_date_str,
        }

    def collect_for_asset(
        self,
        asset: Asset,
        max_per_query: int = 50,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """
        Collect PubMed publications for an asset.

        Search strategies:
        1. For each name/synonym: search title/abstract with clinical trial
           publication type filter
        2. For each known NCT ID: search by secondary source ID

        When an article has a PMCID, the full text is fetched from PMC
        and included in the record.

        Yields RawFetch objects (one per article), deduplicated by PMID.

        **kwargs accepts ``known_urls`` dict mapping URL to content hash for
        skipping previously downloaded content.
        """
        import json

        known_urls: dict[str, str] = kwargs.get("known_urls", {})
        seen_pmids: set[str] = set()

        # Build search queries
        queries: list[str] = []

        # Name-based queries
        for name in asset.get_all_names():
            queries.append(f'"{name}"[Title/Abstract] AND clinical trial[Publication Type]')

        # NCT ID-based queries
        for nct_id in asset.nct_ids:
            queries.append(f"{nct_id}[Secondary Source ID]")

        for query in queries:
            console.print(f"[dim]Searching PubMed: {query}[/dim]")

            # Step 1: esearch to get PMIDs
            pmids = self._esearch(query, max_results=max_per_query)
            if not pmids:
                continue

            # Filter out already-seen PMIDs
            new_pmids = [p for p in pmids if p not in seen_pmids]
            if not new_pmids:
                continue

            # Step 2: efetch in batches of 100
            for batch_start in range(0, len(new_pmids), 100):
                batch = new_pmids[batch_start : batch_start + 100]
                result = self._efetch_xml(batch)
                if result is None:
                    continue

                xml_bytes, provenance = result

                # Parse XML into individual article dicts
                articles = self._parse_articles_from_xml(xml_bytes)

                for article in articles:
                    pmid = article.get("pmid")
                    if not pmid or pmid in seen_pmids:
                        continue
                    seen_pmids.add(pmid)

                    # Check if we already have this article
                    article_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                    if article_url in known_urls:
                        continue

                    # Step 3: fetch full text from PMC if PMCID available
                    pmcid = article.get("pmcid")
                    if pmcid:
                        pmc_url = (
                            f"{PUBMED_API_BASE}efetch.fcgi"
                            f"?db=pmc&id={pmcid}&rettype=xml"
                        )
                        if pmc_url not in known_urls:
                            full_text = self._fetch_pmc_full_text(pmcid)
                            if full_text:
                                article["full_text"] = full_text

                    # Serialize article dict as JSON bytes
                    content = json.dumps(article).encode("utf-8")

                    # Create per-article provenance with correct hash
                    article_provenance = Provenance(
                        url=article_url,
                        fetched_at=provenance.fetched_at,
                        content_hash=ContentHash.from_bytes(content),
                        http_status=provenance.http_status,
                        content_type="application/json",
                    )

                    yield RawFetch(
                        provenance=article_provenance,
                        content=content,
                        source_type="pubmed",
                    )

    def raw_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert a parsed PubMed article dict to EvidenceItem."""
        from datetime import datetime

        pmid = raw_data.get("pmid")
        pmcid = raw_data.get("pmcid")
        title = raw_data.get("title", "Untitled")
        abstract = raw_data.get("abstract")
        full_text = raw_data.get("full_text")
        authors = raw_data.get("authors", [])
        journal = raw_data.get("journal")
        doi = raw_data.get("doi")
        mesh_terms = raw_data.get("mesh_terms", [])
        pub_types = raw_data.get("publication_types", [])
        nct_ids = raw_data.get("linked_nct_ids", [])
        pub_date_str = raw_data.get("publication_date")

        # Parse publication date
        pub_date = None
        if pub_date_str:
            for fmt in ("%Y-%m-%d", "%Y-%b-%d", "%Y-%b", "%Y"):
                try:
                    pub_date = datetime.strptime(pub_date_str, fmt)
                    break
                except (ValueError, TypeError):
                    continue

        metadata = PublicationMetadata(
            doi=doi,
            pmid=pmid,
            pmcid=pmcid,
            journal=journal,
            publication_date=pub_date,
            authors=authors[:10],  # Limit to first 10 authors
            mesh_terms=mesh_terms,
            publication_types=pub_types,
            linked_nct_ids=nct_ids,
        )

        url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else provenance.url

        return EvidenceItem.create(
            evidence_type=EvidenceType.PUBLICATION,
            title=title,
            url=url,
            asset_slug=asset_slug,
            provenance=provenance,
            content_text=full_text,
            abstract=abstract,
            metadata=metadata,
        )

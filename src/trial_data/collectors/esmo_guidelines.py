"""ESMO clinical practice guidelines collector.

Searches PubMed for ESMO guideline publications relevant to an asset's
indication, fetches article metadata and, when available, downloads the
full-text PDF from open-access sources (ESMO Open / Annals of Oncology).
"""

import json
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from typing import Any

from rich.console import Console

from trial_data.models.asset import Asset
from trial_data.models.evidence import EvidenceItem, EvidenceType, PublicationMetadata
from trial_data.models.provenance import ContentHash, Provenance, RawFetch
from trial_data.utils.http import HttpClient
from trial_data.utils.rate_limiter import RateLimit

PUBMED_API_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

console = Console()


class ESMOGuidelinesCollector:
    """
    Collector for ESMO clinical practice guideline publications.

    Strategy:
    1. Search PubMed E-utilities for ESMO guideline papers matching the
       asset's indication (or therapeutic area as fallback).
    2. Fetch article metadata via efetch XML.
    3. When a DOI or PMC link points to an open-access PDF, download it.

    Yields two types of RawFetch per guideline found:
    - source_type="esmo_guideline"      — article metadata as JSON
    - source_type="esmo_guideline_pdf"  — PDF binary content (when available)

    Rate limit: reuses PubMed rate limit (3 req/sec without API key).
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

    def __enter__(self) -> "ESMOGuidelinesCollector":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # Broader indication terms for cross-indication guideline search
    _INDICATION_EXPANSIONS: dict[str, list[str]] = {
        "nsclc": ["non-small cell lung cancer", "lung cancer", "EGFR", "ALK"],
        "sclc": ["small cell lung cancer", "lung cancer"],
        "melanoma": ["melanoma", "skin cancer", "BRAF"],
        "breast cancer": ["breast cancer", "HER2", "triple negative"],
        "colorectal cancer": ["colorectal", "colon cancer", "rectal cancer"],
        "prostate cancer": ["prostate cancer", "castration resistant"],
        "renal cell carcinoma": ["renal cell", "kidney cancer"],
        "bladder cancer": ["urothelial", "bladder cancer"],
        "ovarian cancer": ["ovarian cancer", "epithelial ovarian"],
        "gastric cancer": ["gastric cancer", "gastro-oesophageal"],
        "pancreatic cancer": ["pancreatic cancer", "pancreas"],
        "head and neck cancer": ["head and neck", "squamous cell"],
        "cll": ["chronic lymphocytic leukaemia", "CLL"],
        "multiple myeloma": ["multiple myeloma", "myeloma"],
    }

    def _build_search_queries(self, asset: Asset) -> list[str]:
        """Build PubMed search queries for ESMO guidelines.

        Searches for:
        1. Primary indication guidelines (all historical versions)
        2. Related indication guidelines (for cross-indication context)
        3. Drug-class-relevant guidelines
        4. Drug-specific guideline mentions
        """
        queries: list[str] = []
        searched_terms: set[str] = set()

        def _add_indication_queries(indication: str) -> None:
            """Add queries for one indication with historical date ranges."""
            if indication.lower() in searched_terms:
                return
            searched_terms.add(indication.lower())

            # All-time query (catches all versions)
            queries.append(
                f'"ESMO" AND "clinical practice guideline"[Title] '
                f'AND "{indication}"[Title/Abstract]'
            )
            # Broader variant
            queries.append(
                f'"ESMO" AND ("clinical practice guideline" OR '
                f'"clinical practice guidelines" OR "ESMO guidelines") '
                f'AND "{indication}"[Title/Abstract]'
            )

            # Historical date ranges to ensure we get older versions
            for date_range in [
                ("2005/01/01", "2012/12/31"),
                ("2013/01/01", "2017/12/31"),
                ("2018/01/01", "2022/12/31"),
                ("2023/01/01", "2030/12/31"),
            ]:
                queries.append(
                    f'"ESMO" AND "guideline" '
                    f'AND "{indication}"[Title/Abstract] '
                    f'AND ("{date_range[0]}"[Date - Publication] : '
                    f'"{date_range[1]}"[Date - Publication])'
                )

        # Primary indication
        if asset.indication:
            _add_indication_queries(asset.indication)

            # Expanded terms for this indication
            key = asset.indication.lower()
            for expanded in self._INDICATION_EXPANSIONS.get(key, []):
                _add_indication_queries(expanded)

        # Cross-indication: drug class guidelines
        drug_classes = getattr(asset, "drug_class_names", []) or []
        for cls_name in drug_classes[:3]:
            if cls_name.lower() not in searched_terms:
                searched_terms.add(cls_name.lower())
                queries.append(
                    f'"ESMO" AND ("clinical practice guideline" OR '
                    f'"guidelines") AND "{cls_name}"[Title/Abstract]'
                )

        # Drug target guidelines (e.g., "EGFR" guidelines)
        target = getattr(asset, "drug_target", None)
        if target and target.lower() not in searched_terms:
            searched_terms.add(target.lower())
            queries.append(
                f'"ESMO" AND "guideline" '
                f'AND "{target}"[Title/Abstract]'
            )

        # Fallback: drug name
        if not queries:
            for name in asset.get_all_names()[:2]:
                queries.append(
                    f'"ESMO" AND "clinical practice guideline" '
                    f'AND "{name}"[Title/Abstract]'
                )

        return queries

    def _esearch(self, query: str, max_results: int = 20) -> list[str]:
        """Search PubMed and return a list of PMIDs."""
        url = f"{PUBMED_API_BASE}esearch.fcgi"
        params = {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": max_results,
            "sort": "date",
        }

        try:
            data, _provenance = self.client.fetch_json(url, params=params)
        except Exception as e:
            console.print(f"[yellow]Warning: PubMed esearch failed: {e}[/yellow]")
            return []

        result = data.get("esearchresult", {})
        return result.get("idlist", [])

    def _efetch_xml(self, pmids: list[str]) -> tuple[bytes, Provenance] | None:
        """Fetch full article records as XML for a list of PMIDs."""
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

    def _parse_articles_from_xml(self, xml_bytes: bytes) -> list[dict[str, Any]]:
        """Parse PubMed XML into a list of article dicts with guideline-relevant fields."""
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
        """Parse a single <PubmedArticle> element into a guideline article dict."""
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
        title = "".join(title_el.itertext()).strip() if title_el is not None else ""

        # Abstract
        abstract_parts = []
        abstract_el = article_el.find("Abstract")
        if abstract_el is not None:
            for text_el in abstract_el.findall("AbstractText"):
                label = text_el.get("Label", "")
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

        # DOI and PMCID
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
            "authors": authors[:10],
            "journal": journal,
            "doi": doi,
            "publication_date": pub_date_str,
            "source": "ESMO",
            "document_type": "clinical_practice_guideline",
        }

    def _try_fetch_pdf(
        self,
        doi: str | None,
        pmcid: str | None,
    ) -> tuple[bytes, Provenance] | None:
        """Attempt to fetch a full-text PDF for a guideline article.

        Tries PMC first (via efetch), then the DOI redirect to publisher.
        Returns (pdf_bytes, provenance) or None.
        """
        # Try PMC OA full text PDF
        if pmcid:
            pmc_pdf_url = (
                f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/pdf/"
            )
            try:
                time.sleep(0.5)  # Extra delay for PMC
                content, provenance = self.client.fetch(pmc_pdf_url)
                # Verify it looks like a PDF
                if content[:5] == b"%PDF-":
                    console.print(
                        f"[dim]Fetched PMC PDF for {pmcid} "
                        f"({len(content):,} bytes)[/dim]"
                    )
                    return content, provenance
            except Exception as e:
                console.print(
                    f"[dim]PMC PDF fetch failed for {pmcid}: {e}[/dim]"
                )

        # Try DOI-based PDF (Annals of Oncology / ESMO Open are often OA)
        if doi:
            doi_url = f"https://doi.org/{doi}"
            try:
                time.sleep(0.5)
                content, provenance = self.client.fetch(doi_url)
                if content[:5] == b"%PDF-":
                    console.print(
                        f"[dim]Fetched PDF via DOI for {doi} "
                        f"({len(content):,} bytes)[/dim]"
                    )
                    return content, provenance
            except Exception:
                pass

        return None

    def collect_for_asset(
        self,
        asset: Asset,
        max_per_query: int = 20,
        **kwargs: Any,
    ) -> Iterator[RawFetch]:
        """
        Collect ESMO guideline publications for an asset.

        Searches PubMed for ESMO clinical practice guidelines matching the
        asset's indication. For each guideline found, yields a metadata
        RawFetch (JSON) and optionally a PDF RawFetch.

        **kwargs accepts ``known_urls`` dict mapping URL to content hash for
        skipping previously downloaded content.
        """
        known_urls: dict[str, str] = kwargs.get("known_urls", {})
        seen_pmids: set[str] = set()

        queries = self._build_search_queries(asset)

        for query in queries:
            console.print(f"[dim]Searching PubMed for ESMO guidelines: {query[:80]}...[/dim]")

            # Step 1: esearch for PMIDs
            pmids = self._esearch(query, max_results=max_per_query)
            if not pmids:
                continue

            # Filter already-seen PMIDs
            new_pmids = [p for p in pmids if p not in seen_pmids]
            if not new_pmids:
                continue

            # Step 2: efetch article metadata
            result = self._efetch_xml(new_pmids)
            if result is None:
                continue

            xml_bytes, provenance = result
            articles = self._parse_articles_from_xml(xml_bytes)

            for article in articles:
                pmid = article.get("pmid")
                if not pmid or pmid in seen_pmids:
                    continue
                seen_pmids.add(pmid)

                article_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

                # Skip if already stored
                if article_url in known_urls:
                    continue

                # Yield metadata JSON
                content = json.dumps(article).encode("utf-8")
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
                    source_type="esmo_guideline",
                )

                # Attempt to fetch PDF
                doi = article.get("doi")
                pmcid = article.get("pmcid")
                pdf_result = self._try_fetch_pdf(doi, pmcid)

                if pdf_result is not None:
                    pdf_content, pdf_provenance = pdf_result
                    pdf_url = pdf_provenance.url

                    if pdf_url not in known_urls:
                        pdf_fetch_provenance = Provenance(
                            url=pdf_url,
                            fetched_at=pdf_provenance.fetched_at,
                            content_hash=ContentHash.from_bytes(pdf_content),
                            http_status=pdf_provenance.http_status,
                            content_type="application/pdf",
                        )

                        yield RawFetch(
                            provenance=pdf_fetch_provenance,
                            content=pdf_content,
                            source_type="esmo_guideline_pdf",
                        )

    def raw_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem | None:
        """Convert a parsed ESMO guideline article dict to EvidenceItem."""
        from datetime import datetime

        pmid = raw_data.get("pmid")
        title = raw_data.get("title", "Untitled ESMO Guideline")
        abstract = raw_data.get("abstract")
        authors = raw_data.get("authors", [])
        journal = raw_data.get("journal")
        doi = raw_data.get("doi")
        pmcid = raw_data.get("pmcid")
        pub_date_str = raw_data.get("publication_date")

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
            authors=authors[:10],
        )

        url = (
            f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            if pmid
            else provenance.url
        )

        return EvidenceItem.create(
            evidence_type=EvidenceType.PUBLICATION,
            title=title,
            url=url,
            abstract=abstract,
            metadata=metadata,
            asset_slug=asset_slug,
            provenance=provenance,
        )

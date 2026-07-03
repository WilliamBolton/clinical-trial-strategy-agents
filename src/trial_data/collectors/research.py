"""LLM-powered research collector for discovery and gap-filling."""

import hashlib
import json
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from rich.console import Console

from trial_data.collectors.search_backends import SearchBackend, create_search_backend
from trial_data.models.asset import Asset
from trial_data.models.evidence import EvidenceItem, EvidenceType
from trial_data.models.provenance import ContentHash, Provenance, RawFetch
from trial_data.models.research import (
    CollectionReport,
    ResearchExtractionResponse,
    ResearchFinding,
    SearchResult,
)

console = Console()

# Mapping from ResearchFinding.evidence_type strings to EvidenceType enum
EVIDENCE_TYPE_MAP: dict[str, EvidenceType] = {
    "publication": EvidenceType.PUBLICATION,
    "conference_abstract": EvidenceType.CONFERENCE_ABSTRACT,
    "press_release": EvidenceType.PRESS_RELEASE,
    "news_article": EvidenceType.NEWS_ARTICLE,
    "fda_document": EvidenceType.FDA_DOCUMENT,
    "fda_approval": EvidenceType.FDA_APPROVAL,
    "ema_document": EvidenceType.EMA_DOCUMENT,
    "sec_filing": EvidenceType.SEC_FILING,
    "patent": EvidenceType.PATENT,
    "other": EvidenceType.OTHER,
}

DISCOVERY_SYSTEM_PROMPT = """\
You are a clinical drug development research assistant. Your job is to find \
information about a drug's clinical development program that supplements existing data.

Today's date is {today}. Search for the most recent information available, \
but also include historical milestones if they are missing from the collected data.

You will be given:
1. A summary of data already collected (trials, evidence, sources that succeeded/failed)
2. Instructions to generate web search queries for discovering NEW information

Generate search queries that target information NOT already covered by the \
existing data sources. Focus on:
- Conference presentations and abstracts (ASCO, ESMO, AACR, etc.)
- Investor presentations and earnings call transcripts
- Regulatory advisory committee meetings
- Competitive landscape and comparator trials
- Real-world evidence studies
- Expert commentary and key opinion leader perspectives

IMPORTANT — generate a MIX of queries:
- Some WITH recent year filters (2024-{today_year}) for latest developments
- Some WITHOUT any year filter to find historical milestones, foundational \
  program decisions, and key regulatory events across the drug's entire history
- At least 3 queries should have NO year restriction

Return a JSON object with:
{{
  "queries": ["query 1", "query 2", ...],
  "rationale": "Brief explanation of what gaps these queries target"
}}

Generate 5-10 focused search queries. Each query should target a specific type \
of information gap."""

GAP_FILLING_SYSTEM_PROMPT = """\
You are a clinical drug development research assistant. Your job is to fill \
specific gaps in our data collection.

Today's date is {today}. Search for both current and historical information.

You will be given:
1. A summary of data already collected
2. Specific gaps where data sources returned no results or failed

Generate targeted web search queries to fill each gap. If a specific data \
source failed, try to find equivalent information through web search.

Return a JSON object with:
{{
  "queries": ["query 1", "query 2", ...],
  "rationale": "Brief explanation of which gaps each query targets"
}}

Generate 3-8 focused search queries, each targeting a specific gap."""

EXTRACTION_SYSTEM_PROMPT = """\
You are a clinical drug development research assistant. You are given web \
search results about a drug. Analyze each result and extract structured findings.

CRITICAL RULES:
1. You may ONLY cite URLs that appear in the search results provided below.
2. Do NOT invent, modify, or guess URLs. Use the exact URL from each search result.
3. If a search result is not relevant, set is_relevant to false.
4. Be factual and concise. Only include information actually present in the snippets.

For each relevant search result, extract:
- evidence_type: one of "publication", "conference_abstract", "press_release", \
"news_article", "fda_document", "fda_approval", "ema_document", "sec_filing", \
"patent", "other"
- is_relevant: true if the result contains useful information about the drug
- title: descriptive title for this finding
- summary: 2-3 sentence summary of the key information
- key_facts: list of specific facts extracted
- source_url: the EXACT URL from the search result (must match exactly)
- source_date: publication date if available (YYYY-MM-DD format)
- mentioned_nct_ids: any NCT IDs mentioned (e.g., NCT02151981)
- mentioned_drug_names: drug names mentioned

Return a JSON object with:
{
  "findings": [<list of findings>],
  "overall_assessment": "Brief summary of what was found",
  "suggested_followup_queries": ["query 1", ...]
}"""


class ResearchCollector:
    """
    Two-step LLM-powered research collector.

    Step 1: LLM generates search queries based on context (discovery or gap-filling).
    Step 2: Search backend executes queries, then LLM extracts structured findings.

    All findings are validated: source_url must match a URL from search results.
    """

    def __init__(
        self,
        search_backend: SearchBackend | None = None,
        search_backend_name: str = "openai",
        llm_provider: str = "openai",
        llm_model: str | None = None,
        max_search_results: int = 10,
        max_retries: int = 2,
    ):
        self.search_backend = search_backend or create_search_backend(search_backend_name)
        self.llm_provider = llm_provider
        self.llm_model = llm_model or self._default_model(llm_provider)
        self.max_search_results = max_search_results
        self.max_retries = max_retries
        self._cache: dict[str, Any] = {}

    @staticmethod
    def _default_model(provider: str) -> str:
        if provider == "anthropic":
            return "claude-sonnet-4-20250514"
        elif provider == "openai":
            return "gpt-5.4"
        return "claude-sonnet-4-20250514"

    def collect_for_asset(
        self,
        asset: Asset,
        report: CollectionReport | None = None,
        scenario: str = "discovery",
        max_per_query: int = 10,
    ) -> Iterator[RawFetch]:
        """
        Run the research pipeline and yield RawFetch objects.

        Args:
            asset: The drug asset to research.
            report: Collection report from prior data gathering.
            scenario: "discovery" or "gap_filling".
            max_per_query: Max search results per query.
        """
        if report is None:
            report = self._build_minimal_report(asset)

        # Step 1: Generate search queries via LLM
        console.print(f"[dim]Generating {scenario} search queries via LLM...[/dim]")
        queries = self._generate_queries(report, scenario)

        if not queries:
            console.print("[yellow]LLM generated no search queries.[/yellow]")
            return

        console.print(f"[dim]Generated {len(queries)} search queries[/dim]")
        for q in queries:
            console.print(f"[dim]  - {q}[/dim]")

        # Step 2: Execute searches
        all_results = self._execute_searches(queries, max_per_query)

        if not all_results:
            console.print("[yellow]No search results found.[/yellow]")
            return

        console.print(f"[dim]Found {len(all_results)} search results across all queries[/dim]")

        # Build URL allowlist from actual search results
        valid_urls = {r.url for r in all_results}

        # Step 3: LLM extracts structured findings from search results
        console.print("[dim]Extracting findings via LLM...[/dim]")
        findings = self._extract_findings(all_results, asset, report)

        # Step 4: Validate URLs — drop findings citing URLs not in search results
        validated = []
        rejected = 0
        for finding in findings:
            if finding.source_url in valid_urls:
                validated.append(finding)
            else:
                rejected += 1
                console.print(
                    f"[yellow]Rejected finding with invalid URL: "
                    f"{finding.source_url[:80]}[/yellow]"
                )

        if rejected:
            console.print(f"[yellow]Rejected {rejected} findings with hallucinated URLs[/yellow]")

        console.print(f"[dim]Producing {len(validated)} validated findings[/dim]")

        # Step 5: Convert to RawFetch objects
        for finding in validated:
            if not finding.is_relevant:
                continue
            yield self._finding_to_raw_fetch(finding, asset.slug)

    def search_only(
        self,
        asset: Asset,
        report: CollectionReport | None = None,
        scenario: str = "discovery",
        max_per_query: int = 10,
    ) -> tuple[list[str], list[SearchResult]]:
        """
        Run only the search step (no LLM extraction). For previewing what the search finds.

        Returns (queries, results).
        """
        if report is None:
            report = self._build_minimal_report(asset)

        queries = self._generate_queries(report, scenario)
        if not queries:
            return [], []

        results = self._execute_searches(queries, max_per_query)
        return queries, results

    def raw_to_evidence(
        self,
        raw_data: dict[str, Any],
        asset_slug: str,
        provenance: Provenance,
    ) -> EvidenceItem:
        """Convert raw research finding to EvidenceItem."""
        finding_data = raw_data.get("finding", {})

        evidence_type_str = finding_data.get("evidence_type", "other")
        evidence_type = EVIDENCE_TYPE_MAP.get(evidence_type_str, EvidenceType.OTHER)

        # Build content text from finding details
        summary = finding_data.get("summary", "")
        key_facts = finding_data.get("key_facts", [])
        content_parts = [summary]
        if key_facts:
            content_parts.append("\nKey facts:")
            content_parts.extend(f"- {fact}" for fact in key_facts)

        nct_ids = finding_data.get("mentioned_nct_ids", [])
        drug_names = finding_data.get("mentioned_drug_names", [])
        if nct_ids:
            content_parts.append(f"\nMentioned trials: {', '.join(nct_ids)}")
        if drug_names:
            content_parts.append(f"Mentioned drugs: {', '.join(drug_names)}")

        content_text = "\n".join(content_parts)

        return EvidenceItem.create(
            evidence_type=evidence_type,
            title=finding_data.get("title", "Research finding"),
            url=finding_data.get("source_url", provenance.url),
            asset_slug=asset_slug,
            provenance=provenance,
            content_text=content_text,
            abstract=summary[:500] if summary else None,
            matched_queries=["llm_research"],
        )

    def close(self) -> None:
        """Clean up resources."""
        self.search_backend.close()

    # -------------------------------------------------------------------------
    # Internal: query generation
    # -------------------------------------------------------------------------

    def _generate_queries(self, report: CollectionReport, scenario: str) -> list[str]:
        """Use LLM to generate search queries based on the collection report."""
        from datetime import date

        today = date.today().isoformat()
        today_year = str(date.today().year)

        if scenario == "gap_filling":
            system_prompt = GAP_FILLING_SYSTEM_PROMPT.format(
                today=today, today_year=today_year,
            )
            gaps = report.get_gaps()
            user_content = (
                f"## Collection Summary\n{report.get_summary()}\n\n"
                f"## Specific Gaps\n" + ("\n".join(f"- {g}" for g in gaps) if gaps else "None")
            )
        else:
            system_prompt = DISCOVERY_SYSTEM_PROMPT.format(
                today=today, today_year=today_year,
            )
            user_content = f"## Collection Summary\n{report.get_summary()}"

        cache_key = self._cache_key("queries", user_content, scenario)
        if cache_key in self._cache:
            return self._cache[cache_key]

        response_text = self._call_llm(system_prompt, user_content)
        queries = self._parse_queries_response(response_text)

        self._cache[cache_key] = queries
        return queries

    def _parse_queries_response(self, response_text: str) -> list[str]:
        """Parse the LLM's query generation response."""
        try:
            data = json.loads(self._extract_json(response_text))
            queries = data.get("queries", [])
            if isinstance(queries, list):
                return [q for q in queries if isinstance(q, str) and q.strip()]
        except (json.JSONDecodeError, KeyError, TypeError):
            console.print("[yellow]Failed to parse LLM query response[/yellow]")
        return []

    # -------------------------------------------------------------------------
    # Internal: search execution
    # -------------------------------------------------------------------------

    def _execute_searches(
        self, queries: list[str], max_per_query: int
    ) -> list[SearchResult]:
        """Execute all queries via the search backend, deduplicating by URL."""
        all_results: list[SearchResult] = []
        seen_urls: set[str] = set()

        for query in queries:
            try:
                results = self.search_backend.search(query, max_results=max_per_query)
                for r in results:
                    if r.url not in seen_urls:
                        seen_urls.add(r.url)
                        all_results.append(r)
            except Exception as e:
                console.print(f"[yellow]Search failed for '{query}': {e}[/yellow]")

        return all_results

    # -------------------------------------------------------------------------
    # Internal: finding extraction
    # -------------------------------------------------------------------------

    def _extract_findings(
        self,
        search_results: list[SearchResult],
        asset: Asset,
        report: CollectionReport,
    ) -> list[ResearchFinding]:
        """Use LLM to extract structured findings from search results."""
        # Format search results for the LLM
        results_text = self._format_search_results(search_results)
        user_content = (
            f"## Drug Information\n"
            f"Name: {asset.name}\n"
            f"Synonyms: {', '.join(asset.synonyms)}\n"
            f"Indication: {asset.indication or 'Not specified'}\n"
            f"Sponsor: {asset.sponsor.name}\n\n"
            f"## Search Results to Analyze\n{results_text}"
        )

        cache_key = self._cache_key("extraction", results_text, "extract")
        if cache_key in self._cache:
            return self._cache[cache_key]

        response_text = self._call_llm(EXTRACTION_SYSTEM_PROMPT, user_content)
        findings = self._parse_extraction_response(response_text)

        self._cache[cache_key] = findings
        return findings

    def _format_search_results(self, results: list[SearchResult]) -> str:
        """Format search results as text for the LLM prompt."""
        parts = []
        for i, r in enumerate(results, 1):
            parts.append(
                f"### Result {i}\n"
                f"URL: {r.url}\n"
                f"Title: {r.title}\n"
                f"Snippet: {r.snippet}\n"
                f"Domain: {r.source_domain}\n"
                f"Published: {r.published_date or 'Unknown'}\n"
            )
        return "\n".join(parts)

    def _parse_extraction_response(self, response_text: str) -> list[ResearchFinding]:
        """Parse the LLM's extraction response into ResearchFinding objects."""
        try:
            data = json.loads(self._extract_json(response_text))
            response = ResearchExtractionResponse(**data)
            return response.findings
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            console.print(f"[yellow]Failed to parse LLM extraction response: {e}[/yellow]")
            return []
        except Exception as e:
            console.print(f"[yellow]Unexpected error parsing extraction: {e}[/yellow]")
            return []

    # -------------------------------------------------------------------------
    # Internal: conversion to standard output format
    # -------------------------------------------------------------------------

    def _finding_to_raw_fetch(self, finding: ResearchFinding, slug: str) -> RawFetch:
        """Convert a validated ResearchFinding to a RawFetch."""
        # Wrap the finding data for storage
        data = {
            "finding": finding.model_dump(mode="json"),
            "source": "llm_research",
            "search_backend": self.search_backend.name(),
            "llm_model": self.llm_model,
            "extracted_at": datetime.utcnow().isoformat(),
        }
        content = json.dumps(data).encode("utf-8")

        provenance = Provenance(
            url=finding.source_url,
            fetched_at=datetime.utcnow(),
            content_hash=ContentHash.from_bytes(content),
            http_status=200,
            content_type="application/json",
        )

        return RawFetch(
            provenance=provenance,
            content=content,
            source_type="research",
        )

    # -------------------------------------------------------------------------
    # Internal: LLM call
    # -------------------------------------------------------------------------

    def _call_llm(self, system_prompt: str, user_content: str) -> str:
        """Call the LLM and return the response text."""
        if self.llm_provider == "anthropic":
            return self._call_anthropic(system_prompt, user_content)
        elif self.llm_provider == "openai":
            return self._call_openai(system_prompt, user_content)
        else:
            raise ValueError(f"Unknown LLM provider: {self.llm_provider}")

    def _call_anthropic(self, system_prompt: str, user_content: str) -> str:
        """Call Anthropic Claude API."""
        try:
            import anthropic
        except ImportError:
            raise ImportError(
                "anthropic package required. Install with: uv sync --extra llm"
            )

        client = anthropic.Anthropic()
        response = client.messages.create(
            model=self.llm_model,
            max_tokens=4096,
            temperature=0.0,
            system=system_prompt,
            messages=[{"role": "user", "content": user_content}],
        )

        # Extract text from response
        text_parts = []
        for block in response.content:
            if hasattr(block, "text"):
                text_parts.append(block.text)
        return "\n".join(text_parts)

    def _call_openai(self, system_prompt: str, user_content: str) -> str:
        """Call OpenAI API."""
        try:
            import openai
        except ImportError:
            raise ImportError(
                "openai package required. Install with: uv sync --extra llm"
            )

        client = openai.OpenAI()
        response = client.chat.completions.create(
            model=self.llm_model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        )

        return response.choices[0].message.content or ""

    # -------------------------------------------------------------------------
    # Internal: utilities
    # -------------------------------------------------------------------------

    @staticmethod
    def _extract_json(text: str) -> str:
        """Extract JSON from LLM response, handling markdown code blocks."""
        text = text.strip()
        # Handle ```json ... ``` blocks
        if "```json" in text:
            start = text.index("```json") + 7
            end = text.index("```", start)
            return text[start:end].strip()
        if "```" in text:
            start = text.index("```") + 3
            end = text.index("```", start)
            return text[start:end].strip()
        # Try the raw text as JSON
        return text

    @staticmethod
    def _cache_key(prefix: str, content: str, scenario: str) -> str:
        """Generate a cache key from content hash."""
        h = hashlib.sha256(f"{prefix}:{scenario}:{content}".encode()).hexdigest()[:16]
        return f"{prefix}_{h}"

    @staticmethod
    def _build_minimal_report(asset: Asset) -> CollectionReport:
        """Build a minimal CollectionReport when none is provided."""
        return CollectionReport(
            asset_slug=asset.slug,
            asset_name=asset.name,
            synonyms=asset.synonyms,
            indication=asset.indication,
            sponsor=asset.sponsor.name,
        )

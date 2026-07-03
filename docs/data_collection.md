# Data collection pipeline

> Engineering detail behind how the dataset was scraped and assembled.
> [`data.md`](data.md) covers what the dataset *is* (sources, splits, schema);
> this doc covers *how* it was built. A writing agent can use this as the
> source for a Methods § "Data construction" paragraph.

---

## 1. Per-program seed configuration

Collection is driven from a per-drug JSON config at `assets/{slug}/asset.json`.
Each config fixes:

* Canonical drug name + synonyms (brand, INN, internal codes — e.g. TAGRISSO,
  osimertinib, AZD9291).
* Sponsor identifiers: name, stock ticker, SEC CIK, alias list.
* Regulatory keys: `fda_application_number`, `ema_product_slug`.
* A list of `seed_queries` — `(source, query, filters)` tuples that tell each
  collector what to ask for. e.g. `(clinicaltrials, "osimertinib", sponsor=AstraZeneca)`.

For 47 drug programs we hand-curated these configs. Synonyms in particular
matter: a single drug appears in CT.gov as the brand name, in publications as
the INN, in early-stage SEC filings as a development code, and in patents under
yet another internal code. The synonyms list is what lets each collector find
all of these.

---

## 2. Twenty-one source collectors

Collection is implemented in `src/trial_data/collectors/` (19 top-level
collectors plus two backend helpers). Every collector inherits the same
contract: take an asset config, yield `RawFetch` objects with provenance
(URL, fetched-at timestamp, content-type, source-id), and honour a per-source
rate-limit and a `known_urls` skip-list.

| Domain | Source | Collector | Endpoint type | Notes |
|---|---|---|---|---|
| Trial registry | ClinicalTrials.gov | `clinicaltrials.py` | JSON API v2 | Trials by drug + sponsor; arms, eligibility, outcomes, references |
| | AACT | `aact.py` | PostgreSQL mirror | Used for the `result_references` table (CT.gov citations) |
| Regulatory | OpenFDA | `openfda.py` | JSON API | Approvals, labels, AE signals |
| | Drugs@FDA | `drugs_at_fda.py` | HTML + PDF | Clinical review PDFs + approval letters |
| | EMA catalogue | `ema.py` | HTML scrape | EU authorisation metadata |
| | EMA EPAR | `ema_epar.py` | PDF | Public assessment reports |
| | DailyMed | `dailymed.py` | XML (SPL) | US drug-label structured product labelling |
| | FDA designations | `fda_designations.py` | HTML scrape | Breakthrough / fast-track / orphan flags |
| Filings & finance | SEC EDGAR | `sec_edgar.py` | HTML + XBRL | 10-K, 10-Q, 6-K, 20-F full filings |
| | Stock prices | `stock_price.py` | yfinance API | Daily close for outcome stock-movement |
| Literature | OpenAlex | `openalex.py` | JSON API | Publication metadata + OA full text |
| | PubMed | `pubmed.py` | E-utilities | Article metadata + PMC full text |
| News | GDELT | `gdelt.py` | DOC v2 API | News & press release text |
| Commercial | CMS Part D | `cms.py` | Socrata API | Beneficiaries, claims, total spend |
| Epidemiology | SEER | `seer.py` | Pre-staged tables | US incidence, prevalence, 5y survival |
| Guidelines | ESMO | `esmo_guidelines.py` | HTML scrape | Recommended-therapy lists per disease |
| IP | PatentsView | `patentsview.py` | JSON API | Patent metadata (data.uspto.gov migration pending) |
| Chemistry | PubChem | `pubchem.py` | JSON API | Compound properties for MoA enrichment |
| Web search | Research | `research.py` | LLM web search (OpenAI / Tavily) | Used as a backstop for missing context |
| External datasets | CTO | `cto_loader.py` | HuggingFace dump | **Held out** — used only as eval benchmark, never in training |

The 21 collectors are orchestrated by a single CLI entry point — `trial-data
run-all <slug>` — but each is independently runnable for debugging.

### 2.1 Why this many sources

A single drug program leaves traces in different places at different stages:

* **Pre-Phase 1** patent filings, no CT.gov entry, no SEC mention.
* **Phase 1–2** CT.gov + early publications (PubMed / OpenAlex).
* **Phase 3 readout** SEC 8-K / 6-K, GDELT press, sponsor publications.
* **Approval** Drugs@FDA review PDF, FDA approval letter, EMA EPAR,
  DailyMed label.
* **Post-approval** quarterly SEC revenue, CMS claims, RWE publications.

A pipeline that only used one or two sources would systematically miss whole
phases of a program's life. The 22-source surface is intentional.

---

## 3. Rate-limiting and HTTP layer

Each collector uses a shared `HttpClient` (`src/trial_data/storage/http_client.py`)
with a per-source `RateLimit` policy
(`src/trial_data/utils/rate_limiter.py`). Policies are token-bucket-style with
both per-second and per-minute caps and a small burst allowance:

| Source | req / sec | req / min | burst |
|---|---:|---:|---:|
| ClinicalTrials.gov | 0.8 | 50 | 3 |
| SEC EDGAR | 2.0 | 100 | 5 |
| OpenAlex | 1.0 | 60 | 5 |
| GDELT | 0.5 | 30 | 2 |
| OpenFDA | 3.0 | 240 | 5 |
| PubMed | 3.0 | 180 | 3 |
| DailyMed | 1.0 | 30 | 2 |
| EMA | 1.0 | 30 | 2 |
| FDA PDF | 1.0 | 30 | 2 |
| ESMO | 0.5 | 20 | 2 |
| PubChem | 5.0 | 200 | 5 |
| Default | 1.0 | 60 | 3 |

These are conservative against each source's published or de facto limits and
were tuned over multiple full-pipeline runs to avoid 429 / 503 throttling.
On retry-able errors, the client uses bounded exponential back-off.

---

## 4. Immutable, content-addressed raw storage

Every byte fetched is written to an immutable file under
`data/raw/{slug}/{YYYY-MM-DD}/{source_type}/{sha256_hash}.json`
(implementation: `src/trial_data/storage/raw.py`, `RawStorage.store`).

Two properties matter for reproducibility:

1. **Content-addressing.** The filename is `sha256(content).hexdigest()`. If
   the same FDA review PDF is fetched twice, it lands at the same path; the
   second write is a no-op. This gives byte-level dedup for free across
   sponsors that share documents (e.g., a drug class label cited by multiple
   programs).
2. **Date partitioning.** The intermediate `YYYY-MM-DD` segment is the
   *fetch* date, not the *publication* date. Re-running the pipeline a year
   later writes a new partition; nothing in the original is mutated. The
   benchmark's "as of" semantics (state at time *t*) is therefore independent
   of when the data was scraped.

Each `.json` wrapper contains the raw bytes (base64-encoded for binary
content) plus full provenance: source URL, fetch timestamp, content-type, and
the `RawFetch` provenance record. Nothing about the actual content is parsed
or normalised at this stage.

---

## 5. Smart-skip URL index

Re-running collection on a drug already in storage would otherwise re-fetch
hundreds of URLs. Before issuing any HTTP request, each collector consults
a per-program URL index at `data/cache/url_index/{slug}.json`
(`RawStorage.build_url_index`), which maps every URL ever fetched for that
program to its content-hash storage path. URLs already in the index are
skipped entirely — no HTTP request is made.

This is what makes the pipeline cheap to keep current: the marginal cost of a
re-run is one HTTP HEAD-equivalent per genuinely new URL, not the full
historical traffic. OpenAlex maintains an additional per-program seen-IDs
cache (`data/cache/openalex_seen_ids/{slug}.json`) because the OpenAlex search
endpoint paginates by relevance rather than ID.

---

## 6. Parsing — from raw bytes to structured records

After collection, raw fetches are normalised into Pydantic v2 models in
`src/trial_data/models/`:

* **`TrialNormalized`** — flattened CT.gov record with arms, eligibility,
  outcome measures, dates, references.
* **`EvidenceItem`** — every regulatory document (FDA review PDF, EMA EPAR,
  SEC filing, label, publication) with extracted text, metadata, and source
  URL. Text extraction is source-specific:
  * FDA PDFs / EMA EPAR PDFs: `pdfminer.six` for layout-aware text.
  * SEC filings: HTML stripping with section anchors preserved.
  * DailyMed: SPL XML structure parsed to keep ingredient / dosage / clinical
    sections separable.
  * PubMed: PMC NXML to plain text where OA full text exists, else abstract
    only.
* **`DocumentNode`** / **`TrialNode`** — graph nodes used by downstream
  builders.
* **`RevenueEntry`** — `{period, revenue_usd, geography, product, currency}`
  per drug per quarter, extracted from SEC filings by an LLM-based
  `RevenueExtractor` (`src/trial_data/agents/revenue_extractor.py`) that
  emits structured JSON from the parsed filing text. The extractor is
  prompted to disambiguate parent vs subsidiary reporting and to attribute
  revenue to a specific product when the filing aggregates.

Normalisation is run via `trial-data refresh-nodes <slug>` and writes to
`data/derived/{slug}/`. The same step builds per-trial competitive snapshots
(`snapshots/trial_start_NCT*.json`): for each sponsor trial start date we
slice the indication-relevant CT.gov universe to that date and record
competitor trials, indication alternatives, prior approvals, and SEER
incidence — all evaluated as-of the trial's start, with no leakage from later
events.

---

## 7. FDA approval → pivotal trial linkage

The reward signal needs to know which CT.gov trial(s) supported each FDA
approval. We solve this with a hybrid linker
(`src/trial_data/eval/approval_linker.py`):

1. **NCT regex.** Match `NCT[0-9]{8}` directly inside the FDA review PDF text.
2. **Acronym map.** Build a `{acronym: [nct_ids]}` index from CT.gov
   `brief_title` and `acronym` fields, then look up acronym mentions in the
   review (e.g., `KEYNOTE-024 → NCT02142738`). Compound and casing variants
   are handled (`KEYNOTE-024`, `KEYNOTE 024`, `keynote024`).
3. **Sponsor-scoped fallback.** When the review PDF is too noisy, fall back
   to the sponsor's CT.gov trials with phase ≥ 3 in the approved indication
   within a window before the approval date.

The output (`ApprovalRecord` per approval) is what makes the reward
attributable to specific decision windows: an approval contributes its
weight to the window in which the linked pivotal trial *started*, not the
window in which the approval letter was issued.

---

## 8. Strategic-edge agentic pipeline

Although the temporal-RL benchmark in this paper does not use lineage edges,
the same data substrate supports a separate four-phase agentic lineage builder
(`src/trial_data/agents/agentic_lineage.py`, `build_lineage`):

1. **Phase 1 — Document evidence.** A sub-agent (`gpt-5.4`,
   `reasoning=high`) reads every multi-trial document (FDA review, EMA EPAR,
   SEC filing) in full and answers, per trial-pair, whether the document
   describes a strategic connection. Per-document readings are cached.
2. **Phase 2 — Web search.** For sponsor trials that look orphan after
   Phase 1, the agent runs targeted web searches (OpenAI search / Tavily
   backends) to find missing rationale.
3. **Phase 3 — Strategic inference.** Three parallel `gpt-5.4` calls see all
   sponsor-trial summaries and propose cross-program connections from program
   structure alone — catches links that documents don't explicitly state.
4. **Phase 4 — Holistic review.** An orchestrator LLM reviews every Phase 1–3
   finding and assembles the final edge list, with the option to read
   additional documents on demand.

All phases are content-hash-cached: re-runs on unchanged inputs cost zero
LLM tokens. The pipeline is included in this codebase because it produced the
property-graph used in the original lineage paper; the temporal benchmark
treats the trial set as edge-free and is independent of these outputs.

---

## 9. Pipeline orchestration

A single command runs the whole pipeline for a program:

```bash
trial-data run-all <slug> --include-cto
```

`run-all` orchestrates: `collect` → `research` (LLM web search backstop) →
`refresh-nodes` (parse + normalise + build snapshots) → `extract-revenue`
(SEC filings → quarterly revenue) → `eval-cto` (held-out CTO benchmark
linking). Each step is independently re-runnable, all caches are
content-hash keyed, and a re-run on already-collected data finishes in
~minutes per program rather than the ~hours of the cold run.

---

## 10. Engineering scale

Measured on the current corpus (45 programs with built derived graphs, 47
programs configured in total):

* **Raw fetches:** 31,737 stored fetches across the 21 sources.
* **Raw storage footprint:** 3.6 GB on disk (after content-hash dedup;
  PDFs and SEC HTML dominate the tail).
* **Trial nodes (graph):** 9,400 across the 45 built programs — sponsor
  trials, comparator trials, and competitor-landscape trials combined.
* **Document nodes (graph):** 1,378 regulatory / publication documents with
  extracted text used by downstream LLM agents and by the L3 tool baseline.
* **Strategic edges (graph):** 2,021 lineage edges produced by the agentic
  pipeline. Not used by the temporal RL benchmark; produced for the
  separate lineage paper.

The collection effort itself was substantially driven by per-source quirks:
authentication for SEC EDGAR, paginated DOC v2 calls for GDELT, retry logic
around AACT downtime, structural parsing of EMA EPAR PDFs (which have
sponsor-author-specific layouts), and resolution of the long tail of
sponsor-name aliases (e.g., Genentech vs Roche vs F. Hoffmann-La Roche).
None of this is novel research, but it is what allows the eventual benchmark
to be built from primary sources rather than from a pre-curated
intermediate dataset.

---

## 11. What a Methods paragraph could say

A 6-8 sentence paragraph could be assembled from the above:

> *We assembled the benchmark from 21 public-source collectors covering
> trial registries (ClinicalTrials.gov, AACT), regulatory documents
> (Drugs@FDA reviews, EMA EPARs, OpenFDA, DailyMed, FDA designations),
> sponsor financial filings (SEC EDGAR 10-K / 10-Q / 6-K / 20-F), market
> signals (CMS Part D claims, daily stock prices), literature (OpenAlex,
> PubMed), news (GDELT), guidelines (ESMO), patents (PatentsView), and
> chemistry (PubChem). Each collector is rate-limited per its source's
> published policy and writes immutable, content-addressed raw fetches
> (SHA-256-keyed) under per-program / per-fetch-date partitions, with a
> URL-level dedup index to make re-collection cheap. From the raw bytes we
> derive Pydantic-validated `TrialNormalized` records, document text via
> source-specific parsers (`pdfminer.six` for FDA / EMA PDFs, HTML
> extraction for SEC filings, SPL XML for DailyMed), per-trial competitive
> snapshots evaluated as-of each trial's start date, and structured
> quarterly-revenue entries extracted from SEC filings by an LLM-based
> `RevenueExtractor`. FDA approvals are linked to pivotal CT.gov trials by
> NCT-ID regex plus a sponsor-scoped trial-acronym map applied to review
> PDFs (`approval_linker.py`). For 45 built drug programs (47 configured),
> the resulting raw corpus is 31,737 stored fetches (3.6 GB after
> content-hash dedup), yielding 9,400 trial nodes and 1,378 regulatory /
> publication document nodes with extracted text — the substrate from
> which decision windows and reward signals are constructed.*

The agent should adapt this to the host paper's voice and citation style;
this version is dense by design so a writer can shorten without losing
specifics.

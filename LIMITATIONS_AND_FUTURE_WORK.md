# Trial Timelines - Limitations, Future Work & Architecture Decisions

> Updated March 2026

## Current Limitations

### Data & Coverage

1. **Single drug only** - The lineage builder has been tested on TAGRISSO only. The `build-lineage` CLI command works for any asset slug, but edge classification heuristics have not been validated on other drugs.

2. **Limited evidence integration** - Only ~30 evidence items collected for TAGRISSO. The lineage graph does not yet incorporate SEC filing data, publications, or press releases to enrich edge rationale.

3. **Regulatory milestone edges incomplete** - FDA approvals and EMA authorizations are captured as milestone nodes in the graph, but `indication_expansion` edges between sequential regulatory milestones (e.g., 2L approval → 1L approval) are not yet implemented.

4. **Sponsor filtering is coarse** - Filtering to a single sponsor (e.g., AstraZeneca) removes investigator-initiated trials and collaborative studies that may be strategically relevant.

### Lineage Inference

5. **Heuristic edges have noise from data quality** - The 4-tier system (acronym families → same drug → org prefix → phase progression) with multi-label classification produces defensible edges for well-annotated trials. However, ClinicalTrials.gov data quality issues cause false positives:
   - AURA3 lists `"Anticancer Treatment"` as its condition (generic, doesn't match NSCLC) → spurious `new_indication` tag
   - AURA3 has `"Chemotherapy"` mapped to its experimental arm in ClinicalTrials.gov (it's actually the comparator) → spurious `combination_study` tag
   - Some trials lack proper arm/intervention annotations, limiting combination detection accuracy

6. **Nearest-predecessor constraint limits strategic edges** - Tier 1.5 (same drug) connects each trial to its nearest temporal predecessor per treatment setting. This means strategically important edges like FLAURA→ADAURA may not be created if a closer trial exists (e.g., a PK study starts between them). LLM validation is needed to identify edges that heuristic proximity misses.

7. **No LLM-assisted lineage yet** - The `inferred_by` field supports `"llm"` values and the infrastructure for LLM calls exists (see `research.py`), but no LLM edge validation or proposal is implemented. This is the most critical next step.

8. **No evidence-backed edges** - Edges are inferred from phase, timing, and indication overlap. They are not yet grounded in specific publications, press releases, or SEC disclosures that document the actual decisions.

### Trial Data Completeness

9. **No trial duration in lineage** - Duration data exists in normalized trials (`primary_completion_date`, `completion_date`) but is not surfaced in the lineage graph.

### Visualization

10. **No visualization** - The lineage graph and events are stored as JSON. No visualization (HTML, D3, or frontend) is currently implemented.

### Data Model

11. **Not SQL-ready** - Current JSON-file storage works for prototyping but is not structured for relational queries or production deployment.

12. **No schema versioning strategy** - The `schema_version: "1.0.0"` field exists but there is no migration path.

### Reward & Credit Assignment (RL decision agent)

13. **Reward is window-level, not trial-level — credit assignment is coarse.** The reward (`eval/reward.py`) is computed per 6-month *window* (a bucket of ~6 concurrent trials), not per trial. A window's reward is dominated by FDA approval-linkage (+2.0 per cited trial), with only a small additive failure penalty (−0.3/failed trial), and the RW-BC training weight is clipped to `[0.1, 3.0]` so it can never go negative. Consequence: **a failed strategic trial inside a commercially successful program inherits that program's high reward.** Worked example — CheckMate-026 (NCT02041533, BMS's 1L NSCLC all-comers bet that *failed*) sits in opdivo window `temporal_2014-03-04_6m`, which nets `total_reward≈55.8` and the *maximum* RW-BC weight `3.0`; its failure is invisible to training. The model is therefore never told CheckMate-026 was a mistake. *Trying to fix:* a trial-level prototype (`scripts/proto_trial_level_reward.py`) recomputes reward per trial (per-trial approval-linkage `+2.0`; failure `−1.0`) and flips CheckMate-026 from weight `3.0` → `0.10` (floor), surfacing 28 previously-absorbed opdivo failures as negative signal. *Open problem:* revenue and patient-reach rewards are program-level and not attributable to a single trial — so a full trial-level reward needs an attribution model, and moving the RL state/action granularity from window to single-trial.

14. **Learned reward does not fix credit assignment.** Both the IRL/regression reward and the IQL/AWR offline-RL advantage operate on the same *window-level* state and window-aggregated action features (`eval/irl_reward.py:featurize_action` collapses a window's trial list to counts). So a learned reward inherits the same blind spot — its value is learning the failure *weighting* from data rather than hand-setting it, not assigning trial-level credit. The binding constraint is **granularity, not hand-vs-learned.**

15. **Reward is associational, not causal.** Reward components correlate trials with downstream approvals/revenue but do not isolate the causal contribution of a specific decision; counterfactual credit (what *would* have happened under a different strategy) needs a clinical-development simulator (planned).

---

## Relationship Identification Methods

The 4-tier heuristic system implements methods A and B below. Methods C–E remain future work.

### A. Direct Evidence (high confidence) — Partially Implemented

- **Shared acronym families** ✓ — Tier 1 (confidence ~0.85). AURA/AURA2/AURA3 share base "aura".
- **Shared org study ID prefix** ✓ — Tier 2 (confidence ~0.60–0.75). D5160C00001/D5160C00007 share prefix "D5160C".
- **ClinicalTrials.gov "Related Studies"** — Not yet used.
- **Shared publications / references** — OpenAlex data collected but not used for edge inference.
- **FDA approval packages** — Not yet parsed for trial relationships.

### B. Structural Signals (medium confidence) — Partially Implemented

- **Same drug intervention** ✓ — Tier 1.5 (confidence ~0.55). Connects trials sharing the asset drug with phase progression or different treatment settings.
- **Treatment setting detection** ✓ — Regex-based inference: adjuvant, neoadjuvant, maintenance, locally_advanced, metastatic_2l_plus, metastatic_1l.
- **Combination trial detection** ✓ — Experimental arm analysis for non-asset, non-placebo drugs.
- **Condition similarity** ✓ — Token-based Jaccard similarity replacing drug-specific regex.
- **Phase progression with time constraints** ✓ — Tier 3 (confidence ~0.40) with phase-appropriate temporal windows.
- **Eligibility criteria overlap** — Not yet implemented.
- **Enrollment size progression** — Not yet implemented.

### C. External Data Sources — Not Implemented

- **SEC filings (10-K pipeline tables)** — Collectors exist but not used for edge inference.
- **Press releases** — GDELT collector exists but not integrated with lineage.
- **Conference abstracts** — Not collected.
- **EMA assessment reports** — Collector exists but not parsed for relationships.

### D. LLM-Assisted Inference — Not Implemented (Next Priority)

- **LLM edge validation** — Validate/reject heuristic edges, adjust confidence, generate rationale.
- **LLM edge proposal** — Identify missing edges between unconnected trials.
- **LLM root trial identification** — Identify the first-in-human study for a drug.
- **LLM rationale generation** — Generate human-readable explanations grounded in trial data.

### E. Graph-Based Inference — Not Implemented

- **Citation network analysis** — OpenAlex data exists but not used for citation-based edge inference.
- **Co-occurrence in SEC filings** — Not implemented.
- **Community detection** — Not implemented.

---

## Edge Type Taxonomy

### Trial-to-trial edges (in `lineage.json`)

Each edge has a `lineage_type` (primary, highest-priority type) and `edge_tags` (all applicable types). A single edge can have multiple tags.

| Type | Description | Example |
|------|-------------|---------|
| `phase_progression` | Target is a higher phase | AURA (P1/2) → AURA3 (P3) |
| `combination_study` | Target adds combination drugs | FLAURA → FLAURA2 (adds chemo) |
| `new_indication` | Different treatment setting or disease | FLAURA (1L metastatic) → ADAURA (adjuvant) |
| `geographic_expansion` | Same design, new regions | |
| `confirmatory` | Same phase/disease/setting (default) | |

Priority order: `phase_progression` > `combination_study` > `new_indication` > `geographic_expansion` > `confirmatory`

### Milestone-to-milestone edges (in `graph.json`) — Planned

| Type | Description | Example |
|------|-------------|---------|
| `indication_expansion` | Sequential regulatory approvals | FDA 2L approval → FDA 1L approval |

### Reserved types (defined in enum, not yet used by heuristics)

`dose_expansion`, `pivotal_followup`, `biomarker_refinement`

---

## Evaluation Strategy

### Approach: Drug-Level Holdout

Use 5 drugs for system development, 5 different drugs for evaluation. The evaluation drugs' ground truth is only used for scoring, never for tuning.

### Ground Truth Sources

- **FDA Clinical Review documents** (Drugs@FDA, e.g., NDA 208065 for TAGRISSO) — explicitly list every trial that supported approval with relationships and evidence chains.
- **EMA Assessment Reports (EPAR)** — detailed program summaries with strategic rationale.
- **Published development program reviews** — Nature Reviews Drug Discovery, Clinical Pharmacology & Therapeutics.
- **Company pipeline presentations** — investor day slides with development timeline graphics.

### Evaluation Tiers

**Tier 1: Edge existence** (does the system find the correct connections?)
- Ground truth: For holdout drug X, extract all pairs of trials with a direct strategic relationship from FDA/EMA docs.
- Metrics: Precision, Recall, F1.
- Example: System predicts AURA→FLAURA. Ground truth confirms. True positive.

**Tier 2: Edge type classification** (does it understand why trials are connected?)
- Given a correctly identified edge, did the system classify it correctly (`phase_progression` vs `new_indication` vs `combination_study`)?
- Metrics: Classification accuracy, confusion matrix across edge types.

**Tier 3: Rationale quality** (is the explanation accurate and specific?)
- Given a correct edge with correct type, how good is the rationale?
- Metrics: LLM-as-judge scoring (1-5) for accuracy and specificity, or human review.

**Tier 4: Graph structure** (does the overall topology match?)
- Root identification, number of connected components, graph depth.
- Metric: Graph edit distance between predicted and ground truth graphs.

### Contamination Prevention

- **System uses**: ClinicalTrials.gov metadata, SEC filings, publications, press releases.
- **Eval set uses**: FDA Clinical Review documents, EMA EPARs (answer key, never seen by system for eval drugs).

### Implementation Plan

**Ground truth format:** JSON file per drug at `eval/ground_truth/<slug>.json`:

```json
{
  "asset_slug": "tagrisso",
  "source": "manual_curation",
  "source_documents": ["FDA NDA 208065 Clinical Review"],
  "edges": [
    {
      "source_nct_id": "NCT01802632",
      "target_nct_id": "NCT02151981",
      "lineage_type": "phase_progression",
      "rationale": "AURA P1/2 -> AURA3 P3 confirmatory in T790M+ NSCLC"
    }
  ]
}
```

**Tagrisso ground truth (~7 core edges):**
1. AURA (NCT01802632) → AURA2 (NCT02094261): `phase_progression`
2. AURA → AURA3 (NCT02151981): `phase_progression`
3. AURA → FLAURA (NCT02296125): `new_indication` (2L → 1L)
4. AURA2 → ASTRIS (NCT02474355): `confirmatory`
5. FLAURA → FLAURA2 (NCT04035486): `combination_study`
6. FLAURA → ADAURA (NCT02511106): `new_indication` (metastatic → adjuvant)
7. FLAURA → LAURA (NCT03521154): `new_indication` (metastatic → maintenance)

**Scorer:** `EdgeScorer` class computing P/R/F1 at edge-existence level (Tier 1), then type accuracy on true-positive edges (Tier 2).

**CLI command:** `trial-data eval-lineage <slug> --ground-truth-path <path>`

**Practical starting point:**
1. Manually curate Tagrisso ground truth from FDA Clinical Review (NDA 208065).
2. Start with Tier 1 only (edge existence P/R/F1).
3. Add Tier 2 (type classification) once Tier 1 is working.
4. Expand to 2–3 more drugs with FDA approvals.

---

## Future Work

### Next Steps — LLM Edge Validation

- **`LLMLineageValidator`** — New class in `builders/llm_lineage.py` following `research.py` patterns (lazy imports, dual provider, JSON extraction, content-addressed caching via `StorageLayout.extraction_cache_dir("lineage")`).
- **Two-step process:** (1) Validate existing heuristic edges (confirm/reject, adjust confidence, generate rationale), (2) Propose new edges for unconnected trials.
- **CLI integration:** `trial-data build-lineage <slug> --use-llm --llm-provider anthropic`
- **Output models:** `LLMEdgeValidation` and `LLMEdgeProposal` in `models/extraction.py`.
- **Caching:** Cache key = hash of (trial pair summary, prompt template, model_id). Re-running with same data + model is free.
- **Evaluation:** Run `eval-lineage` before and after LLM to measure improvement.

### Remaining Lineage Improvements

- **Add trial duration to lineage nodes** — Surface `primary_completion_date` and `completion_date` for program pacing visibility.
- **Fix orphan nodes** — Ensure all trials have at least one incoming edge (except root).
- **Batch processing** — `build-lineage-batch` for processing multiple drugs in one run.

### LLM-Assisted Enrichment

- **Contextual snapshot extractor** — LLM-based snapshots of the competitive, regulatory, and epidemiological landscape at key development timepoints.
- **Evidence-grounded edges** — Link SEC filings, publications, and press releases to specific edges as supporting evidence.

### Data Access & LLM Compatibility

- **API / MCP server** — Serve dataset via API or MCP for LLM agent access to program timelines.
- **Chunking strategy** — Context-window-friendly data retrieval (single trial + edges, or phase summary).

### Production Deployment & Storage

- **Supabase / PostgreSQL backend** — Migrate from JSON-file storage to hosted relational database.
- **Abstract storage layer** — `storage/` supporting both local JSON (dev) and Supabase (prod).

### Expanded Data Sources

**Implemented:** ClinicalTrials.gov, SEC EDGAR, OpenAlex, GDELT, OpenFDA, PubMed, DailyMed, EMA, PatentsView, PubChem, LLM-powered web research.

**Future:**
- **FDA Clinical Review extraction** — Parse Drugs@FDA approval packages for structured trial relationships.
- **EMA EPAR extraction** — Parse assessment reports for program summaries.
- **Competitor tracking** — Parallel development programs for competing drugs.
- **Cross-source entity resolution** — Dedup/merge evidence from overlapping sources.

### Visualization (Litmaps-Inspired)

- **Interactive graph exploration** — Click to discover connected trials, iteratively expand.
- **Customizable axes** — Toggle Y-axis between phase, enrollment size, indication.
- **Overlapping maps** — Compare two drugs' development programs side by side.
- **Edge-type filtering** — Show/hide specific relationship types.
- May move to a separate frontend repo (React/Next.js) once an API exists.

### Trial Outcome Data (Visualization & RL Critical Path)

Currently trials store outcome *definitions* (e.g., "Progression Free Survival") but not actual *results* (e.g., "PFS 18.9 months, HR 0.46, p<0.001"). This is the highest-priority data gap for both visualization (coloring nodes by efficacy) and RL training (reward signals).

**What's needed on each trial node:**
- Efficacy results: response rates, PFS/OS medians, hazard ratios, p-values
- Safety signals: grade 3+ AE rates, discontinuation rates
- Regulatory outcome: approved/rejected, priority review, breakthrough designation

**Sources:**
- **Publications** — Extract from OpenAlex/PubMed full-text or abstracts. LLM extraction from abstract text into structured fields (existing `OutcomeExtractor` infrastructure).
- **ClinicalTrials.gov results** — The API returns structured results for completed trials with `results_first_posted`. Need a results-specific collector pass.
- **FDA Clinical Review documents** — Drugs@FDA approval packages contain detailed efficacy/safety tables. Requires PDF parsing + LLM extraction.

### Commercial & Market Outcome Data (RL Reward Signals)

No commercial data currently collected. Required for RL reward signals and understanding program success.

**What's needed:**
- Annual/quarterly revenue by drug (from 10-K/10-Q filings)
- Number of patients treated / prescriptions (from earnings calls, analyst reports)
- Market share vs competitors
- Pricing and reimbursement milestones (NICE, CMS decisions)

**Sources:**
- **SEC EDGAR** — Collector exists but returned 0 items for Tagrisso (AstraZeneca files as 20-F, not 10-K). Fix: search by CIK/ticker, handle 20-F filings for non-US companies. Extract revenue tables from filing text.
- **Earnings call transcripts** — Available via SEC EDGAR (8-K) or third-party APIs. LLM extraction of drug-specific revenue figures.
- **Annual reports** — Company websites. PDF parsing + LLM extraction.
- **IQVIA / Symphony Health** — Third-party prescription data (paid, not public).

### Decision Context & Competitive Landscape (RL State Variables)

For RL training, the system needs to capture the *state* at each decision point — what information was available when a trial was initiated.

**What's needed:**
- Competitor pipeline status at each timepoint (which competing drugs were in what phase)
- Regulatory landscape (guideline changes, new biomarker discoveries)
- Unmet medical need signals (epidemiology data, treatment gaps)
- Internal program readouts (interim analyses, DSMB recommendations)

**Sources:**
- **ClinicalTrials.gov** — Competitor trials can be collected by indication (not just by drug). Snapshot competitor phases at each trial start date.
- **FDA guidance documents** — Available via FDA website, mark regulatory landscape changes.
- **Conference abstracts** — ASCO, ESMO, AACR. Not currently collected.
- **LLM-powered web research** — `research.py` collector can gather competitive intelligence from public sources. Generate landscape snapshots at key timepoints.

### RL Training Data Format

Target format for offline RL: `(state, action, next_state, reward)` tuples where:
- **State** = snapshot of program + competitive landscape at time `t` (trials completed, results available, approvals held, competitor status)
- **Action** = next trial initiated (phase, indication, combination, enrollment target)
- **Next state** = program state after trial completes (new results, new approvals)
- **Reward** = commercial outcome (revenue delta, patients treated, approval achieved)

This requires temporal snapshots of the entire dataset at each decision point, not just the final state.

### Analytics & Intelligence

- **Timeline diffing** — Track how a program's story changes over time.
- **Program comparison** — Compare strategies across competing drugs.
- **Predictive modelling** — Given current state, predict next trial or decision.

### Multi-Asset & Combination Programs

- **Multi-drug programs** — Track combination therapies spanning multiple assets.
- **Portfolio view** — Visualize entire company portfolio across therapeutic areas.

---

## Architecture Decisions

### Single Repo for Data Collection, Processing & Storage

All data collection, normalization, lineage inference, LLM extraction, and storage live in this one repo. The storage layer needs to support both JSON files (dev) and PostgreSQL/Supabase (prod), tightly coupled with data models. Splitting would mean duplicating storage abstractions.

### Visualization as a Separate Concern

Visualization may move to a separate repo once there is an API to consume.

### Target Architecture

```
trial-data/
├── src/trial_data/
│   ├── models/          # Pydantic models (also define SQL schema)
│   ├── collectors/      # Data source collectors (10 sources + LLM research)
│   ├── builders/        # Lineage inference, event/graph construction
│   │   ├── lineage_builder.py   # 4-tier heuristic lineage
│   │   ├── llm_lineage.py       # LLM validation/proposal (planned)
│   │   ├── event_builder.py     # Trial/evidence events
│   │   ├── graph_builder.py     # Asset graph construction
│   │   └── condition_utils.py   # Token-based condition comparison
│   ├── discovery/       # Auto-discovery from ClinicalTrials.gov + SEC
│   ├── storage/
│   │   ├── layout.py    # File-based paths (dev)
│   │   ├── raw.py, trials.py, ...  # File-based storage
│   │   ├── dataset.py   # Unified DrugDataset storage
│   │   └── supabase.py  # Supabase backend (prod) - future
│   ├── eval/            # Evaluation framework (planned)
│   │   ├── ground_truth.py  # Pydantic models for ground truth
│   │   └── scorer.py        # P/R/F1 calculator
│   └── cli/
│       └── app.py       # All commands
│
├── eval/
│   └── ground_truth/    # Gold-standard edge sets per drug
│
└── viz/                 # Visualization (future, may be separate repo)
```

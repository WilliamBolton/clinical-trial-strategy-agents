"""Evidence item models for documents from various sources."""

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from trial_data.models.provenance import Provenance


class EvidenceType(StrEnum):
    """Type of evidence document."""

    SEC_FILING = "sec_filing"
    PUBLICATION = "publication"
    PRESS_RELEASE = "press_release"
    NEWS_ARTICLE = "news_article"
    CONFERENCE_ABSTRACT = "conference_abstract"
    FDA_DOCUMENT = "fda_document"
    FDA_APPROVAL = "fda_approval"
    FDA_LABEL = "fda_label"
    ADVERSE_EVENT_REPORT = "adverse_event_report"
    DRUG_LABEL = "drug_label"
    EMA_DOCUMENT = "ema_document"
    PATENT = "patent"
    COMPOUND_DATA = "compound_data"
    OTHER = "other"


class SECFilingType(StrEnum):
    """SEC filing form types."""

    FORM_10K = "10-K"
    FORM_10Q = "10-Q"
    FORM_8K = "8-K"
    FORM_S1 = "S-1"
    FORM_20F = "20-F"
    OTHER = "other"


class SECMetadata(BaseModel):
    """SEC-specific metadata."""

    filing_type: SECFilingType
    accession_number: str
    filed_date: datetime
    cik: str
    company_name: str
    fiscal_year_end: str | None = None


class PublicationMetadata(BaseModel):
    """Publication-specific metadata (OpenAlex/PubMed)."""

    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    openalex_id: str | None = None
    journal: str | None = None
    publication_date: datetime | None = None
    authors: list[str] = Field(default_factory=list)
    cited_by_count: int | None = None
    is_open_access: bool | None = None
    mesh_terms: list[str] = Field(default_factory=list)
    publication_types: list[str] = Field(default_factory=list)
    linked_nct_ids: list[str] = Field(default_factory=list)


class NewsMetadata(BaseModel):
    """News/press release metadata (GDELT)."""

    source_name: str | None = None
    source_domain: str | None = None
    gdelt_url: str | None = None
    language: str | None = None
    tone: float | None = None  # GDELT tone score
    themes: list[str] = Field(default_factory=list)
    seendate: datetime | None = None


class FDAMetadata(BaseModel):
    """FDA-specific metadata (OpenFDA API)."""

    application_number: str | None = None
    submission_type: str | None = None
    approval_date: str | None = None
    review_priority: str | None = None
    fda_endpoint: str | None = None


class DrugLabelMetadata(BaseModel):
    """Drug label metadata (DailyMed)."""

    set_id: str | None = None
    version: int | None = None
    effective_date: str | None = None
    labeler: str | None = None
    product_type: str | None = None
    active_ingredients: list[str] = Field(default_factory=list)
    route: str | None = None
    dosage_form: str | None = None


class EMAMetadata(BaseModel):
    """European Medicines Agency metadata."""

    product_number: str | None = None
    active_substance: str | None = None
    authorization_date: str | None = None
    therapeutic_area: str | None = None
    atc_code: str | None = None
    authorization_status: str | None = None
    condition: str | None = None


class PatentMetadata(BaseModel):
    """Patent metadata (PatentsView)."""

    patent_number: str | None = None
    filing_date: str | None = None
    grant_date: str | None = None
    assignee: str | None = None
    inventors: list[str] = Field(default_factory=list)
    cpc_codes: list[str] = Field(default_factory=list)
    cited_patents: list[str] = Field(default_factory=list)
    citing_patents_count: int | None = None


class CompoundMetadata(BaseModel):
    """Chemical compound metadata (PubChem)."""

    pubchem_cid: int | None = None
    iupac_name: str | None = None
    molecular_formula: str | None = None
    molecular_weight: float | None = None
    canonical_smiles: str | None = None
    inchi_key: str | None = None
    synonyms: list[str] = Field(default_factory=list)
    xrefs: dict[str, list[str]] = Field(default_factory=dict)


EvidenceMetadata = (
    SECMetadata
    | PublicationMetadata
    | NewsMetadata
    | FDAMetadata
    | DrugLabelMetadata
    | EMAMetadata
    | PatentMetadata
    | CompoundMetadata
    | dict
)


class EvidenceItem(BaseModel):
    """
    A fetched document with full provenance.

    Stored at: data/evidence/<slug>/<content_hash[:8]>.json
    """

    model_config = ConfigDict(extra="forbid")

    # Identity
    id: str = Field(..., description="Derived from content hash")
    evidence_type: EvidenceType

    # Content
    title: str
    url: str
    content_text: str | None = None  # Full text if available
    abstract: str | None = None

    # Source-specific metadata
    metadata: EvidenceMetadata = Field(default_factory=dict)

    # Relevance
    asset_slug: str
    matched_queries: list[str] = Field(default_factory=list)
    relevance_score: float | None = None

    # Provenance
    provenance: Provenance

    # Processing state
    extraction_status: Literal["pending", "completed", "failed", "skipped"] = "pending"

    # Schema version
    schema_version: str = "1.0.0"

    @classmethod
    def create(
        cls,
        evidence_type: EvidenceType,
        title: str,
        url: str,
        asset_slug: str,
        provenance: Provenance,
        content_text: str | None = None,
        abstract: str | None = None,
        metadata: EvidenceMetadata | None = None,
        matched_queries: list[str] | None = None,
    ) -> "EvidenceItem":
        """Create a new evidence item with ID derived from content hash."""
        return cls(
            id=provenance.content_hash.short(12),
            evidence_type=evidence_type,
            title=title,
            url=url,
            content_text=content_text,
            abstract=abstract,
            metadata=metadata or {},
            asset_slug=asset_slug,
            provenance=provenance,
            matched_queries=matched_queries or [],
        )

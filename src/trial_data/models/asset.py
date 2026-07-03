"""Asset configuration model."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class AssetStatus(StrEnum):
    """Status of an asset in the system."""

    ACTIVE = "active"
    ARCHIVED = "archived"
    DRAFT = "draft"


class CompanyIdentifier(BaseModel):
    """Identifiers for the sponsor company."""

    name: str
    ticker: str | None = None  # For SEC lookups
    cik: str | None = None  # SEC Central Index Key
    aliases: list[str] = Field(default_factory=list)


class SeedQuery(BaseModel):
    """Seed queries for discovery across different sources."""

    source: str  # "clinicaltrials", "sec", "openalex", "gdelt"
    query: str
    filters: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True


class Asset(BaseModel):
    """
    Configuration for a clinical development asset (drug/therapy).

    Stored at: assets/<slug>/asset.json
    """

    model_config = ConfigDict(extra="forbid")

    # Identity
    slug: str = Field(..., pattern=r"^[a-z0-9-]+$", max_length=64)
    name: str = Field(..., min_length=1, max_length=256)
    synonyms: list[str] = Field(default_factory=list)

    # Sponsor information
    sponsor: CompanyIdentifier

    # Discovery configuration
    seed_queries: list[SeedQuery] = Field(default_factory=list)
    nct_ids: list[str] = Field(default_factory=list)  # Known trial IDs

    # Metadata
    status: AssetStatus = AssetStatus.ACTIVE
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    description: str | None = None
    therapeutic_area: str | None = None  # e.g., "oncology"
    indication: str | None = None  # e.g., "NSCLC"
    modality: str | None = None  # e.g., "small molecule", "mAb", "ADC"

    # Drug classification (drives cross-indication and drug class landscape queries)
    mechanism_of_action: str | None = None  # e.g., "third-generation EGFR TKI"
    drug_target: str | None = None  # e.g., "EGFR"
    drug_class_names: list[str] = Field(default_factory=list)
    # e.g., ["EGFR inhibitor", "EGFR TKI"] — used to find competing drugs

    # Regulatory identifiers (for enriched pipeline collectors)
    fda_application_number: str | None = None  # NDA/BLA number, e.g. "209015"
    ema_product_slug: str | None = None  # EMA EPAR slug, e.g. "tagrisso"

    # Schema version for migrations
    schema_version: str = "1.0.0"

    def get_all_names(self) -> list[str]:
        """Get all names and synonyms for querying."""
        return [self.name] + self.synonyms

    def get_queries_for_source(self, source: str) -> list[SeedQuery]:
        """Get enabled queries for a specific source."""
        return [q for q in self.seed_queries if q.source == source and q.enabled]

    @classmethod
    def create(
        cls,
        name: str,
        sponsor_name: str,
        slug: str | None = None,
        synonyms: list[str] | None = None,
        ticker: str | None = None,
        cik: str | None = None,
        nct_ids: list[str] | None = None,
        therapeutic_area: str | None = None,
        indication: str | None = None,
    ) -> "Asset":
        """Create a new asset with sensible defaults."""
        if slug is None:
            slug = name.lower().replace(" ", "-").replace("_", "-")
            # Remove any characters that don't match the pattern
            slug = "".join(c for c in slug if c.isalnum() or c == "-")

        sponsor = CompanyIdentifier(
            name=sponsor_name,
            ticker=ticker,
            cik=cik,
        )

        # Generate default seed queries
        seed_queries = []
        all_names = [name] + (synonyms or [])

        # ClinicalTrials.gov queries
        for n in all_names:
            seed_queries.append(
                SeedQuery(
                    source="clinicaltrials",
                    query=n,
                    filters={"sponsor": sponsor_name},
                )
            )

        # SEC queries if ticker provided
        if ticker:
            seed_queries.append(
                SeedQuery(
                    source="sec",
                    query=ticker,
                    filters={"form_type": "10-K,10-Q,8-K"},
                )
            )

        # OpenAlex queries
        for n in all_names:
            seed_queries.append(
                SeedQuery(
                    source="openalex",
                    query=n,
                )
            )

        # GDELT queries
        for n in all_names:
            seed_queries.append(
                SeedQuery(
                    source="gdelt",
                    query=f'"{n}" clinical trial',
                )
            )

        return cls(
            slug=slug,
            name=name,
            synonyms=synonyms or [],
            sponsor=sponsor,
            seed_queries=seed_queries,
            nct_ids=nct_ids or [],
            therapeutic_area=therapeutic_area,
            indication=indication,
        )

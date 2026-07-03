"""Drug dataset model combining all processed data for a drug."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from trial_data.models.asset import Asset
from trial_data.models.evidence import EvidenceItem
from trial_data.models.trial import TrialNormalized


class SourceReference(BaseModel):
    """Reference to a data source used in the dataset."""

    url: str
    source_type: str
    evidence_type: str | None = None
    title: str | None = None


class CollectionSummary(BaseModel):
    """Summary of how the dataset was collected."""

    collected_at: datetime
    sources_queried: list[str]
    trial_count: int
    evidence_count: int


class DrugDataset(BaseModel):
    """
    Combined dataset for a drug's clinical development program.

    Includes all trials, evidence, and source references in a single JSON.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    asset: Asset
    collection: CollectionSummary
    trials: list[TrialNormalized] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    sources: list[SourceReference] = Field(default_factory=list)

    @classmethod
    def build(
        cls,
        asset: Asset,
        trials: list[TrialNormalized],
        evidence: list[EvidenceItem],
        sources_queried: list[str],
    ) -> "DrugDataset":
        """Build a dataset from collected trials and evidence."""
        collection = CollectionSummary(
            collected_at=datetime.utcnow(),
            sources_queried=sources_queried,
            trial_count=len(trials),
            evidence_count=len(evidence),
        )

        # Build unique source references from provenance
        seen_urls: set[str] = set()
        sources: list[SourceReference] = []

        # Sources from trials
        for trial in trials:
            url = trial.provenance.url
            if url not in seen_urls:
                seen_urls.add(url)
                sources.append(
                    SourceReference(
                        url=url,
                        source_type="clinicaltrials",
                        title=trial.brief_title,
                    )
                )

        # Sources from evidence provenance and evidence.url
        for item in evidence:
            # Provenance URL
            prov_url = item.provenance.url
            if prov_url not in seen_urls:
                seen_urls.add(prov_url)
                sources.append(
                    SourceReference(
                        url=prov_url,
                        source_type=item.provenance.content_type or item.evidence_type.value,
                        evidence_type=item.evidence_type.value,
                        title=item.title,
                    )
                )

            # Evidence URL (may differ from provenance URL)
            if item.url not in seen_urls:
                seen_urls.add(item.url)
                sources.append(
                    SourceReference(
                        url=item.url,
                        source_type=item.evidence_type.value,
                        evidence_type=item.evidence_type.value,
                        title=item.title,
                    )
                )

        return cls(
            asset=asset,
            collection=collection,
            trials=trials,
            evidence=evidence,
            sources=sources,
        )

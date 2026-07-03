"""Evidence tier definitions for document classification."""

from enum import StrEnum


class EvidenceTier(StrEnum):
    """Tier of evidence supporting a document reference."""

    TIER_1 = "tier_1"  # Regulatory + sponsor (FDA reviews, EMA EPARs, SEC filings)
    TIER_2 = "tier_2"  # Protocol/document cross-references (CTgov refs, secondary IDs)
    TIER_3 = "tier_3"  # Publications (abstracts, full-text articles)


# Confidence assigned per evidence tier
TIER_CONFIDENCE: dict[EvidenceTier, float] = {
    EvidenceTier.TIER_1: 0.95,
    EvidenceTier.TIER_2: 0.85,
    EvidenceTier.TIER_3: 0.75,
}

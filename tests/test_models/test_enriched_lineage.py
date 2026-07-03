"""Tests for evidence tier definitions."""

from trial_data.models.enriched_lineage import TIER_CONFIDENCE, EvidenceTier


class TestEvidenceTier:
    """EvidenceTier enum + TIER_CONFIDENCE mapping."""

    def test_tier_values(self):
        assert EvidenceTier.TIER_1.value == "tier_1"
        assert EvidenceTier.TIER_2.value == "tier_2"
        assert EvidenceTier.TIER_3.value == "tier_3"

    def test_tier_confidence_ordering(self):
        # Higher tiers carry higher confidence.
        assert (
            TIER_CONFIDENCE[EvidenceTier.TIER_1]
            > TIER_CONFIDENCE[EvidenceTier.TIER_2]
            > TIER_CONFIDENCE[EvidenceTier.TIER_3]
        )

    def test_tier_confidence_values(self):
        assert TIER_CONFIDENCE[EvidenceTier.TIER_1] == 0.95
        assert TIER_CONFIDENCE[EvidenceTier.TIER_2] == 0.85
        assert TIER_CONFIDENCE[EvidenceTier.TIER_3] == 0.75

    def test_string_membership(self):
        # StrEnum members compare equal to their string values.
        assert EvidenceTier.TIER_1 == "tier_1"
        assert EvidenceTier("tier_2") is EvidenceTier.TIER_2

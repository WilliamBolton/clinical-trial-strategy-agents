"""Tests for enriched lineage models."""

from datetime import datetime

from trial_data.models.enriched_lineage import (
    EnrichedEdge,
    EnrichedLineageResult,
    EvidenceTier,
    LinkStatus,
    SupportingEvidence,
    TrialCrossRefs,
)
from trial_data.models.extraction import TrialLineageType


def _make_evidence(
    tier: EvidenceTier = EvidenceTier.TIER_2,
    evidence_type: str = "ctgov_reference",
) -> SupportingEvidence:
    """Helper to create a SupportingEvidence instance."""
    return SupportingEvidence(
        evidence_id="ev-001",
        evidence_tier=tier,
        evidence_type=evidence_type,
        summary="Trial NCT001 references NCT002 as a prior study.",
        source_url="https://clinicaltrials.gov/ct2/show/NCT001",
    )


def _make_edge(
    evidence: list[SupportingEvidence] | None = None,
) -> EnrichedEdge:
    """Helper to create an EnrichedEdge instance."""
    if evidence is None:
        evidence = [_make_evidence()]
    best_tier = min(
        (e.evidence_tier for e in evidence),
        key=lambda t: list(EvidenceTier).index(t),
    )
    return EnrichedEdge(
        source_nct_id="NCT00000001",
        target_nct_id="NCT00000002",
        relationship_type=TrialLineageType.PHASE_PROGRESSION,
        edge_tags=["phase_progression"],
        evidence_tier=best_tier,
        confidence=EnrichedEdge.compute_confidence(evidence),
        supporting_evidence=evidence,
        supporting_text_summary="Phase 1 informed phase 2 design.",
    )


class TestEnrichedEdgeSerialization:
    """EnrichedEdge serialization round-trip."""

    def test_round_trip(self):
        edge = _make_edge()
        data = edge.model_dump(mode="json")
        restored = EnrichedEdge.model_validate(data)

        assert restored.source_nct_id == edge.source_nct_id
        assert restored.target_nct_id == edge.target_nct_id
        assert restored.relationship_type == edge.relationship_type
        assert restored.edge_tags == edge.edge_tags
        assert restored.evidence_tier == edge.evidence_tier
        assert restored.confidence == edge.confidence
        assert restored.link_status == LinkStatus.EXPLICIT_LINK
        assert len(restored.supporting_evidence) == 1
        assert restored.inferred_by == "enriched_pipeline"

    def test_json_round_trip(self):
        edge = _make_edge()
        json_str = edge.model_dump_json()
        restored = EnrichedEdge.model_validate_json(json_str)

        assert restored == edge


class TestComputeConfidence:
    """compute_confidence at each tier and with multiple evidence items."""

    def test_tier_1_single(self):
        evidence = [_make_evidence(tier=EvidenceTier.TIER_1, evidence_type="fda_clinical_review")]
        conf = EnrichedEdge.compute_confidence(evidence)
        assert conf == 0.95

    def test_tier_2_single(self):
        evidence = [_make_evidence(tier=EvidenceTier.TIER_2)]
        conf = EnrichedEdge.compute_confidence(evidence)
        assert conf == 0.85

    def test_tier_3_single(self):
        evidence = [
            _make_evidence(tier=EvidenceTier.TIER_3, evidence_type="publication_cross_reference")
        ]
        conf = EnrichedEdge.compute_confidence(evidence)
        assert conf == 0.75

    def test_multiple_evidence_bonus(self):
        evidence = [
            _make_evidence(tier=EvidenceTier.TIER_2, evidence_type="ctgov_reference"),
            _make_evidence(tier=EvidenceTier.TIER_2, evidence_type="secondary_id"),
            _make_evidence(tier=EvidenceTier.TIER_3, evidence_type="publication_cross_reference"),
        ]
        conf = EnrichedEdge.compute_confidence(evidence)
        # Best tier is TIER_2 (0.85), bonus = 0.02 * 2 = 0.04
        assert conf == 0.89

    def test_multiple_evidence_bonus_capped(self):
        evidence = [
            _make_evidence(tier=EvidenceTier.TIER_1, evidence_type="fda_clinical_review"),
        ] + [
            _make_evidence(tier=EvidenceTier.TIER_3, evidence_type="publication_cross_reference")
            for _ in range(10)
        ]
        conf = EnrichedEdge.compute_confidence(evidence)
        # Best tier is TIER_1 (0.95), bonus = min(0.02 * 10, 0.10) = 0.10
        assert conf == 1.05

    def test_empty_evidence(self):
        conf = EnrichedEdge.compute_confidence([])
        assert conf == 0.0


class TestToTrialLineage:
    """to_trial_lineage() adapter."""

    def test_converts_correctly(self):
        edge = _make_edge()
        lineage = edge.to_trial_lineage()

        assert lineage.source_nct_id == edge.source_nct_id
        assert lineage.target_nct_id == edge.target_nct_id
        assert lineage.lineage_type == edge.relationship_type
        assert lineage.edge_tags == edge.edge_tags
        assert lineage.confidence == edge.confidence
        assert lineage.inferred_by == "enriched_pipeline"
        assert len(lineage.connection_evidence) == len(edge.supporting_evidence)
        assert lineage.connection_evidence[0] == edge.supporting_evidence[0].summary

    def test_multiple_evidence_summaries(self):
        evidence = [
            SupportingEvidence(
                evidence_id="ev-001",
                evidence_tier=EvidenceTier.TIER_1,
                evidence_type="fda_clinical_review",
                summary="FDA review cites NCT002 as pivotal.",
            ),
            SupportingEvidence(
                evidence_id="ev-002",
                evidence_tier=EvidenceTier.TIER_3,
                evidence_type="publication_cross_reference",
                summary="Publication links the two trials.",
            ),
        ]
        edge = _make_edge(evidence=evidence)
        lineage = edge.to_trial_lineage()

        assert len(lineage.connection_evidence) == 2
        assert "FDA review" in lineage.connection_evidence[0]
        assert "Publication" in lineage.connection_evidence[1]


class TestTrialCrossRefs:
    """TrialCrossRefs serialization."""

    def test_serialization_round_trip(self):
        refs = TrialCrossRefs(
            nct_id="NCT00000001",
            ctgov_references=[{"citation": "Smith et al.", "pmid": "12345"}],
            aact_study_references=[{"reference_type": "result", "citation": "Jones et al."}],
            aact_secondary_ids=["D5160C00001"],
            linked_publication_ids=["pub-abc123"],
            fda_evidence_ids=["fda-ev-001"],
            fda_cited_nct_ids=["NCT00000002"],
            ema_evidence_ids=["ema-ev-001"],
            ema_cited_nct_ids=["NCT00000003"],
            abstract_nct_mentions={"pub-abc123": ["NCT00000002", "NCT00000003"]},
        )
        data = refs.model_dump(mode="json")
        restored = TrialCrossRefs.model_validate(data)

        assert restored.nct_id == refs.nct_id
        assert restored.ctgov_references == refs.ctgov_references
        assert restored.aact_secondary_ids == refs.aact_secondary_ids
        assert restored.fda_cited_nct_ids == refs.fda_cited_nct_ids
        assert restored.abstract_nct_mentions == refs.abstract_nct_mentions

    def test_defaults(self):
        refs = TrialCrossRefs(nct_id="NCT99999999")
        assert refs.ctgov_references == []
        assert refs.aact_study_references == []
        assert refs.aact_secondary_ids == []
        assert refs.linked_publication_ids == []
        assert refs.fda_evidence_ids == []
        assert refs.fda_cited_nct_ids == []
        assert refs.ema_evidence_ids == []
        assert refs.ema_cited_nct_ids == []
        assert refs.abstract_nct_mentions == {}


class TestEnrichedLineageResult:
    """EnrichedLineageResult serialization."""

    def test_serialization_round_trip(self):
        result = EnrichedLineageResult(
            asset_slug="tagrisso",
            generated_at=datetime(2026, 3, 17, 12, 0, 0),
            trial_cross_refs={
                "NCT00000001": TrialCrossRefs(nct_id="NCT00000001"),
            },
            edges=[_make_edge()],
            llm_model="claude-3-5-sonnet-20241022",
        )
        data = result.model_dump(mode="json")
        restored = EnrichedLineageResult.model_validate(data)

        assert restored.asset_slug == "tagrisso"
        assert restored.pipeline_version == "enriched_v1"
        assert restored.schema_version == "1.0.0"
        assert len(restored.edges) == 1
        assert "NCT00000001" in restored.trial_cross_refs
        assert restored.llm_model == "claude-3-5-sonnet-20241022"

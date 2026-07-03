"""Tests for graph_builder.py."""

from datetime import datetime

from trial_data.builders.document_index import TrialDocumentIndex
from trial_data.builders.event_builder import EventBuilder
from trial_data.builders.graph_builder import GraphBuilder, _get_linked_nct_ids
from trial_data.models.derived import AssetGraph
from trial_data.models.evidence import (
    EvidenceItem,
    EvidenceType,
    FDAMetadata,
)
from trial_data.models.provenance import ContentHash, Provenance


def _build_graph(
    trials,
    evidence=None,
    document_index=None,
):
    """Helper to build a full graph from trials and evidence."""
    evidence = evidence or []
    slug = "tagrisso"

    event_builder = EventBuilder(slug)
    event_log = event_builder.build_event_log(trials, evidence)

    graph_builder = GraphBuilder()
    return graph_builder.build_graph(
        trials,
        evidence,
        [],  # no lineage edges for unit tests
        event_log,
        document_index=document_index,
    )


class TestTrialNodes:
    """Test trial node construction."""

    def test_one_node_per_trial(self, trial_p1, trial_p3):
        graph = _build_graph([trial_p1, trial_p3])

        assert trial_p1.nct_id in graph.trial_nodes
        assert trial_p3.nct_id in graph.trial_nodes
        assert graph.trial_count == 2

    def test_trial_node_fields(self, trial_p3):
        graph = _build_graph([trial_p3])
        node = graph.trial_nodes[trial_p3.nct_id]

        assert node.nct_id == "NCT02151981"
        assert node.acronym == "AURA3"
        assert node.phase == "P3"
        assert node.phase_value == 3.0
        assert node.status == "Completed"
        assert node.lead_sponsor == "AstraZeneca"
        assert node.enrollment == 419
        assert "Non-Small Cell Lung Cancer" in node.conditions
        assert "osimertinib" in node.drugs

    def test_trial_node_has_lifecycle_events(self, trial_p3):
        graph = _build_graph([trial_p3])
        node = graph.trial_nodes[trial_p3.nct_id]

        event_types = {e.event_type for e in node.events}
        assert "trial_registered" in event_types
        assert "trial_started" in event_types

    def test_phase_1_2_label(self, trial_p1):
        graph = _build_graph([trial_p1])
        node = graph.trial_nodes[trial_p1.nct_id]

        # Phase 1 + Phase 2 -> highest is Phase 2 = P2
        assert node.phase in ("P1/2", "P2")
        assert node.phase_value >= 1.5


class TestMilestoneNodes:
    """Test milestone node construction from evidence."""

    def test_publication_with_linked_nct_creates_milestone(self, trial_p3, publication_evidence):
        graph = _build_graph([trial_p3], [publication_evidence])

        assert publication_evidence.id in graph.milestone_nodes
        node = graph.milestone_nodes[publication_evidence.id]
        assert node.node_type == "publication"
        assert "2018-01-11" in node.date

    def test_fda_approval_creates_milestone(self, trial_p3, fda_evidence):
        graph = _build_graph([trial_p3], [fda_evidence])

        assert fda_evidence.id in graph.milestone_nodes
        node = graph.milestone_nodes[fda_evidence.id]
        assert node.node_type == "fda_approval"

    def test_milestone_count_matches(self, trial_p3, publication_evidence, fda_evidence):
        graph = _build_graph([trial_p3], [publication_evidence, fda_evidence])
        assert graph.milestone_count == len(graph.milestone_nodes)


class TestEdges:
    """Test edge construction."""

    def test_no_strategic_edges_without_lineage(self, trial_p1, trial_p3):
        """Without lineage input, no strategic edges are created."""
        graph = _build_graph([trial_p1, trial_p3])

        strategic = [e for e in graph.edges if e.edge_category == "strategic"]
        assert len(strategic) == 0

    def test_no_similarity_edges(self, trial_p1, trial_p3):
        """Similarity edges (same_drug, same_indication) are no longer generated."""
        graph = _build_graph([trial_p1, trial_p3])

        similarity = [e for e in graph.edges if e.edge_category == "similarity"]
        assert len(similarity) == 0

    def test_milestone_edges_publication_reference(self, trial_flaura, publication_evidence):
        graph = _build_graph([trial_flaura], [publication_evidence])

        pub_edges = [e for e in graph.edges if e.edge_type == "publication_reference"]
        assert len(pub_edges) == 1
        assert pub_edges[0].source_id == publication_evidence.id
        assert pub_edges[0].target_id == "NCT02296125"
        assert pub_edges[0].edge_category == "milestone"

    def test_edge_counts_summary(self, trial_p1, trial_p3, publication_evidence):
        graph = _build_graph([trial_p1, trial_p3], [publication_evidence])

        total_from_counts = sum(graph.edge_counts.values())
        assert total_from_counts == len(graph.edges)


class TestIndicationExpansionEdges:
    """Test milestone-to-milestone indication_expansion edges."""

    def test_two_fda_approvals_same_nda_creates_edge(self, trial_p3, fda_evidence, fda_evidence_1l):
        """Two FDA approvals with same application_number → indication_expansion edge."""
        graph = _build_graph([trial_p3], [fda_evidence, fda_evidence_1l])

        expansion_edges = [e for e in graph.edges if e.edge_type == "indication_expansion"]
        assert len(expansion_edges) == 1
        edge = expansion_edges[0]
        # 2015-11-13 (2L) → 2018-04-18 (1L)
        assert edge.source_id == fda_evidence.id
        assert edge.target_id == fda_evidence_1l.id
        assert edge.edge_category == "milestone"
        assert edge.metadata["regulatory_body"] == "fda"

    def test_single_fda_approval_no_expansion_edge(self, trial_p3, fda_evidence):
        """Single FDA approval → no indication_expansion edge."""
        graph = _build_graph([trial_p3], [fda_evidence])

        expansion_edges = [e for e in graph.edges if e.edge_type == "indication_expansion"]
        assert len(expansion_edges) == 0

    def test_different_nda_numbers_no_edge(self, trial_p3, fda_evidence):
        """Two FDA approvals with different application_numbers → no edge."""
        from trial_data.models.evidence import (
            EvidenceItem,
            EvidenceType,
            FDAMetadata,
        )
        from trial_data.models.provenance import ContentHash, Provenance

        other_fda = EvidenceItem(
            id="fda_other",
            evidence_type=EvidenceType.FDA_APPROVAL,
            title="Other Drug Approval",
            url="https://example.com/other",
            metadata=FDAMetadata(
                application_number="NDA999999",
                approval_date="2020-01-01",
            ),
            asset_slug="tagrisso",
            provenance=Provenance(
                url="https://example.com/other",
                fetched_at="2025-01-01T00:00:00Z",
                content_hash=ContentHash(digest="a" * 64),
                http_status=200,
                content_type="application/json",
            ),
        )
        graph = _build_graph([trial_p3], [fda_evidence, other_fda])

        expansion_edges = [e for e in graph.edges if e.edge_type == "indication_expansion"]
        assert len(expansion_edges) == 0


class TestAssetGraphMetadata:
    """Test graph-level metadata."""

    def test_asset_slug_set(self, trial_p3):
        graph = _build_graph([trial_p3])
        assert graph.asset_slug == "tagrisso"

    def test_date_range(self, trial_p1, trial_p3):
        graph = _build_graph([trial_p1, trial_p3])

        assert graph.date_range_start is not None
        assert graph.date_range_end is not None
        assert graph.date_range_start <= graph.date_range_end

    def test_empty_graph(self):
        graph = _build_graph([])

        assert graph.trial_count == 0
        assert graph.milestone_count == 0
        assert len(graph.edges) == 0

    def test_graph_is_serializable(self, trial_p1, trial_p3, publication_evidence):
        graph = _build_graph([trial_p1, trial_p3], [publication_evidence])

        json_str = graph.model_dump_json()
        # Deserialize back
        loaded = AssetGraph.model_validate_json(json_str)
        assert loaded.trial_count == graph.trial_count
        assert loaded.milestone_count == graph.milestone_count
        assert len(loaded.edges) == len(graph.edges)


class TestDocumentNodes:
    """Test document node construction from evidence."""

    def test_fda_approval_creates_document_node(self, trial_p3, fda_evidence):
        graph = _build_graph([trial_p3], [fda_evidence])

        assert fda_evidence.id in graph.document_nodes
        doc = graph.document_nodes[fda_evidence.id]
        assert doc.node_type == "fda_approval"
        assert doc.evidence_type == "fda_approval"
        assert doc.evidence_tier == "tier_1"
        assert doc.date == "2015-11-13"

    def test_publication_creates_document_node(self, trial_p3, publication_evidence):
        graph = _build_graph([trial_p3], [publication_evidence])

        assert publication_evidence.id in graph.document_nodes
        doc = graph.document_nodes[publication_evidence.id]
        assert doc.node_type == "publication"
        assert doc.evidence_tier == "tier_3"

    def test_compound_data_hidden(self, trial_p3):
        """COMPOUND_DATA evidence should not create a document node."""
        compound = EvidenceItem(
            id="cmpd_001",
            evidence_type=EvidenceType.COMPOUND_DATA,
            title="PubChem Compound",
            url="https://pubchem.example.com",
            asset_slug="tagrisso",
            provenance=_make_prov("https://pubchem.example.com"),
        )
        graph = _build_graph([trial_p3], [compound])
        assert "cmpd_001" not in graph.document_nodes

    def test_adverse_event_hidden(self, trial_p3):
        """ADVERSE_EVENT_REPORT evidence should not create a document node."""
        aer = EvidenceItem(
            id="aer_001",
            evidence_type=EvidenceType.ADVERSE_EVENT_REPORT,
            title="AE Report",
            url="https://fda.example.com/aer",
            asset_slug="tagrisso",
            provenance=_make_prov("https://fda.example.com/aer"),
        )
        graph = _build_graph([trial_p3], [aer])
        assert "aer_001" not in graph.document_nodes

    def test_document_node_has_text_flag(self, trial_p3):
        """has_text reflects whether content_text is present."""
        with_text = EvidenceItem(
            id="doc_text",
            evidence_type=EvidenceType.FDA_APPROVAL,
            title="Approval",
            url="https://example.com/text",
            content_text="Full text here.",
            metadata=FDAMetadata(approval_date="2020-01-01"),
            asset_slug="tagrisso",
            provenance=_make_prov("https://example.com/text"),
        )
        graph = _build_graph([trial_p3], [with_text])
        assert graph.document_nodes["doc_text"].has_text is True

    def test_document_node_mentioned_trials_from_index(self, trial_p3, fda_evidence):
        """mentioned_trials populated from document_index."""
        doc_index = TrialDocumentIndex(
            trial_documents={},
            document_trials={
                fda_evidence.id: [trial_p3.nct_id],
            },
        )
        graph = _build_graph([trial_p3], [fda_evidence], document_index=doc_index)
        doc = graph.document_nodes[fda_evidence.id]
        assert trial_p3.nct_id in doc.mentioned_trials


class TestDocumentEdges:
    """Test document-to-trial edge construction."""

    def test_document_edge_from_index(self, trial_p3, fda_evidence):
        """Document with mentioned_trials creates document edges."""
        doc_index = TrialDocumentIndex(
            trial_documents={},
            document_trials={
                fda_evidence.id: [trial_p3.nct_id],
            },
        )
        graph = _build_graph([trial_p3], [fda_evidence], document_index=doc_index)

        doc_edges = [e for e in graph.edges if e.edge_category == "document"]
        assert len(doc_edges) == 1
        assert doc_edges[0].source_id == fda_evidence.id
        assert doc_edges[0].target_id == trial_p3.nct_id
        assert doc_edges[0].edge_type == "regulatory_reference"
        assert doc_edges[0].evidence_tier == "tier_1"

    def test_publication_document_edge_type(self, trial_flaura, publication_evidence):
        """Publication document creates publication_reference edge."""
        doc_index = TrialDocumentIndex(
            trial_documents={},
            document_trials={
                publication_evidence.id: [trial_flaura.nct_id],
            },
        )
        graph = _build_graph(
            [trial_flaura],
            [publication_evidence],
            document_index=doc_index,
        )

        doc_edges = [e for e in graph.edges if e.edge_category == "document"]
        assert len(doc_edges) == 1
        assert doc_edges[0].edge_type == "publication_reference"

    def test_no_document_edge_for_unknown_trial(self, trial_p3, fda_evidence):
        """Document mentioning an NCT ID not in trial_nodes creates no edge."""
        doc_index = TrialDocumentIndex(
            trial_documents={},
            document_trials={
                fda_evidence.id: ["NCT00000000"],
            },
        )
        graph = _build_graph([trial_p3], [fda_evidence], document_index=doc_index)

        doc_edges = [e for e in graph.edges if e.edge_category == "document"]
        assert len(doc_edges) == 0

    def test_no_document_edges_without_index(self, trial_p3, fda_evidence):
        """Without a document_index, no document edges are created."""
        graph = _build_graph([trial_p3], [fda_evidence])

        doc_edges = [e for e in graph.edges if e.edge_category == "document"]
        assert len(doc_edges) == 0


def _make_prov(url="https://example.com/test"):
    return Provenance(
        url=url,
        fetched_at=datetime.utcnow(),
        content_hash=ContentHash.from_bytes(url.encode()),
        http_status=200,
        content_type="application/json",
    )


class TestMilestoneEdgesFromText:
    """Test that FDA/EMA evidence with NCT IDs in text creates milestone edges."""

    def test_fda_approval_with_nct_in_abstract_creates_edge(self, trial_p3):
        """FDA approval mentioning NCT ID in abstract links to that trial."""
        fda_with_nct = EvidenceItem(
            id="fda_nct_link",
            evidence_type=EvidenceType.FDA_APPROVAL,
            title="TAGRISSO Approval",
            url="https://example.com/fda",
            abstract=f"Based on results from trial {trial_p3.nct_id}.",
            metadata=FDAMetadata(
                application_number="NDA208065",
                approval_date="2015-11-13",
            ),
            asset_slug="tagrisso",
            provenance=_make_prov("https://example.com/fda"),
        )
        graph = _build_graph([trial_p3], [fda_with_nct])

        reg_edges = [e for e in graph.edges if e.edge_type == "regulatory_reference"]
        assert len(reg_edges) == 1
        assert reg_edges[0].source_id == "fda_nct_link"
        assert reg_edges[0].target_id == trial_p3.nct_id
        assert reg_edges[0].edge_category == "milestone"

    def test_fda_approval_without_nct_in_text_no_edge(self, trial_p3):
        """FDA approval with no NCT IDs in text creates no milestone edge."""
        fda_no_nct = EvidenceItem(
            id="fda_no_nct",
            evidence_type=EvidenceType.FDA_APPROVAL,
            title="TAGRISSO Approval",
            url="https://example.com/fda2",
            abstract="FDA approved osimertinib for NSCLC.",
            metadata=FDAMetadata(
                application_number="NDA208065",
                approval_date="2015-11-13",
            ),
            asset_slug="tagrisso",
            provenance=_make_prov("https://example.com/fda2"),
        )
        graph = _build_graph([trial_p3], [fda_no_nct])

        reg_edges = [e for e in graph.edges if e.edge_type == "regulatory_reference"]
        assert len(reg_edges) == 0

    def test_fda_with_nct_in_content_text(self, trial_p3):
        """FDA evidence with NCT ID in content_text (not abstract) also links."""
        fda_content = EvidenceItem(
            id="fda_content",
            evidence_type=EvidenceType.FDA_APPROVAL,
            title="TAGRISSO Approval",
            url="https://example.com/fda3",
            content_text=f"Clinical review of {trial_p3.nct_id} data.",
            metadata=FDAMetadata(
                application_number="NDA208065",
                approval_date="2015-11-13",
            ),
            asset_slug="tagrisso",
            provenance=_make_prov("https://example.com/fda3"),
        )
        graph = _build_graph([trial_p3], [fda_content])

        reg_edges = [e for e in graph.edges if e.edge_type == "regulatory_reference"]
        assert len(reg_edges) == 1

    def test_fda_with_nct_not_in_trial_set_no_edge(self, trial_p3):
        """FDA evidence referencing an NCT ID not in our trials creates no edge."""
        fda_other = EvidenceItem(
            id="fda_other_nct",
            evidence_type=EvidenceType.FDA_APPROVAL,
            title="Other Approval",
            url="https://example.com/fda4",
            abstract="Based on results from NCT99999999.",
            metadata=FDAMetadata(
                application_number="NDA208065",
                approval_date="2015-11-13",
            ),
            asset_slug="tagrisso",
            provenance=_make_prov("https://example.com/fda4"),
        )
        graph = _build_graph([trial_p3], [fda_other])

        reg_edges = [e for e in graph.edges if e.edge_type == "regulatory_reference"]
        assert len(reg_edges) == 0

    def test_get_linked_nct_ids_deduplicates(self, trial_p3):
        """NCT IDs mentioned multiple times in text are deduplicated."""
        fda_dup = EvidenceItem(
            id="fda_dup",
            evidence_type=EvidenceType.FDA_APPROVAL,
            title="Approval",
            url="https://example.com/fda5",
            abstract=f"{trial_p3.nct_id} confirmed {trial_p3.nct_id} results.",
            metadata=FDAMetadata(approval_date="2015-11-13"),
            asset_slug="tagrisso",
            provenance=_make_prov("https://example.com/fda5"),
        )
        nct_ids = _get_linked_nct_ids(fda_dup)
        assert nct_ids == [trial_p3.nct_id]

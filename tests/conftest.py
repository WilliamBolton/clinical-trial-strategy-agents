"""Pytest fixtures for trial timelines tests."""

import tempfile
from datetime import date, datetime
from pathlib import Path

import pytest

from trial_data.models.asset import Asset, CompanyIdentifier, SeedQuery
from trial_data.models.evidence import (
    EvidenceItem,
    EvidenceType,
    FDAMetadata,
    PublicationMetadata,
)
from trial_data.models.provenance import ContentHash, Provenance
from trial_data.models.trial import (
    Arm,
    Enrollment,
    Intervention,
    OutcomeMeasure,
    StudyType,
    TrialNormalized,
    TrialPhase,
    TrialStatus,
)
from trial_data.storage.layout import StorageLayout


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def storage_layout(temp_dir):
    """Create a storage layout in temp directory."""
    return StorageLayout(temp_dir)


@pytest.fixture
def sample_asset():
    """Create a sample asset for testing."""
    return Asset(
        slug="tagrisso",
        name="TAGRISSO",
        synonyms=["osimertinib", "AZD9291"],
        sponsor=CompanyIdentifier(
            name="AstraZeneca",
            ticker="AZN",
            cik="0000901832",
        ),
        seed_queries=[
            SeedQuery(source="clinicaltrials", query="osimertinib"),
            SeedQuery(source="openalex", query="osimertinib NSCLC"),
        ],
        nct_ids=["NCT02151981", "NCT02296125"],
        therapeutic_area="Oncology",
        indication="NSCLC",
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_provenance():
    """Create a sample provenance for testing."""
    content = b'{"test": "data"}'
    return Provenance(
        url="https://example.com/test",
        fetched_at=datetime.utcnow(),
        content_hash=ContentHash.from_bytes(content),
        http_status=200,
        content_type="application/json",
    )


@pytest.fixture
def sample_trial(sample_provenance):
    """Create a sample normalized trial for testing."""
    return TrialNormalized(
        nct_id="NCT02151981",
        brief_title="FLAURA: Osimertinib vs Standard EGFR-TKI",
        official_title="A Phase III Study of Osimertinib vs Standard of Care",
        overall_status=TrialStatus.COMPLETED,
        start_date=date(2014, 12, 1),
        primary_completion_date=date(2017, 6, 12),
        completion_date=date(2019, 1, 15),
        first_posted=date(2014, 6, 3),
        last_update_posted=date(2020, 3, 15),
        results_first_posted=date(2019, 6, 20),
        study_type=StudyType.INTERVENTIONAL,
        primary_purpose="TREATMENT",
        phases=[TrialPhase.PHASE_3],
        enrollment=Enrollment(count=556, type="Actual"),
        conditions=["Non-Small Cell Lung Cancer"],
        lead_sponsor="AstraZeneca",
        location_countries=["United States", "United Kingdom", "Japan"],
        provenance=sample_provenance,
    )


@pytest.fixture
def sample_evidence(sample_provenance):
    """Create a sample evidence item for testing."""
    return EvidenceItem(
        id="abc12345",
        evidence_type=EvidenceType.PRESS_RELEASE,
        title="AstraZeneca Announces Positive Results from FLAURA Trial",
        url="https://example.com/press-release",
        abstract="TAGRISSO demonstrated significant improvement in overall survival...",
        asset_slug="tagrisso",
        provenance=sample_provenance,
    )


@pytest.fixture
def ctgov_study_response():
    """Sample ClinicalTrials.gov API response."""
    return {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT02151981",
                "briefTitle": "FLAURA: AZD9291 vs Standard of Care EGFR-TKI",
                "officialTitle": "A Phase III Study of AZD9291 vs Standard of Care",
                "acronym": "FLAURA",
            },
            "statusModule": {
                "overallStatus": "Completed",
                "startDateStruct": {"date": "2014-12-19"},
                "primaryCompletionDateStruct": {"date": "2017-06-12"},
                "completionDateStruct": {"date": "2019-01-15"},
                "studyFirstPostDateStruct": {"date": "2014-06-03"},
                "lastUpdatePostDateStruct": {"date": "2020-03-15"},
            },
            "designModule": {
                "studyType": "Interventional",
                "phases": ["Phase 3"],
                "enrollmentInfo": {"count": 556, "type": "Actual"},
            },
            "conditionsModule": {
                "conditions": ["Non-Small Cell Lung Cancer"],
            },
            "armsInterventionsModule": {
                "interventions": [
                    {
                        "type": "Drug",
                        "name": "AZD9291 (osimertinib)",
                        "description": "80mg once daily",
                    }
                ],
            },
            "outcomesModule": {
                "primaryOutcomes": [
                    {
                        "measure": "Progression Free Survival",
                        "timeFrame": "From randomization until progression or death",
                    }
                ],
            },
            "sponsorCollaboratorsModule": {
                "leadSponsor": {"name": "AstraZeneca"},
            },
            "contactsLocationsModule": {
                "locations": [
                    {"country": "United States", "city": "Boston"},
                    {"country": "United Kingdom", "city": "London"},
                ],
            },
        }
    }


@pytest.fixture
def ctgov_search_response(ctgov_study_response):
    """Sample ClinicalTrials.gov search response."""
    return {
        "studies": [ctgov_study_response],
        "nextPageToken": None,
    }


@pytest.fixture
def openalex_work_response():
    """Sample OpenAlex API response."""
    return {
        "id": "https://openalex.org/W2963073997",
        "title": "Osimertinib in Untreated EGFR-Mutated Advanced Non-Small-Cell Lung Cancer",
        "publication_date": "2018-01-11",
        "ids": {
            "doi": "https://doi.org/10.1056/nejmoa1713137",
            "pmid": "29151359",
        },
        "authorships": [
            {"author": {"display_name": "Jean-Charles Soria"}},
            {"author": {"display_name": "Yuichiro Ohe"}},
        ],
        "primary_location": {
            "source": {"display_name": "New England Journal of Medicine"},
        },
        "cited_by_count": 2500,
        "open_access": {"is_oa": True},
    }


@pytest.fixture
def gdelt_article_response():
    """Sample GDELT API response."""
    return {
        "articles": [
            {
                "url": "https://example.com/news/tagrisso-approval",
                "title": "FDA Approves TAGRISSO for First-Line Treatment",
                "seendate": "20180418T120000Z",
                "domain": "prnewswire.com",
                "language": "English",
                "sourcecountry": "United States",
            }
        ]
    }


# ---------------------------------------------------------------------------
# Builder test fixtures
# ---------------------------------------------------------------------------


def _make_provenance(url: str = "https://example.com/test") -> Provenance:
    """Create a minimal provenance for builder tests."""
    return Provenance(
        url=url,
        fetched_at=datetime.utcnow(),
        content_hash=ContentHash.from_bytes(url.encode()),
        http_status=200,
        content_type="application/json",
    )


@pytest.fixture
def trial_p1():
    """Phase 1/2 AURA trial (earlier, 2013)."""
    return TrialNormalized(
        nct_id="NCT01802632",
        org_study_id="D5160C00001",
        brief_title="AZD9291 First Time In Patients Ascending Dose Study",
        official_title=(
            "Safety, Tolerability, Pharmacokinetics and Anti-tumour Activity "
            "of AZD9291 in Patients With Advanced Non Small Cell Lung Cancer "
            "Who Progressed on Prior Therapy With an EGFR TKI Agent"
        ),
        acronym="AURA",
        overall_status=TrialStatus.COMPLETED,
        start_date=date(2013, 3, 28),
        primary_completion_date=date(2016, 11, 1),
        completion_date=date(2019, 4, 1),
        first_posted=date(2013, 3, 4),
        last_update_posted=date(2019, 12, 1),
        results_first_posted=date(2017, 5, 10),
        study_type=StudyType.INTERVENTIONAL,
        phases=[TrialPhase.PHASE_1, TrialPhase.PHASE_2],
        enrollment=Enrollment(count=253, type="Actual"),
        conditions=["Non-Small Cell Lung Cancer"],
        interventions=[
            Intervention(type="Drug", name="osimertinib"),
        ],
        primary_outcomes=[
            OutcomeMeasure(measure="Objective Response Rate"),
        ],
        primary_purpose="TREATMENT",
        lead_sponsor="AstraZeneca",
        collaborators=[],
        location_countries=["United States", "Japan", "South Korea"],
        provenance=_make_provenance("https://clinicaltrials.gov/study/NCT01802632"),
    )


@pytest.fixture
def trial_p3():
    """Phase 3 AURA3 trial (later, 2014)."""
    return TrialNormalized(
        nct_id="NCT02151981",
        org_study_id="D5160C00003",
        brief_title="AURA3: Osimertinib vs Platinum-Based Chemotherapy",
        acronym="AURA3",
        overall_status=TrialStatus.COMPLETED,
        start_date=date(2014, 8, 1),
        primary_completion_date=date(2016, 4, 1),
        completion_date=date(2017, 10, 1),
        first_posted=date(2014, 6, 3),
        last_update_posted=date(2018, 1, 15),
        results_first_posted=date(2017, 2, 1),
        study_type=StudyType.INTERVENTIONAL,
        phases=[TrialPhase.PHASE_3],
        enrollment=Enrollment(count=419, type="Actual"),
        conditions=["Non-Small Cell Lung Cancer"],
        interventions=[
            Intervention(type="Drug", name="osimertinib"),
        ],
        primary_outcomes=[
            OutcomeMeasure(measure="Progression Free Survival"),
        ],
        primary_purpose="TREATMENT",
        lead_sponsor="AstraZeneca",
        collaborators=[],
        location_countries=["United States", "United Kingdom", "Japan"],
        provenance=_make_provenance("https://clinicaltrials.gov/study/NCT02151981"),
    )


@pytest.fixture
def trial_flaura():
    """Phase 3 FLAURA trial (different acronym family)."""
    return TrialNormalized(
        nct_id="NCT02296125",
        org_study_id="D5160C00007",
        brief_title=(
            "FLAURA: Osimertinib vs Standard of Care EGFR-TKI "
            "as First-Line Treatment of Locally Advanced or Metastatic NSCLC"
        ),
        official_title=(
            "A Phase III, Double-Blind, Randomized Study of AZD9291 Versus "
            "Standard of Care EGFR-TKI as First-Line Treatment in Patients "
            "with EGFR Mutation Positive, Locally Advanced or Metastatic NSCLC"
        ),
        acronym="FLAURA",
        overall_status=TrialStatus.COMPLETED,
        start_date=date(2014, 12, 19),
        primary_completion_date=date(2017, 6, 12),
        completion_date=date(2019, 1, 15),
        first_posted=date(2014, 11, 20),
        last_update_posted=date(2020, 3, 15),
        results_first_posted=date(2019, 6, 20),
        study_type=StudyType.INTERVENTIONAL,
        primary_purpose="TREATMENT",
        phases=[TrialPhase.PHASE_3],
        enrollment=Enrollment(count=556, type="Actual"),
        conditions=[
            "Locally Advanced or Metastatic EGFR Sensitising "
            "Mutation Positive Non Small Cell Lung Cancer"
        ],
        interventions=[
            Intervention(
                type="DRUG",
                name="AZD9291 80 mg/40 mg + placebo",
                arm_group_labels=["AZD9291+ placebo"],
            ),
            Intervention(
                type="DRUG",
                name="Placebo Erlotinib 150/100mg",
                arm_group_labels=["AZD9291+ placebo"],
            ),
            Intervention(
                type="DRUG",
                name="Erlotinib 150/100 mg",
                arm_group_labels=["Standard of Care + placebo AZD9291"],
            ),
        ],
        arms=[
            Arm(
                label="AZD9291+ placebo",
                type="EXPERIMENTAL",
                interventions=["Drug: AZD9291 80 mg/40 mg + placebo"],
            ),
            Arm(
                label="Standard of Care + placebo AZD9291",
                type="ACTIVE_COMPARATOR",
                interventions=["Drug: Erlotinib 150/100 mg"],
            ),
        ],
        primary_outcomes=[
            OutcomeMeasure(measure="Progression Free Survival"),
        ],
        lead_sponsor="AstraZeneca",
        collaborators=[],
        location_countries=["United States", "United Kingdom", "Japan"],
        provenance=_make_provenance("https://clinicaltrials.gov/study/NCT02296125"),
    )


@pytest.fixture
def trial_terminated():
    """A terminated trial for event testing."""
    return TrialNormalized(
        nct_id="NCT99999999",
        brief_title="Terminated Study",
        overall_status=TrialStatus.TERMINATED,
        start_date=date(2015, 1, 1),
        completion_date=date(2016, 6, 1),
        first_posted=date(2014, 12, 1),
        last_update_posted=date(2016, 8, 1),
        study_type=StudyType.INTERVENTIONAL,
        phases=[TrialPhase.PHASE_2],
        conditions=["Non-Small Cell Lung Cancer"],
        primary_purpose="TREATMENT",
        lead_sponsor="AstraZeneca",
        provenance=_make_provenance("https://clinicaltrials.gov/study/NCT99999999"),
    )


@pytest.fixture
def publication_evidence():
    """Publication evidence with linked NCT IDs."""
    return EvidenceItem(
        id="pub123abc",
        evidence_type=EvidenceType.PUBLICATION,
        title="Osimertinib in EGFR-Mutated NSCLC",
        url="https://pubmed.ncbi.nlm.nih.gov/29151359/",
        abstract="Osimertinib demonstrated PFS benefit in FLAURA trial...",
        metadata=PublicationMetadata(
            doi="10.1056/NEJMoa1713137",
            pmid="29151359",
            journal="New England Journal of Medicine",
            publication_date=datetime(2018, 1, 11),
            authors=["Jean-Charles Soria", "Yuichiro Ohe"],
            cited_by_count=2500,
            linked_nct_ids=["NCT02296125"],
        ),
        asset_slug="tagrisso",
        provenance=_make_provenance("https://pubmed.ncbi.nlm.nih.gov/29151359/"),
    )


@pytest.fixture
def fda_evidence():
    """FDA approval evidence."""
    return EvidenceItem(
        id="fda456def",
        evidence_type=EvidenceType.FDA_APPROVAL,
        title="TAGRISSO NDA Approval",
        url="https://www.accessdata.fda.gov/example",
        abstract="FDA approved osimertinib for first-line EGFR NSCLC.",
        metadata=FDAMetadata(
            application_number="NDA208065",
            submission_type="Original",
            approval_date="2015-11-13",
            review_priority="Priority",
        ),
        asset_slug="tagrisso",
        provenance=_make_provenance("https://www.accessdata.fda.gov/example"),
    )


@pytest.fixture
def fda_evidence_1l():
    """FDA approval evidence — first-line (later supplemental approval, same NDA)."""
    return EvidenceItem(
        id="fda789ghi",
        evidence_type=EvidenceType.FDA_APPROVAL,
        title="TAGRISSO sNDA Approval — First-Line",
        url="https://www.accessdata.fda.gov/example-1l",
        abstract="FDA approved osimertinib for first-line treatment of metastatic EGFR NSCLC.",
        metadata=FDAMetadata(
            application_number="NDA208065",
            submission_type="Supplement",
            approval_date="2018-04-18",
            review_priority="Priority",
        ),
        asset_slug="tagrisso",
        provenance=_make_provenance("https://www.accessdata.fda.gov/example-1l"),
    )


@pytest.fixture
def trial_flaura2():
    """Phase 3 FLAURA2 trial — combination (osimertinib + chemo)."""
    return TrialNormalized(
        nct_id="NCT04035486",
        org_study_id="D5169C00001",
        brief_title=(
            "A Study of Osimertinib With or Without Chemotherapy "
            "as 1st Line Treatment in Patients With Mutated EGFR NSCLC (FLAURA2)"
        ),
        official_title=(
            "A Phase III, Open-label, Randomized Study of Osimertinib With "
            "or Without Platinum Plus Pemetrexed Chemo, as First-line Treatment"
        ),
        acronym="FLAURA2",
        overall_status=TrialStatus.ACTIVE_NOT_RECRUITING,
        start_date=date(2019, 7, 2),
        primary_completion_date=date(2023, 4, 3),
        completion_date=date(2026, 12, 22),
        first_posted=date(2019, 7, 29),
        last_update_posted=date(2025, 10, 10),
        results_first_posted=date(2024, 8, 6),
        study_type=StudyType.INTERVENTIONAL,
        primary_purpose="TREATMENT",
        phases=[TrialPhase.PHASE_3],
        enrollment=Enrollment(count=587, type="Actual"),
        conditions=["Non-Small Cell Lung Cancer"],
        interventions=[
            Intervention(
                type="DRUG",
                name="Osimertinib",
                arm_group_labels=["Osimertinib 80mg QD"],
            ),
            Intervention(
                type="DRUG",
                name="Pemetrexed/Carboplatin",
                arm_group_labels=[
                    "Osimertinib 80 mg QD and platinum-based chemotherapy"
                ],
            ),
            Intervention(
                type="DRUG",
                name="Pemetrexed/Cisplatin",
                arm_group_labels=[
                    "Osimertinib 80 mg QD and platinum-based chemotherapy"
                ],
            ),
        ],
        arms=[
            Arm(
                label="Osimertinib 80mg QD",
                type="ACTIVE_COMPARATOR",
                interventions=["Drug: Osimertinib"],
            ),
            Arm(
                label="Osimertinib 80 mg QD and platinum-based chemotherapy",
                type="EXPERIMENTAL",
                interventions=[
                    "Drug: Pemetrexed/Carboplatin",
                    "Drug: Pemetrexed/Cisplatin",
                ],
            ),
        ],
        primary_outcomes=[
            OutcomeMeasure(measure="Progression-free Survival"),
        ],
        lead_sponsor="AstraZeneca",
        collaborators=[],
        location_countries=["United States", "United Kingdom", "Japan"],
        provenance=_make_provenance("https://clinicaltrials.gov/study/NCT04035486"),
    )


@pytest.fixture
def trial_laura():
    """Phase 3 LAURA trial — maintenance after chemoradiation (stage III)."""
    return TrialNormalized(
        nct_id="NCT03521154",
        org_study_id="D5160C00036",
        brief_title=(
            "LAURA: Osimertinib as Maintenance Therapy in Patients "
            "With Locally Advanced, Unresectable EGFR Mutation-Positive NSCLC"
        ),
        official_title=(
            "A Phase III, Randomized, Double-Blind Study of Osimertinib "
            "as Maintenance Therapy in Locally Advanced, Unresectable NSCLC"
        ),
        acronym="LAURA",
        overall_status=TrialStatus.ACTIVE_NOT_RECRUITING,
        start_date=date(2018, 9, 12),
        primary_completion_date=date(2023, 10, 20),
        first_posted=date(2018, 5, 10),
        study_type=StudyType.INTERVENTIONAL,
        primary_purpose="TREATMENT",
        phases=[TrialPhase.PHASE_3],
        enrollment=Enrollment(count=216, type="Actual"),
        conditions=["Non Small Cell Lung Cancer (Stage III)"],
        interventions=[
            Intervention(
                type="DRUG",
                name="Osimertinib 80mg/40mg",
                arm_group_labels=["Osimertinib"],
            ),
            Intervention(
                type="DRUG",
                name="Placebo Osimertinib 80mg/40mg",
                arm_group_labels=["Placebo Osimertinib"],
            ),
        ],
        arms=[
            Arm(
                label="Osimertinib",
                type="EXPERIMENTAL",
                interventions=["Drug: Osimertinib 80mg/40mg"],
            ),
            Arm(
                label="Placebo Osimertinib",
                type="PLACEBO_COMPARATOR",
                interventions=["Drug: Placebo Osimertinib 80mg/40mg"],
            ),
        ],
        primary_outcomes=[
            OutcomeMeasure(measure="Progression Free Survival"),
        ],
        lead_sponsor="AstraZeneca",
        collaborators=[],
        location_countries=["United States", "Japan", "South Korea"],
        provenance=_make_provenance("https://clinicaltrials.gov/study/NCT03521154"),
    )


@pytest.fixture
def trial_adaura():
    """Phase 3 ADAURA trial — adjuvant post-surgery (early stage)."""
    return TrialNormalized(
        nct_id="NCT02511106",
        org_study_id="D5160C00022",
        brief_title=(
            "ADAURA: Osimertinib as Adjuvant Therapy in EGFR Mutation "
            "Positive NSCLC Following Complete Tumour Resection"
        ),
        official_title=(
            "A Phase III, Double-Blind, Randomized, Placebo-Controlled, "
            "Multi-centre Study of AZD9291 Versus Placebo, as Adjuvant "
            "Therapy in Patients With Stage IB-IIIA NSCLC"
        ),
        acronym="ADAURA",
        overall_status=TrialStatus.ACTIVE_NOT_RECRUITING,
        start_date=date(2015, 12, 22),
        primary_completion_date=date(2022, 1, 5),
        first_posted=date(2015, 7, 29),
        study_type=StudyType.INTERVENTIONAL,
        primary_purpose="TREATMENT",
        phases=[TrialPhase.PHASE_3],
        enrollment=Enrollment(count=682, type="Actual"),
        conditions=["Stage IB-IIIA Non-small Cell Lung Carcinoma"],
        interventions=[
            Intervention(
                type="DRUG",
                name="AZD9291 80 mg/40 mg",
                arm_group_labels=["AZD9291"],
            ),
            Intervention(
                type="DRUG",
                name="Placebo AZD9291 80 mg/40 mg",
                arm_group_labels=["Placebo AZD9291"],
            ),
        ],
        arms=[
            Arm(
                label="AZD9291",
                type="EXPERIMENTAL",
                interventions=["Drug: AZD9291 80 mg/40 mg"],
            ),
            Arm(
                label="Placebo AZD9291",
                type="PLACEBO_COMPARATOR",
                interventions=["Drug: Placebo AZD9291 80 mg/40 mg"],
            ),
        ],
        primary_outcomes=[
            OutcomeMeasure(measure="Disease-Free Survival"),
        ],
        lead_sponsor="AstraZeneca",
        collaborators=[],
        location_countries=["United States", "Japan", "China"],
        provenance=_make_provenance("https://clinicaltrials.gov/study/NCT02511106"),
    )


@pytest.fixture
def trial_pk_study():
    """A Phase 1 PK/ADME study — should not be an edge source."""
    return TrialNormalized(
        nct_id="NCT02163733",
        org_study_id="D5160C00005",
        brief_title="AZD9291 Food Effect and Tablet Formulation Study",
        overall_status=TrialStatus.COMPLETED,
        start_date=date(2014, 6, 1),
        study_type=StudyType.INTERVENTIONAL,
        phases=[TrialPhase.PHASE_1],
        primary_purpose="BASIC_SCIENCE",
        conditions=["Healthy Volunteers"],
        interventions=[Intervention(type="Drug", name="AZD9291")],
        lead_sponsor="AstraZeneca",
        provenance=_make_provenance("https://clinicaltrials.gov/study/NCT02163733"),
    )


@pytest.fixture
def asset_drug_names():
    """Drug names for combination detection."""
    return {"tagrisso", "osimertinib", "azd9291"}

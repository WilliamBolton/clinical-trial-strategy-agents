"""Tests for condition_utils.py — token-based condition comparison."""

from datetime import date, datetime

from trial_data.builders.condition_utils import (
    TreatmentSetting,
    condition_tokens,
    conditions_overlap,
    detect_treatment_setting,
    first_shared_condition,
    is_combination_trial,
)
from trial_data.models.provenance import ContentHash, Provenance


class TestConditionTokens:
    """Test the token-based condition extraction."""

    def test_basic_nsclc(self):
        tokens = condition_tokens("Non-Small Cell Lung Cancer")
        assert tokens == frozenset({"non", "small", "cell", "lung", "cancer"})

    def test_strips_metastatic(self):
        tokens = condition_tokens("Metastatic Non-Small Cell Lung Cancer")
        assert tokens == frozenset({"non", "small", "cell", "lung", "cancer"})

    def test_strips_advanced(self):
        tokens = condition_tokens("Advanced Non Small Cell Lung Cancer")
        assert tokens == frozenset({"non", "small", "cell", "lung", "cancer"})

    def test_strips_stage_descriptor(self):
        tokens = condition_tokens("Stage IB-IIIA Non-small Cell Lung Carcinoma")
        assert tokens == frozenset({"non", "small", "cell", "lung", "cancer"})

    def test_normalizes_carcinoma(self):
        tokens = condition_tokens("Non-Small Cell Lung Carcinoma")
        assert "cancer" in tokens
        assert "carcinoma" not in tokens

    def test_strips_egfr_gene(self):
        tokens = condition_tokens(
            "EGFR Sensitising Mutation Positive Non Small Cell Lung Cancer"
        )
        # EGFR is a gene name, sensitising/mutation/positive are qualifiers
        assert "egfr" not in tokens
        assert tokens == frozenset({"non", "small", "cell", "lung", "cancer"})

    def test_removes_parenthetical(self):
        tokens = condition_tokens("Non Small Cell Lung Cancer (Stage III)")
        assert tokens == frozenset({"non", "small", "cell", "lung", "cancer"})

    def test_breast_cancer(self):
        tokens = condition_tokens("Breast Cancer")
        assert tokens == frozenset({"breast", "cancer"})

    def test_melanoma(self):
        tokens = condition_tokens("Advanced Melanoma")
        assert tokens == frozenset({"melanoma"})

    def test_leukemia_variant(self):
        tokens = condition_tokens("Acute Myeloid Leukaemia")
        # leukaemia -> leukemia
        assert "leukemia" in tokens
        assert "leukaemia" not in tokens

    def test_abbreviation_nsclc(self):
        tokens = condition_tokens("NSCLC")
        assert tokens == frozenset({"non", "small", "cell", "lung", "cancer"})

    def test_empty_string(self):
        assert condition_tokens("") == frozenset()

    def test_hyphen_normalization(self):
        """Non-Small and Non Small should produce the same tokens."""
        a = condition_tokens("Non-Small Cell Lung Cancer")
        b = condition_tokens("Non Small Cell Lung Cancer")
        assert a == b


class TestConditionsOverlap:
    """Test Jaccard-based condition comparison."""

    def test_same_disease_different_qualifiers(self):
        assert conditions_overlap(
            ["Locally Advanced or Metastatic EGFR Sensitising "
             "Mutation Positive Non Small Cell Lung Cancer"],
            ["Non-Small Cell Lung Cancer"],
        )

    def test_nsclc_variants_match(self):
        assert conditions_overlap(
            ["Advanced Non Small Cell Lung Cancer"],
            ["Stage IB-IIIA Non-small Cell Lung Carcinoma"],
        )

    def test_different_diseases_no_overlap(self):
        assert not conditions_overlap(
            ["Non-Small Cell Lung Cancer"],
            ["Breast Cancer"],
        )

    def test_empty_lists(self):
        assert not conditions_overlap([], ["Breast Cancer"])
        assert not conditions_overlap(["Breast Cancer"], [])
        assert not conditions_overlap([], [])

    def test_custom_threshold(self):
        # With very high threshold, similar but not identical may fail
        # "Small Cell Lung Cancer" vs "Non-Small Cell Lung Cancer"
        # tokens: {small,cell,lung,cancer} vs {non,small,cell,lung,cancer}
        # Jaccard = 4/5 = 0.8, which is < 1.0
        assert not conditions_overlap(
            ["Non-Small Cell Lung Cancer"],
            ["Small Cell Lung Cancer"],
            threshold=1.0,  # Exact match only
        )

    def test_abbreviation_overlap(self):
        assert conditions_overlap(["NSCLC"], ["Non-Small Cell Lung Cancer"])


class TestIsCombinationTrial:
    """Test combination trial detection from arm/intervention data."""

    def test_flaura_monotherapy(self, trial_flaura, asset_drug_names):
        assert not is_combination_trial(trial_flaura, asset_drug_names)

    def test_flaura2_combination(self, trial_flaura2, asset_drug_names):
        assert is_combination_trial(trial_flaura2, asset_drug_names)

    def test_laura_monotherapy(self, trial_laura, asset_drug_names):
        assert not is_combination_trial(trial_laura, asset_drug_names)

    def test_adaura_monotherapy(self, trial_adaura, asset_drug_names):
        assert not is_combination_trial(trial_adaura, asset_drug_names)

    def test_without_asset_names(self, trial_flaura2):
        """Without asset names, uses raw count >= 2."""
        # FLAURA2 experimental arm has Pemetrexed/Carboplatin and
        # Pemetrexed/Cisplatin — 2 non-placebo drugs
        assert is_combination_trial(trial_flaura2)

    def test_comparator_spanning_both_arms_not_combo(self, asset_drug_names):
        """AURA3-like trial: 'Chemotherapy' spans both arms → not a combo."""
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

        trial = TrialNormalized(
            nct_id="NCT00000001",
            brief_title="Osimertinib vs Chemotherapy",
            overall_status=TrialStatus.COMPLETED,
            first_posted=date(2014, 6, 3),
            study_type=StudyType.INTERVENTIONAL,
            phases=[TrialPhase.PHASE_3],
            enrollment=Enrollment(count=419, type="Actual"),
            conditions=["NSCLC"],
            interventions=[
                Intervention(
                    type="Drug",
                    name="osimertinib",
                    arm_group_labels=["Osimertinib"],
                ),
                Intervention(
                    type="Drug",
                    name="Chemotherapy",
                    arm_group_labels=["Osimertinib", "Platinum Chemo"],
                ),
            ],
            arms=[
                Arm(label="Osimertinib", type="EXPERIMENTAL"),
                Arm(label="Platinum Chemo", type="ACTIVE_COMPARATOR"),
            ],
            primary_outcomes=[OutcomeMeasure(measure="PFS")],
            lead_sponsor="AstraZeneca",
            provenance=Provenance(
                url="https://example.com",
                fetched_at=datetime.utcnow(),
                content_hash=ContentHash.from_string("test"),
                http_status=200,
                content_type="application/json",
            ),
        )
        # "Chemotherapy" is on the ACTIVE_COMPARATOR arm → excluded
        assert not is_combination_trial(trial, asset_drug_names)

    def test_flaura_without_asset_names(self, trial_flaura):
        """Without asset names, FLAURA has 1 non-placebo drug in exp arm."""
        # Experimental arm: AZD9291 + Placebo Erlotinib + Placebo Gefitinib
        # After filtering placebos: AZD9291 only → 1 drug → not combo
        assert not is_combination_trial(trial_flaura)


class TestDetectTreatmentSetting:
    """Test treatment setting inference."""

    def test_flaura_metastatic_1l(self, trial_flaura):
        assert detect_treatment_setting(trial_flaura) == TreatmentSetting.METASTATIC_1L

    def test_flaura2_metastatic_1l(self, trial_flaura2):
        assert detect_treatment_setting(trial_flaura2) == TreatmentSetting.METASTATIC_1L

    def test_laura_maintenance(self, trial_laura):
        assert detect_treatment_setting(trial_laura) == TreatmentSetting.MAINTENANCE

    def test_adaura_adjuvant(self, trial_adaura):
        assert detect_treatment_setting(trial_adaura) == TreatmentSetting.ADJUVANT

    def test_2l_plus_from_prior_progression(self, trial_p1):
        """AURA title says 'Who Progressed on Prior Therapy' → 2L+."""
        setting = detect_treatment_setting(trial_p1)
        assert setting == TreatmentSetting.METASTATIC_2L_PLUS


class TestFirstSharedCondition:
    """Test shared condition detection."""

    def test_exact_match(self, trial_p3, trial_flaura2):
        """Both have 'Non-Small Cell Lung Cancer' variant."""
        result = first_shared_condition(trial_p3, trial_flaura2)
        assert result is not None

    def test_token_fallback(self, trial_flaura, trial_adaura):
        """FLAURA has long EGFR condition, ADAURA has stage-qualified condition."""
        result = first_shared_condition(trial_flaura, trial_adaura)
        assert result is not None

    def test_different_diseases_no_match(self, trial_p1):
        """Create a breast cancer trial to verify no match."""
        from trial_data.models.trial import StudyType, TrialNormalized, TrialStatus

        breast = TrialNormalized(
            nct_id="NCT00000001",
            brief_title="Breast Cancer Trial",
            overall_status=TrialStatus.COMPLETED,
            study_type=StudyType.INTERVENTIONAL,
            conditions=["Breast Cancer"],
            provenance=trial_p1.provenance,
        )
        assert first_shared_condition(trial_p1, breast) is None

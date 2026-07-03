"""Token-based condition comparison and trial analysis utilities.

Generalizable across all therapeutic areas — no drug-specific patterns.
Uses token extraction + Jaccard similarity instead of regex normalization.
"""

from __future__ import annotations

import re
from enum import StrEnum

from trial_data.models.trial import TrialNormalized

# ---------------------------------------------------------------------------
# Clinical qualifier tokens — modify but don't define a disease identity.
# Generic across all therapeutic areas.
# ---------------------------------------------------------------------------

_CLINICAL_QUALIFIERS: frozenset[str] = frozenset({
    # Stage / severity
    "advanced", "early", "late", "mild", "moderate", "severe",
    "metastatic", "locally", "unresectable", "inoperable",
    "recurrent", "relapsed", "refractory", "resistant", "progressive",
    # Treatment context
    "first", "second", "third", "line", "untreated", "pretreated",
    "treatment", "naive",
    # Biomarker qualifiers
    "positive", "negative", "sensitising", "sensitizing",
    "mutation", "mutant", "mutated", "wild", "type", "wildtype",
    "expressing", "overexpressing", "amplified", "altered",
    "rearranged", "fusion",
    # Demographics
    "adult", "pediatric", "paediatric", "elderly",
    # Connectors / articles
    "or", "and", "with", "without", "in", "the", "of", "a", "an",
    # Other common qualifiers
    "primary", "secondary", "de", "novo", "newly", "diagnosed",
    "confirmed", "documented", "selected", "eligible",
})

# ---------------------------------------------------------------------------
# Medical synonym normalization — variant → canonical form.
# ---------------------------------------------------------------------------

_MEDICAL_SYNONYMS: dict[str, str] = {
    # Spelling variants
    "carcinoma": "cancer",
    "carcinomas": "cancer",
    "neoplasm": "cancer",
    "neoplasms": "cancer",
    "tumour": "tumor",
    "tumours": "tumors",
    "leukaemia": "leukemia",
    "cancers": "cancer",
    "lymphomas": "lymphoma",
    "sarcomas": "sarcoma",
    "melanomas": "melanoma",
    "oesophageal": "esophageal",
    "haematological": "hematological",
    "haematologic": "hematologic",
    # Common abbreviations → expanded form tokens
    "nsclc": "non small cell lung cancer",
    "sclc": "small cell lung cancer",
    "tnbc": "triple negative breast cancer",
    "hcc": "hepatocellular cancer",
    "crc": "colorectal cancer",
    "rcc": "renal cell cancer",
    "dlbcl": "diffuse large b cell lymphoma",
    "aml": "acute myeloid leukemia",
    "cml": "chronic myeloid leukemia",
    "cll": "chronic lymphocytic leukemia",
    "gist": "gastrointestinal stromal tumor",
}

# ---------------------------------------------------------------------------
# Regex patterns for structured descriptors (universal, not drug-specific).
# ---------------------------------------------------------------------------

_STAGE_RE = re.compile(r"\bstage\s+[ivxabc0-9/-]+\b")
_GRADE_RE = re.compile(r"\bgrade\s+[ivx0-9]+\b")
_PARENS_RE = re.compile(r"\([^)]*\)")

# Biomarker gene names — stripped because they qualify, not define, the disease.
# E.g., "EGFR NSCLC" and "ALK NSCLC" are both NSCLC for disease matching.
_GENE_NAMES: frozenset[str] = frozenset({
    "egfr", "braf", "kras", "alk", "ros1", "ntrk", "her2", "her3",
    "brca", "brca1", "brca2", "fgfr", "met", "ret", "mek", "raf",
    "pik3ca", "tp53", "apc", "kit", "pdgfra", "jak2", "bcr",
    "abl", "flt3", "idh1", "idh2", "npm1", "msi", "mmr",
})

# Minimum Jaccard similarity to consider two conditions the same disease.
CONDITION_SIMILARITY_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Token extraction
# ---------------------------------------------------------------------------


def condition_tokens(condition: str) -> frozenset[str]:
    """Extract core disease identity tokens from a condition string.

    Strips clinical qualifiers, stage/grade descriptors, biomarker gene
    names, and normalizes medical synonyms. The resulting token set
    represents the core disease identity for comparison.
    """
    s = condition.lower()
    # Remove parenthetical content: "(Stage III)" -> ""
    s = _PARENS_RE.sub("", s)
    # Remove stage/grade descriptors
    s = _STAGE_RE.sub("", s)
    s = _GRADE_RE.sub("", s)
    # Replace hyphens with spaces for consistent tokenization
    s = s.replace("-", " ")
    # Tokenize
    tokens = s.split()

    result: list[str] = []
    for token in tokens:
        # Strip punctuation from edges
        token = token.strip(".,;:()")
        if not token or len(token) <= 1:
            continue
        # Skip clinical qualifiers and gene names
        if token in _CLINICAL_QUALIFIERS or token in _GENE_NAMES:
            continue
        # Apply synonym mapping (may expand abbreviations)
        synonym = _MEDICAL_SYNONYMS.get(token)
        if synonym:
            # Abbreviation expansions may produce multiple tokens
            result.extend(synonym.split())
        else:
            result.append(token)

    return frozenset(result)


# ---------------------------------------------------------------------------
# Condition comparison
# ---------------------------------------------------------------------------


def conditions_overlap(
    conditions_a: list[str],
    conditions_b: list[str],
    threshold: float = CONDITION_SIMILARITY_THRESHOLD,
) -> bool:
    """Return True if any pair of conditions exceeds Jaccard similarity.

    Jaccard = |A ∩ B| / |A ∪ B|. Default threshold 0.5 ensures that
    different string representations of the same disease match, while
    truly different diseases do not.
    """
    for cond_a in conditions_a:
        tokens_a = condition_tokens(cond_a)
        if not tokens_a:
            continue
        for cond_b in conditions_b:
            tokens_b = condition_tokens(cond_b)
            if not tokens_b:
                continue
            intersection = tokens_a & tokens_b
            union = tokens_a | tokens_b
            jaccard = len(intersection) / len(union) if union else 0.0
            if jaccard >= threshold:
                return True
    return False


def first_shared_condition(
    source: TrialNormalized,
    target: TrialNormalized,
    threshold: float = CONDITION_SIMILARITY_THRESHOLD,
) -> str | None:
    """Return the first condition from source that matches a target condition.

    Tries exact case-insensitive match first, then falls back to
    token-based Jaccard similarity.
    """
    # Exact match
    src_map = {c.lower(): c for c in source.conditions}
    tgt_lower = {c.lower() for c in target.conditions}
    for key, original in src_map.items():
        if key in tgt_lower:
            return original

    # Token similarity fallback
    for cond_a in source.conditions:
        tokens_a = condition_tokens(cond_a)
        if not tokens_a:
            continue
        for cond_b in target.conditions:
            tokens_b = condition_tokens(cond_b)
            if not tokens_b:
                continue
            intersection = tokens_a & tokens_b
            union = tokens_a | tokens_b
            jaccard = len(intersection) / len(union) if union else 0.0
            if jaccard >= threshold:
                return cond_a
    return None


# ---------------------------------------------------------------------------
# Combination trial detection
# ---------------------------------------------------------------------------


def is_combination_trial(
    trial: TrialNormalized,
    asset_drug_names: set[str] | None = None,
) -> bool:
    """Detect whether a trial is a combination study.

    Checks the EXPERIMENTAL arm for non-asset, non-placebo drug
    interventions. Falls back to all interventions when arm data is
    incomplete.
    """
    exp_labels = {
        arm.label
        for arm in trial.arms
        if arm.type and "EXPERIMENTAL" in arm.type.upper()
    }
    comparator_labels = {
        arm.label
        for arm in trial.arms
        if arm.type
        and any(
            kw in arm.type.upper()
            for kw in ("COMPARATOR", "PLACEBO", "NO_INTERVENTION", "SHAM")
        )
    }

    # Collect drug interventions assigned to experimental arms
    exp_drugs: set[str] = set()
    for interv in trial.interventions:
        if interv.type.upper() not in ("DRUG", "BIOLOGICAL"):
            continue
        if exp_labels:
            in_exp = any(label in exp_labels for label in interv.arm_group_labels)
            in_comparator = any(
                label in comparator_labels for label in interv.arm_group_labels
            )
            # If a drug is assigned to a comparator arm, it's likely the
            # control treatment rather than a combination partner.  This
            # heuristic is imperfect — CT.gov sometimes mis-maps
            # interventions to arms.  LLM validation should review
            # combination classifications.
            if in_exp and not in_comparator:
                exp_drugs.add(interv.name)
        else:
            # No arm annotations — include all drug interventions
            exp_drugs.add(interv.name)

    # Filter out placebos
    non_placebo = {
        name for name in exp_drugs
        if not name.lower().startswith("placebo")
    }

    if asset_drug_names:
        asset_lower = {n.lower() for n in asset_drug_names}
        non_asset = {
            name for name in non_placebo
            if not any(asset_name in name.lower() for asset_name in asset_lower)
        }
        return len(non_asset) > 0

    return len(non_placebo) >= 2


# ---------------------------------------------------------------------------
# Treatment setting detection
# ---------------------------------------------------------------------------


class TreatmentSetting(StrEnum):
    """Inferred treatment setting for a trial."""

    ADJUVANT = "adjuvant"
    NEOADJUVANT = "neoadjuvant"
    MAINTENANCE = "maintenance"
    LOCALLY_ADVANCED = "locally_advanced"
    METASTATIC_2L_PLUS = "metastatic_2l_plus"
    METASTATIC_1L = "metastatic_1l"
    UNKNOWN = "unknown"


def detect_treatment_setting(trial: TrialNormalized) -> str:
    """Infer treatment setting from condition strings and titles.

    Priority order (first match wins):
    1. adjuvant (not neoadjuvant)
    2. neoadjuvant
    3. maintenance
    4. locally_advanced (stage III without metastatic)
    5. metastatic_2l_plus (second-line, previously treated, refractory)
    6. metastatic_1l (metastatic, advanced, first-line, stage IV)
    7. unknown
    """
    cond_text = " ".join(trial.conditions).lower()
    title_text = (
        (trial.brief_title or "").lower()
        + " "
        + (trial.official_title or "").lower()
    )
    all_text = cond_text + " " + title_text

    # 1. Adjuvant (but not neoadjuvant)
    if re.search(r"\badjuvant\b", all_text) and not re.search(
        r"\bneo-?adjuvant\b", all_text
    ):
        return TreatmentSetting.ADJUVANT

    # 2. Neoadjuvant
    if re.search(r"\bneo-?adjuvant\b", all_text):
        return TreatmentSetting.NEOADJUVANT

    # 3. Maintenance
    if re.search(r"\bmaintenance\b", all_text):
        return TreatmentSetting.MAINTENANCE

    # 4. Locally advanced (stage III, no metastatic)
    if re.search(r"\bstage\s*iii\b", all_text) and "metastatic" not in all_text:
        return TreatmentSetting.LOCALLY_ADVANCED

    # 5. Second-line+ (generalisable patterns, not drug-specific)
    if re.search(
        r"\bsecond[- ]?line\b|\b2l\b|\bthird[- ]?line\b|\b3l\b"
        r"|\bpreviously treated\b|\bprior treatment\b"
        r"|\bafter.*progression\b|\bresistant\b|\brefractory\b"
        r"|\bprogressed on prior\b|\bwho have progressed\b"
        r"|\bwho progressed\b|\bprogressed\b.*\bprior\b.*\btherapy\b"
        r"|\bafter previous\b.*\btherapy\b"
        r"|\brelapsed\b.*\bafter\b"
        r"|\bprogressed\b.*\bfollowing\b"
        r"|\bfailed\b.*\bprior\b",
        all_text,
    ):
        return TreatmentSetting.METASTATIC_2L_PLUS

    # 6. First-line / metastatic / advanced
    if re.search(
        r"\bfirst[- ]?line\b|\b1l\b|\bmetastatic\b"
        r"|\badvanced\b|\bstage\s*iv\b|\blocally advanced\b",
        all_text,
    ):
        return TreatmentSetting.METASTATIC_1L

    return TreatmentSetting.UNKNOWN

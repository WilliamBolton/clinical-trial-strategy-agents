"""Multi-label trial role classification from ClinicalTrials.gov fields."""

from __future__ import annotations

import re

from trial_data.models.trial import StudyType, TrialNormalized, TrialRole

# Phase value threshold: Phase 2+ counts as efficacy, below as safety.
_EFFICACY_PHASE_THRESHOLD = 2.0

# Phase order for computing max phase value.
_PHASE_VALUES: dict[str, float] = {
    "Early Phase 1": 0.5,
    "Phase 1": 1.0,
    "Phase 1/Phase 2": 1.5,
    "Phase 2": 2.0,
    "Phase 2/Phase 3": 2.5,
    "Phase 3": 3.0,
    "Phase 4": 4.0,
}

# --- Regex patterns for title/endpoint based detection ---

_PK_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"pharmacokinetic",
        r"\bpk\s+study",
        r"\bpk\b.*\bhealthy",
        r"drug.?interaction",
        r"mass\s+balance",
        r"\babsorption\b",
        r"\bexcretion\b",
        r"hepatic\s+impairment",
        r"renal\s+impairment",
        r"food.?effect",
        r"\badme\b",
    ]
]

_FORMULATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"bioequivalence",
        r"bioavailability.*(?:tablet|formulation|capsule)",
        r"relative\s+bioavailability",
    ]
]

_DOSE_FINDING_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"dose.?(?:finding|escalat|rang|explor|limit|tolerab)",
        r"maximum\s+tolerated\s+dose",
        r"\bmtd\b",
        r"first.?in.?human",
        r"\bfih\b",
    ]
]

_COMBINATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"combin(?:ation|ed)\s+(?:with|therapy)",
        r"(?:plus|and)\s+\w+(?:mab|nib|lib|zumab|tinib)",
        r"in\s+combination",
        r"doublet|triplet",
    ]
]

_BIOMARKER_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"biomarker",
        r"\bctdna\b",
        r"circulating\s+tumor\s+dna",
        r"liquid\s+biopsy",
        r"predictive\s+marker",
        r"companion\s+diagnostic",
        r"\bt790m\b",
        r"\begfr\s+mutation",
    ]
]

_PREVENTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"adjuvant",
        r"neoadjuvant",
        r"prevention",
        r"prophyla",
        r"chemo.?prevention",
    ]
]

_RWE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"real.?world",
        r"registry",
        r"retrospective",
        r"chart\s+review",
        r"claims\s+data",
        r"electronic\s+health\s+record",
        r"\behr\b",
        r"named\s+patient",
    ]
]


def _matches_any(text: str, patterns: list[re.Pattern[str]]) -> bool:
    return any(p.search(text) for p in patterns)


def _max_phase_value(trial: TrialNormalized) -> float:
    if not trial.phases:
        return 0.0
    return max(_PHASE_VALUES.get(p.value, 0.0) for p in trial.phases)


def classify_trial_roles(trial: TrialNormalized) -> list[TrialRole]:
    """Classify a trial's roles in a development program (multi-label).

    Returns all applicable roles, ordered by priority. The first role
    is the "primary" role for backward compatibility.
    """
    roles: list[TrialRole] = []
    title_text = " ".join(t for t in [trial.brief_title, trial.official_title] if t)
    endpoint_text = " ".join(
        o.measure for o in (trial.primary_outcomes or []) if o.measure
    )
    all_text = f"{title_text} {endpoint_text}"
    purpose = (trial.primary_purpose or "").upper()
    phase_val = _max_phase_value(trial)

    # --- Study type overrides (always first) ---
    if trial.study_type == StudyType.EXPANDED_ACCESS:
        roles.append(TrialRole.EXPANDED_ACCESS)
        return roles

    if trial.study_type == StudyType.OBSERVATIONAL:
        roles.append(TrialRole.OBSERVATIONAL)
        # Observational can also be RWE
        if _matches_any(all_text, _RWE_PATTERNS):
            roles.append(TrialRole.REAL_WORLD_EVIDENCE)
        return roles

    # --- Primary purpose → efficacy/safety ---
    if "TREATMENT" in purpose:
        if phase_val >= _EFFICACY_PHASE_THRESHOLD:
            roles.append(TrialRole.EFFICACY)
        else:
            roles.append(TrialRole.SAFETY)
    elif "PREVENTION" in purpose:
        roles.append(TrialRole.PREVENTION)
    elif "DIAGNOSTIC" in purpose:
        roles.append(TrialRole.DIAGNOSTIC)
    elif "BASIC" in purpose or "BASIC_SCIENCE" in purpose:
        roles.append(TrialRole.PK_ADME)

    # --- Title/endpoint pattern matching (additive labels) ---
    if _matches_any(all_text, _PK_PATTERNS):
        if TrialRole.PK_ADME not in roles:
            roles.append(TrialRole.PK_ADME)

    if _matches_any(all_text, _FORMULATION_PATTERNS):
        roles.append(TrialRole.FORMULATION)

    if _matches_any(all_text, _DOSE_FINDING_PATTERNS):
        roles.append(TrialRole.DOSE_FINDING)

    if _matches_any(all_text, _COMBINATION_PATTERNS):
        roles.append(TrialRole.COMBINATION)

    if _matches_any(all_text, _BIOMARKER_PATTERNS):
        roles.append(TrialRole.BIOMARKER)

    if _matches_any(all_text, _PREVENTION_PATTERNS):
        if TrialRole.PREVENTION not in roles:
            roles.append(TrialRole.PREVENTION)

    if _matches_any(all_text, _RWE_PATTERNS):
        roles.append(TrialRole.REAL_WORLD_EVIDENCE)

    # --- Phase 4 → post-marketing ---
    if phase_val >= 4.0:
        roles.append(TrialRole.POST_MARKETING)

    # --- Safety from primary endpoint if not already tagged ---
    if TrialRole.SAFETY not in roles and TrialRole.EFFICACY not in roles:
        safety_keywords = re.compile(
            r"safety|tolerability|adverse\s+event|toxicity|side\s+effect",
            re.IGNORECASE,
        )
        if endpoint_text and safety_keywords.search(endpoint_text):
            roles.append(TrialRole.SAFETY)

    # --- Fallback ---
    if not roles:
        if title_text:
            # One more attempt: check if title suggests efficacy
            if phase_val >= _EFFICACY_PHASE_THRESHOLD:
                roles.append(TrialRole.EFFICACY)
            elif phase_val > 0:
                roles.append(TrialRole.SAFETY)
            else:
                roles.append(TrialRole.OTHER)
        else:
            roles.append(TrialRole.OTHER)

    return roles



"""FDA approval → pivotal trial linker.

Extracts trial references from FDA clinical review PDFs and maps each
approval to the specific trials that supported it. Used for computing
per-window reward in the offline RL pipeline.

Two-pass extraction:
1. Regex: NCT IDs (NCT followed by 8 digits) and known trial acronyms
2. Acronym → NCT ID mapping from trial metadata
"""

from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ApprovalRecord:
    """A single FDA approval event linked to pivotal trials."""

    application_number: str
    submission_type: str  # ORIG or SUPPL
    submission_number: str
    approval_date: date
    pivotal_acronyms: list[str] = field(default_factory=list)
    pivotal_nct_ids: list[str] = field(default_factory=list)
    approved_indication: str = ""  # Extracted from review text
    review_text_excerpt: str = ""


def extract_approvals_from_raw(
    raw_dir: Path,
    acronym_to_nct: dict[str, list[str]] | None = None,
) -> list[ApprovalRecord]:
    """Extract approval records from drugs@FDA raw data.

    Args:
        raw_dir: Path to a drug's raw data directory. Can be a specific
            collection date (data/raw/tagrisso/2026-03-18/) or the parent
            directory (data/raw/tagrisso/) — in which case ALL collection
            dates are scanned for FDA reviews.
        acronym_to_nct: Mapping from trial acronym to NCT IDs for linking.

    Returns:
        List of ApprovalRecord with linked pivotal trials.
    """
    # Collect FDA directories from all collection dates
    fda_dirs: list[Path] = []
    fda_dir = raw_dir / "drugs_at_fda"
    if fda_dir.exists():
        fda_dirs.append(fda_dir)
    else:
        # raw_dir might be the parent — scan all date subdirectories
        for sub in sorted(raw_dir.iterdir()):
            sub_fda = sub / "drugs_at_fda"
            if sub_fda.exists():
                fda_dirs.append(sub_fda)

    if not fda_dirs:
        logger.warning("No drugs_at_fda directory under: %s", raw_dir)
        return []

    # Pass 1: Collect all review PDFs from ALL dates, deduplicate
    best_reviews: dict[str, dict] = {}
    for fda_dir in fda_dirs:
        for f in fda_dir.glob("*.json"):
            try:
                raw = json.loads(f.read_text())
                content = json.loads(base64.b64decode(raw["content_base64"]))
            except (json.JSONDecodeError, KeyError, Exception):
                continue

            kind = content.get("_drugs_at_fda_kind", "")
            if kind != "review_pdf" or content.get("submission_status") != "AP":
                continue

            text = content.get("extracted_text") or ""
            sub_type = content.get("submission_type", "")
            sub_num = content.get("submission_number", "")
            doc_date = content.get("doc_date", "")
            key = f"{sub_type}{sub_num}"

            if key not in best_reviews or len(text) > len(best_reviews[key].get("text", "")):
                best_reviews[key] = {
                    "app": content.get("application_number", ""),
                    "sub_type": sub_type,
                    "sub_num": sub_num,
                    "date": doc_date,
                    "text": text,
                }

    # Build a set of all known NCT IDs for direct matching
    all_known_ncts: set[str] = set()
    if acronym_to_nct:
        for ncts in acronym_to_nct.values():
            all_known_ncts.update(ncts)

    # Pass 2: Extract trial references from each review
    records: list[ApprovalRecord] = []
    for key, review in sorted(best_reviews.items()):
        text = review["text"]

        # Strategy 1: Extract NCT IDs directly from text
        # Filter to only NCT IDs that are in our trial database
        text_nct_ids = set(re.findall(r"NCT\d{8}", text))
        linked_ncts = sorted(text_nct_ids & all_known_ncts) if all_known_ncts else sorted(text_nct_ids)

        # Strategy 2: Match trial acronyms (compound forms like KEYNOTE-024)
        matched_acronyms = []
        if acronym_to_nct:
            # Match patterns: KEYNOTE-024, KEYNOTE 024, CHECKMATE649, CheckMate 649
            compound_matches = set(
                re.findall(r"\b([A-Za-z][\w]*[-\s]?\d+)\b", text)
            )
            # Also match plain uppercase words
            plain_matches = set(re.findall(r"\b([A-Z][A-Za-z]{2,})\b", text))
            all_text_tokens = compound_matches | plain_matches

            for token in all_text_tokens:
                # Normalize: uppercase, remove spaces/hyphens for matching
                token_upper = token.upper().strip()
                # Try exact match first
                if token_upper in acronym_to_nct:
                    matched_acronyms.append(token_upper)
                    for nct in acronym_to_nct[token_upper]:
                        if nct not in linked_ncts:
                            linked_ncts.append(nct)
                    continue
                # Try with hyphen/space normalization: "KEYNOTE 024" → "KEYNOTE-024"
                normalized = re.sub(r"\s+", "-", token_upper)
                if normalized in acronym_to_nct:
                    matched_acronyms.append(normalized)
                    for nct in acronym_to_nct[normalized]:
                        if nct not in linked_ncts:
                            linked_ncts.append(nct)
                    continue
                # Try prefix match: "KEYNOTE" matches "KEYNOTE-024"
                for acro_key in acronym_to_nct:
                    if acro_key.startswith(token_upper) or token_upper.startswith(acro_key):
                        if acro_key not in _EXCLUDED_ACRONYMS and token_upper not in _EXCLUDED_ACRONYMS:
                            matched_acronyms.append(acro_key)
                            for nct in acronym_to_nct[acro_key]:
                                if nct not in linked_ncts:
                                    linked_ncts.append(nct)

        # Parse date
        date_str = review["date"]
        try:
            approval_date = date(
                int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8])
            )
        except (ValueError, IndexError):
            logger.warning("Cannot parse date: %s", date_str)
            continue

        # Extract approved indication from review text
        approved_indication = _extract_indication_from_review(text)

        records.append(ApprovalRecord(
            application_number=review["app"],
            submission_type=review["sub_type"],
            submission_number=review["sub_num"],
            approval_date=approval_date,
            pivotal_acronyms=sorted(set(matched_acronyms)),
            pivotal_nct_ids=sorted(set(linked_ncts)),
            approved_indication=approved_indication,
            review_text_excerpt=text[:500] if text else "",
        ))

    return records


# Common oncology / medical terms that should NOT match as trial acronyms
_EXCLUDED_ACRONYMS = {
    "NSCLC", "SCLC", "EGFR", "BRAF", "KRAS", "NRAS", "ROS1", "BRCA",
    "HER2", "HER", "PCA", "CRC", "GIST", "AML", "CML", "CLL", "ALL",
    "NHL", "DLBCL", "RCC", "HCC", "GBM", "TNBC", "NDA", "BLA", "FDA",
    "EMA", "CHMP", "NICE", "NCCN", "ASCO", "ESMO", "AACR", "EORTC",
    "ECOG", "WHO", "CTCAE", "RECIST", "ICH", "GCP", "IND", "CMC",
    "SPRING", "ACTIVE", "ATTACK", "BLOOM", "BLOSSOM", "BELLA", "FLAME",
    "ROSE", "COC", "GPS", "TOP", "SELECT", "RAISE", "RELAY", "REVEAL",
    "PROFILE", "PRECISE", "REMAIN", "REFLECT", "REVIVE", "STEREO",
    "TARGET", "TREASURE", "ANOTHER", "LOTS", "KOREA",
}


def build_acronym_map(trials: dict) -> dict[str, list[str]]:
    """Build acronym → NCT ID mapping from trial metadata.

    Stores both the full acronym (e.g., KEYNOTE-024) and the prefix
    (e.g., KEYNOTE) for flexible matching against FDA review text.

    Args:
        trials: Dict of {nct_id: TrialNormalized}

    Returns:
        Dict mapping uppercase acronym to list of NCT IDs.
    """
    acronym_map: dict[str, list[str]] = {}
    for nct_id, trial in trials.items():
        if trial.acronym:
            clean = trial.acronym.strip().upper()
            if not clean or len(clean) < 3:
                continue

            # Store full acronym (e.g., "KEYNOTE-024")
            if clean not in _EXCLUDED_ACRONYMS:
                acronym_map.setdefault(clean, []).append(nct_id)

            # Also store normalized form (spaces → hyphens)
            normalized = re.sub(r"\s+", "-", clean)
            if normalized != clean and normalized not in _EXCLUDED_ACRONYMS:
                acronym_map.setdefault(normalized, []).append(nct_id)

            # Also store prefix (e.g., "KEYNOTE" from "KEYNOTE-024")
            # This allows matching "KEYNOTE" in review text to any KEYNOTE trial
            prefix = re.split(r"[-\s_]", clean)[0]
            if prefix and len(prefix) >= 3 and prefix not in _EXCLUDED_ACRONYMS:
                acronym_map.setdefault(prefix, []).append(nct_id)

    return acronym_map


def _extract_indication_from_review(text: str) -> str:
    """Extract the approved indication from FDA review text using regex.

    Looks for patterns like:
    - "indicated for the treatment of patients with metastatic EGFR+ NSCLC"
    - "approved for first-line treatment of advanced NSCLC"
    - "indication: treatment of adult patients with..."
    """
    if not text:
        return ""

    patterns = [
        # "is indicated for [the treatment of] ..."
        r"(?:is\s+)?(?:indicated|approved)\s+for\s+(?:the\s+)?(?:treatment\s+of\s+)?"
        r"(?:adult\s+)?(?:patients\s+with\s+)?(.{15,150}?)(?:\.|,\s*(?:who|whose|based|in\s+combination))",
        # "indication: ..."
        r"[Ii]ndication[s]?\s*[:]\s*(.{15,150}?)(?:\.|$)",
        # "supplement ... to include [treatment of] ..."
        r"supplement\s+.{0,50}?(?:to\s+include|for)\s+(?:the\s+)?(?:treatment\s+of\s+)?"
        r"(?:patients\s+with\s+)?(.{15,150}?)(?:\.|$)",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text[:3000], re.IGNORECASE)
        if matches:
            indication = matches[0].strip()
            indication = re.sub(r"\s+(?:The|This|Based|See|Refer).*$", "", indication)
            return indication[:200]

    # Fallback: extract disease mentions from the INDICATION section only
    # (not full text, to avoid false matches from background/literature sections)
    # Look for indication-like sections first
    text_lower = text[:5000].lower()
    indication_section = ""
    for marker in ["indication", "approval for", "approved for", "supplement for"]:
        idx = text_lower.find(marker)
        if idx >= 0:
            indication_section = text_lower[idx : idx + 500]
            break
    # If no indication section found, use first 1000 chars (title/summary area)
    if not indication_section:
        indication_section = text_lower[:1000]

    disease_patterns = [
        (r"non.?small cell lung cancer|nsclc", "NSCLC"),
        (r"small cell lung cancer(?! non)|sclc", "SCLC"),
        (r"chronic myeloid leukemia|chronic myelogenous leukemia", "CML"),
        (r"gastrointestinal stromal tumor", "GIST"),
        (r"acute lymphoblastic leukemia", "ALL"),
        (r"myelodysplastic syndrome", "MDS"),
        (r"hypereosinophilic syndrome", "hypereosinophilic syndrome"),
        (r"dermatofibrosarcoma protuberans", "dermatofibrosarcoma protuberans"),
        (r"breast cancer", "breast cancer"),
        (r"melanoma", "melanoma"),
        (r"renal cell carcinoma|kidney cancer", "renal cell carcinoma"),
        (r"hepatocellular carcinoma|liver cancer", "hepatocellular carcinoma"),
        (r"colorectal cancer", "colorectal cancer"),
        (r"ovarian cancer", "ovarian cancer"),
        (r"prostate cancer", "prostate cancer"),
        (r"multiple myeloma", "multiple myeloma"),
        (r"lymphoma", "lymphoma"),
        (r"urothelial|bladder cancer", "urothelial cancer"),
        (r"gastric cancer|stomach cancer", "gastric cancer"),
        (r"pancreatic cancer", "pancreatic cancer"),
        (r"head and neck", "head and neck cancer"),
        (r"thyroid cancer", "thyroid cancer"),
        (r"endometrial cancer", "endometrial cancer"),
        (r"cervical cancer", "cervical cancer"),
        (r"mesothelioma", "mesothelioma"),
    ]
    for pattern, disease in disease_patterns:
        if re.search(pattern, indication_section):
            return disease

    return ""


def link_approvals_to_windows(
    approvals: list[ApprovalRecord],
    window_actions_by_window: dict[str, list[str]],
) -> dict[str, list[ApprovalRecord]]:
    """Map approvals to temporal windows based on pivotal trial membership.

    Args:
        approvals: List of ApprovalRecord with pivotal_nct_ids.
        window_actions_by_window: Dict of {window_id: [nct_ids in that window]}

    Returns:
        Dict of {window_id: [ApprovalRecords linked to trials in that window]}
    """
    result: dict[str, list[ApprovalRecord]] = {}
    for window_id, window_ncts in window_actions_by_window.items():
        window_set = set(window_ncts)
        for approval in approvals:
            if window_set & set(approval.pivotal_nct_ids):
                result.setdefault(window_id, []).append(approval)
    return result

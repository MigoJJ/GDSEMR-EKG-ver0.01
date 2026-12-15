"""
EKG-GDS-2026: Clinical Rules Engine (STEMI & KCD-10).

Implements the Fourth Universal Definition of Myocardial Infarction:
- Age & Sex specific J-point ST-segment elevation thresholds
- Contiguous anatomical lead group criteria
- Reciprocal ST depression detection
- KCD-10 disease code mappings (not yet implemented)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


CONTIGUOUS_GROUPS = {
    "ANTERIOR": ["V1", "V2", "V3", "V4"],
    "INFERIOR": ["II", "III", "aVF"],
    "LATERAL":  ["I", "aVL", "V5", "V6"],
}

RECIPROCAL_PAIRS = {
    "INFERIOR": ["I", "aVL"],          # Inferior STE shows reciprocal depression in I, aVL
    "ANTERIOR": ["II", "III", "aVF"],  # Anterior STE shows reciprocal depression in II, III, aVF
}

DEFAULT_AGE_FOR_THRESHOLD = 50.0


def get_stemi_threshold(lead_name: str, patient_sex: str = "M", patient_age: Optional[float] = None) -> float:
    """
    Returns J-point ST-segment elevation threshold (in mV) under the Fourth Universal Definition of MI.
    
    Standards:
    - V2, V3:
      - Men < 40y: >= 0.25 mV (2.5 mm)
      - Men >= 40y: >= 0.20 mV (2.0 mm)
      - Women (all ages): >= 0.15 mV (1.5 mm)
    - All other leads: >= 0.10 mV (1.0 mm)
    """
    lead_norm = lead_name.upper().replace("_", "")
    sex = patient_sex.upper() if patient_sex else "M"
    age = patient_age if patient_age is not None else DEFAULT_AGE_FOR_THRESHOLD

    if lead_norm in ("V2", "V3"):
        if sex == "F":
            return 0.15
        else:
            return 0.25 if age < 40.0 else 0.20
    else:
        return 0.10


@dataclass
class StemiAssessment:
    """Result of the 4th Universal Definition STEMI rule evaluation, with its reasoning."""
    stemi_suspected: bool
    elevated_leads: List[str]
    affected_region: Optional[str]
    has_reciprocal_depression: bool
    reasons: List[str] = field(default_factory=list)


def assess_stemi(
    st_deviations_mv: Dict[str, float],
    patient_sex: str = "M",
    patient_age: Optional[float] = None,
) -> StemiAssessment:
    """
    Applies the 4th Universal Definition STEMI criteria and records why each decision was made.
    """
    reasons: List[str] = []
    if patient_age is None:
        reasons.append(
            f"Age unknown: V2/V3 thresholds use default age {DEFAULT_AGE_FOR_THRESHOLD:.0f}y"
        )

    elevated_leads: List[str] = []
    for lead, st_val in st_deviations_mv.items():
        thresh = get_stemi_threshold(lead, patient_sex, patient_age)
        if st_val >= thresh:
            elevated_leads.append(lead)

    elevated_set = set(elevated_leads)
    stemi_suspected = False
    affected_region = None
    has_reciprocal = False

    # Contiguous lead requirement: at least 2 contiguous leads in one anatomical group
    for group_name, leads in CONTIGUOUS_GROUPS.items():
        matching = [l for l in leads if l in elevated_set]
        if len(matching) >= 2:
            stemi_suspected = True
            affected_region = group_name
            reasons.append(
                f"ST elevation >= threshold in contiguous {group_name} leads: {', '.join(matching)}"
            )

            # Reciprocal depression (ST depression <= -0.05 mV)
            for r_lead in RECIPROCAL_PAIRS.get(group_name, []):
                if st_deviations_mv.get(r_lead, 0.0) <= -0.05:
                    has_reciprocal = True
                    reasons.append(f"Reciprocal ST depression in {r_lead}")
            break

    if not stemi_suspected:
        reasons.append("No 2 contiguous leads meet the ST elevation threshold")

    return StemiAssessment(
        stemi_suspected=stemi_suspected,
        elevated_leads=elevated_leads,
        affected_region=affected_region,
        has_reciprocal_depression=has_reciprocal,
        reasons=reasons,
    )


def evaluate_stemi_criteria(
    st_deviations_mv: Dict[str, float],
    patient_sex: str = "M",
    patient_age: Optional[float] = None
) -> Tuple[bool, List[str], Optional[str], bool]:
    """
    Evaluates whether ST deviations fulfill the Fourth Universal Definition of MI.
    
    Returns:
        (stemi_suspected, elevated_leads, affected_region, has_reciprocal_depression)
    """
    a = assess_stemi(st_deviations_mv, patient_sex=patient_sex, patient_age=patient_age)
    return a.stemi_suspected, a.elevated_leads, a.affected_region, a.has_reciprocal_depression

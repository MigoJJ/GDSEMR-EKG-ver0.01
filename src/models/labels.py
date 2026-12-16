"""
EKG-GDS-2026: Label definitions for the PTB-XL multi-label diagnostic model.

Classes are PTB-XL diagnostic SCP codes (source: PTB-XL 1.0.3 scp_statements.csv,
rows with diagnostic == 1), excluding NORM. Each class is one SCP code.

Normal ECG handling (decided with the reviewing clinician):
- NORM is not an output class.
- A record with NORM and no other diagnostic code is a normal ECG (all targets 0).
- A record with no diagnostic code at all (rhythm/form codes only) is excluded from training.

STATUS: Class list is final pending clinician sign-off. Each code is verified against
scp_statements.csv at preparation time (check_label_codes).
"""

from __future__ import annotations

from typing import Dict, List, Mapping

NORMAL_CODE = "NORM"

# Grouped by PTB-XL diagnostic superclass (CD, HYP, MI, STTC). NORM excluded.
DIAGNOSIS_CLASSES: List[str] = [
    # CD: conduction disturbance
    "1AVB", "2AVB", "3AVB",
    "IRBBB", "CRBBB", "ILBBB", "CLBBB",
    "LAFB", "LPFB", "IVCD", "WPW",
    # HYP: hypertrophy / atrial overload
    "LVH", "RVH", "LAO/LAE", "RAO/RAE", "SEHYP",
    # MI: myocardial infarction and injury
    "IMI", "ASMI", "AMI", "ILMI", "ALMI", "LMI",
    "IPLMI", "IPMI", "PMI",
    "INJAS", "INJAL", "INJIN", "INJLA", "INJIL",
    # STTC: ST-T change
    "NDT", "NST_", "DIG", "LNGQT", "ISC_",
    "ISCAS", "ISCAL", "ISCAN", "ISCIN", "ISCIL", "ISCLA", "ANEUR", "EL",
]

# Each class maps to its own SCP code.
SCP_TO_TARGET: Dict[str, List[str]] = {cls: [cls] for cls in DIAGNOSIS_CLASSES}

# PTB-XL scp_codes values are likelihoods (0-100). Codes below this value are ignored.
DEFAULT_MIN_LIKELIHOOD = 50.0


def scp_to_targets(
    scp_codes: Mapping[str, float],
    min_likelihood: float = DEFAULT_MIN_LIKELIHOOD,
    mapping: Mapping[str, List[str]] = SCP_TO_TARGET,
) -> List[float]:
    """
    Convert one record's SCP statements into a multi-hot vector in DIAGNOSIS_CLASSES order.
    NORM does not produce a target; a normal ECG is an all-zero vector.
    """
    present = {code for code, lik in scp_codes.items() if float(lik) >= min_likelihood}
    vector: List[float] = []
    for target in DIAGNOSIS_CLASSES:
        codes = set(mapping.get(target, []))
        vector.append(1.0 if present & codes else 0.0)
    return vector


def is_normal(scp_codes: Mapping[str, float], min_likelihood: float = DEFAULT_MIN_LIKELIHOOD) -> bool:
    """True when the record carries the NORM statement at or above the likelihood threshold."""
    return float(scp_codes.get(NORMAL_CODE, 0.0)) >= min_likelihood

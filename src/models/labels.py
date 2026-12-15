"""
EKG-GDS-2026: Label definitions and PTB-XL (SCP-ECG) -> target mapping.

Targets are multi-label: one ECG can carry several targets.

STATUS: The mapping below is a proposal. Codes must be checked against PTB-XL's
scp_statements.csv, and the mapping must be approved by a clinician before training.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping

# Output order of the diagnostic head (must match the trained model's sidecar).
DIAGNOSIS_CLASSES: List[str] = ["NORMAL", "AV_BLOCK_1ST", "INCOMPLETE_BBB", "LVH"]

# PROPOSED mapping: target -> PTB-XL SCP codes that map to it.
# UNVERIFIED against scp_statements.csv. INCOMPLETE_BBB is proposed as IRBBB+ILBBB
# (incomplete RBBB / LBBB); complete bundle branch blocks are not included.
SCP_TO_TARGET: Dict[str, List[str]] = {
    "NORMAL": ["NORM"],
    "AV_BLOCK_1ST": ["1AVB"],
    "INCOMPLETE_BBB": ["IRBBB", "ILBBB"],
    "LVH": ["LVH"],
}

# PTB-XL scp_codes values are likelihoods (0-100). Codes below this value are ignored.
DEFAULT_MIN_LIKELIHOOD = 50.0


def scp_to_targets(
    scp_codes: Mapping[str, float],
    min_likelihood: float = DEFAULT_MIN_LIKELIHOOD,
    mapping: Mapping[str, Iterable[str]] = SCP_TO_TARGET,
) -> List[float]:
    """
    Convert one record's SCP statements into a multi-hot vector in DIAGNOSIS_CLASSES order.

    Args:
        scp_codes: e.g. {"NORM": 100.0} or {"1AVB": 80.0, "LVH": 60.0}
        min_likelihood: ignore codes whose likelihood is below this value.
        mapping: target -> SCP codes.

    Returns:
        List of 0.0/1.0 values, one per target in DIAGNOSIS_CLASSES.
    """
    present = {code for code, lik in scp_codes.items() if float(lik) >= min_likelihood}
    vector: List[float] = []
    for target in DIAGNOSIS_CLASSES:
        codes = set(mapping.get(target, []))
        vector.append(1.0 if present & codes else 0.0)
    return vector

"""
Patient utilities for Korean National ID parsing, age calculation, and HIPAA masking.
"""

from datetime import datetime, date
from typing import Optional, Tuple
import re


def parse_korean_resident_id(resident_id: str, reference_date: Optional[date] = None) -> Tuple[Optional[date], Optional[str], Optional[int]]:
    """
    Parse Korean Resident Registration Number (RRN) or PatientID.
    
    Args:
        resident_id: String like '530308-2006515' or '5303082006515'
        reference_date: Reference date for age calculation (defaults to today)
        
    Returns:
        (birth_date, sex, age_years)
    """
    if not resident_id:
        return None, None, None

    cleaned = re.sub(r'[^0-9]', '', resident_id)
    if len(cleaned) < 7:
        return None, None, None

    y_part = int(cleaned[0:2])
    m_part = int(cleaned[2:4])
    d_part = int(cleaned[4:6])
    gender_digit = int(cleaned[6])

    # Determine century based on 7th digit
    # 1, 2: 1900s
    # 3, 4: 2000s
    # 9, 0: 1800s
    # 5, 6: Foreigners 1900s
    # 7, 8: Foreigners 2000s
    if gender_digit in (1, 2, 5, 6):
        century = 1900
        sex = "M" if gender_digit in (1, 5) else "F"
    elif gender_digit in (3, 4, 7, 8):
        century = 2000
        sex = "M" if gender_digit in (3, 7) else "F"
    elif gender_digit in (9, 0):
        century = 1800
        sex = "M" if gender_digit == 9 else "F"
    else:
        # Default fallback (assume 1900s if uncertain)
        century = 1900
        sex = "M" if gender_digit % 2 == 1 else "F"

    birth_year = century + y_part
    try:
        birth_date = date(birth_year, m_part, d_part)
    except ValueError:
        return None, sex, None

    ref = reference_date or date.today()
    # Western Age (만 나이)
    age = ref.year - birth_date.year - ((ref.month, ref.day) < (birth_date.month, birth_date.day))

    return birth_date, sex, age


def mask_patient_id(patient_id: str) -> str:
    """Mask patient ID for privacy / HIPAA compliance."""
    if not patient_id:
        return "UNKNOWN"
    cleaned = resident_id = str(patient_id).strip()
    if '-' in cleaned:
        parts = cleaned.split('-')
        if len(parts) == 2 and len(parts[1]) > 1:
            return f"{parts[0]}-{parts[1][0]}{'*' * (len(parts[1]) - 1)}"
    if len(cleaned) == 13:
        return f"{cleaned[:6]}-{cleaned[6]}{'*' * 6}"
    return cleaned[:4] + "***" if len(cleaned) > 4 else "***"

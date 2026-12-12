"""Hard constraints C[i, j] (brief section 6)."""
from __future__ import annotations

from .models import GENERALIST, UNKNOWN_FAMILY, EmergencyRequest, VirtualOperator


def eligibility_reasons(e: EmergencyRequest, o: VirtualOperator) -> list[str]:
    """Return the reasons pair (e, o) is NOT eligible; empty list means eligible."""
    reasons = []
    if e.state != "waiting":
        reasons.append(f"emergency_not_waiting:{e.state}")
    if o.busy:
        reasons.append("operator_busy")
    if e.aircraft_family == UNKNOWN_FAMILY:
        if GENERALIST not in o.qualifications:
            reasons.append("unknown_type_needs_generalist")
    elif e.aircraft_family not in o.qualifications:
        reasons.append(f"not_rated_for:{e.aircraft_family}")
    return reasons


def is_eligible(e: EmergencyRequest, o: VirtualOperator) -> bool:
    return not eligibility_reasons(e, o)

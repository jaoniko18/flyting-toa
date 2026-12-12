from aviation_toa.models import EmergencyRequest, VirtualOperator


def em(eid, fam="A320fam", sev="medium", t=0.0, dur=600.0):
    return EmergencyRequest(eid, f"F-{eid}", t, fam, sev, 300.0, dur, expires_at_s=t + 900)


def op(oid, quals=("A320fam",), fatigue=0.2, rho=0.3, workload=0.0):
    return VirtualOperator(oid, frozenset(quals), "captain", fatigue, 30.0, rho, workload_s=workload)

"""Constraint checker run after EVERY allocation event (D16). Violations are returned, never
silently dropped; the engine counts them and refuses to apply the offending pairs."""
from __future__ import annotations

from ..eligibility import eligibility_reasons


def validate_solution(assignment, waiting, free_ops) -> list[str]:
    em = {e.emergency_id: e for e in waiting}
    op = {o.operator_id: o for o in free_ops}
    seen_e, seen_o, out = set(), set(), []
    for eid, oid in assignment:
        if eid not in em:
            out.append(f"{eid}: not a waiting emergency")
            continue
        if oid not in op:
            out.append(f"{oid}: not a free operator")
            continue
        if eid in seen_e:
            out.append(f"{eid}: assigned more than once")
        if oid in seen_o:
            out.append(f"{oid}: assigned more than once")
        seen_e.add(eid)
        seen_o.add(oid)
        for r in eligibility_reasons(em[eid], op[oid]):
            out.append(f"{eid}->{oid}: {r}")
    return out

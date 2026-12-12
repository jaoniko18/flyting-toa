"""Greedy baselines (decision D5). Same information as the adaptive method, no hindsight."""
from __future__ import annotations

from ..eligibility import is_eligible
from .scoring import AllocContext


def _greedy(order, free_ops, pick):
    taken, out = set(), []
    for e in order:
        cands = [o for o in free_ops if o.operator_id not in taken and is_eligible(e, o)]
        if cands:
            o = pick(cands)
            taken.add(o.operator_id)
            out.append((e.emergency_id, o.operator_id))
    return out


def _by_id(cands):
    return min(cands, key=lambda o: o.operator_id)


def _fastest(cands):
    return min(cands, key=lambda o: (o.rho, o.operator_id))


def first_available(waiting, free_ops, ctx: AllocContext):
    """Requests in arrival order; first eligible operator in operator-ID order."""
    order = sorted(waiting, key=lambda e: (e.event_time_s, e.emergency_id))
    return _greedy(order, free_ops, _by_id)


def fifo_fastest(waiting, free_ops, ctx: AllocContext):
    """Oldest waiting request first; it gets the eligible operator with lowest expected latency (rho)."""
    order = sorted(waiting, key=lambda e: (e.event_time_s, e.emergency_id))
    return _greedy(order, free_ops, _fastest)


def severity_first(waiting, free_ops, ctx: AllocContext):
    """Highest severity first (ties: oldest), then fastest eligible operator."""
    order = sorted(waiting, key=lambda e: (-e.severity_weight, e.event_time_s, e.emergency_id))
    return _greedy(order, free_ops, _fastest)

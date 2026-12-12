"""Pair cost and unassigned penalty (decision D3).

pair cost c[i, j] = w_t * T_norm[j] + w_f * F_norm[j] + w_w * W_norm[j], each term in [0, 1].
  T_norm = operator's rho (normalised expected latency, TOA personal parameter)
  F_norm = fatigue score
  W_norm = cumulative workload / max cumulative workload in the pool

Unassigned penalty q[i] = A + B * s[i] is a lexicographic encoding of D3's "M + s[i]":
  B > (max total pair cost)  -> among equal coverage, higher severity is covered first;
  A > B * (max total severity) + max total pair cost -> number covered comes first.
So the solver (1) covers as many emergencies as possible, (2) then prefers higher severity,
(3) then the lowest total pair cost.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..eligibility import is_eligible
from ..models import EmergencyRequest, VirtualOperator

FORBIDDEN = 1e12


@dataclass(frozen=True)
class Weights:
    w_t: float = 0.5
    w_f: float = 0.3
    w_w: float = 0.2

    def __post_init__(self):
        if min(self.w_t, self.w_f, self.w_w) < 0 or self.w_t + self.w_f + self.w_w <= 0:
            raise ValueError("weights must be non-negative and not all zero")


@dataclass(frozen=True)
class AllocContext:
    """Information every allocator receives at a decision time (identical for all methods)."""
    weights: Weights
    pool_max_workload: float
    now_s: float = 0.0


def workload_norm(ops: list[VirtualOperator], pool_max_workload: float) -> np.ndarray:
    denom = pool_max_workload if pool_max_workload > 0 else 1.0
    return np.array([o.workload_s / denom for o in ops])


def pair_cost_matrix(waiting: list[EmergencyRequest], ops: list[VirtualOperator], weights: Weights,
                     pool_max_workload: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (cost, eligible) matrices of shape (n_e, n_o). Ineligible costs are FORBIDDEN."""
    total_w = weights.w_t + weights.w_f + weights.w_w
    t = np.array([o.rho for o in ops])
    f = np.array([o.fatigue_score for o in ops])
    w = workload_norm(ops, pool_max_workload)
    per_op = (weights.w_t * t + weights.w_f * f + weights.w_w * w) / total_w
    elig = np.array([[is_eligible(e, o) for o in ops] for e in waiting], dtype=bool).reshape(len(waiting), len(ops))
    cost = np.where(elig, per_op[None, :], FORBIDDEN)
    return cost, elig


TIE_EPS = 1e-4


def unassigned_penalties(waiting: list[EmergencyRequest], n_ops: int) -> np.ndarray:
    """Last tie-break: the longer a request has waited, the larger its penalty (rank-based,
    scaled by TIE_EPS so it only decides between otherwise equal-cost solutions)."""
    k = min(len(waiting), n_ops)
    b = k + 1.0
    a = b * 4.0 * len(waiting) + k + 1.0
    order = sorted(range(len(waiting)), key=lambda i: (waiting[i].event_time_s, waiting[i].emergency_id))
    age = np.empty(len(waiting))
    age[order] = np.linspace(1.0, 0.0, len(waiting)) if len(waiting) > 1 else [1.0]
    return np.array([a + b * e.severity_weight for e in waiting], dtype=float) + TIE_EPS * age


def objective(assignment: list[tuple[str, str]], waiting, ops, weights: Weights, pool_max_workload: float) -> float:
    """Total objective of an assignment (used to compare solvers)."""
    cost, elig = pair_cost_matrix(waiting, ops, weights, pool_max_workload)
    q = unassigned_penalties(waiting, len(ops))
    ei = {e.emergency_id: i for i, e in enumerate(waiting)}
    oj = {o.operator_id: j for j, o in enumerate(ops)}
    covered = set()
    total = 0.0
    for eid, oid in assignment:
        i, j = ei[eid], oj[oid]
        if not elig[i, j]:
            return float("inf")
        total += cost[i, j]
        covered.add(i)
    total += sum(q[i] for i in range(len(waiting)) if i not in covered)
    return float(total)

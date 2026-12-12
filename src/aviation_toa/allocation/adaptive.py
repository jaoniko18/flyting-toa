"""Algorithm A: global min-cost matching with dummy 'unassigned' columns (decision D2)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .scoring import FORBIDDEN, AllocContext, pair_cost_matrix, unassigned_penalties


def _sorted(waiting, free_ops):
    # Deterministic tie-break: stable order by id (D2).
    return sorted(waiting, key=lambda e: e.emergency_id), sorted(free_ops, key=lambda o: o.operator_id)


def adaptive(waiting, free_ops, ctx: AllocContext) -> list[tuple[str, str]]:
    if not waiting or not free_ops:
        return []
    waiting, free_ops = _sorted(waiting, free_ops)
    n_e, n_o = len(waiting), len(free_ops)
    cost, elig = pair_cost_matrix(waiting, free_ops, ctx.weights, ctx.pool_max_workload)
    q = unassigned_penalties(waiting, n_o)
    dummy = np.full((n_e, n_e), FORBIDDEN)
    np.fill_diagonal(dummy, q)  # dummy column i is "emergency i stays unassigned"
    rows, cols = linear_sum_assignment(np.hstack([cost, dummy]))
    out = []
    for i, j in zip(rows, cols):
        if j < n_o and elig[i, j]:
            out.append((waiting[i].emergency_id, free_ops[j].operator_id))
    return out


def adaptive_no_fatigue(waiting, free_ops, ctx: AllocContext) -> list[tuple[str, str]]:
    """Ablation (D5): fatigue weight 0 and rho prior without fatigue.

    The engine gives this method rho values built without fatigue (see simulation.engine);
    here we also drop the fatigue term from the cost."""
    w = ctx.weights
    return adaptive(waiting, free_ops, replace(ctx, weights=replace(w, w_f=0.0)))

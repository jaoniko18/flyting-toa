"""MILP baseline (D5 revised): same objective and information as `adaptive`, solved with
scipy.optimize.milp (HiGHS). Serves as an independent optimality check and a runtime comparison."""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .scoring import AllocContext, pair_cost_matrix, unassigned_penalties


def milp_online(waiting, free_ops, ctx: AllocContext) -> list[tuple[str, str]]:
    if not waiting or not free_ops:
        return []
    waiting = sorted(waiting, key=lambda e: e.emergency_id)
    free_ops = sorted(free_ops, key=lambda o: o.operator_id)
    n_e, n_o = len(waiting), len(free_ops)
    cost, elig = pair_cost_matrix(waiting, free_ops, ctx.weights, ctx.pool_max_workload)
    q = unassigned_penalties(waiting, n_o)
    pairs = [(i, j) for i in range(n_e) for j in range(n_o) if elig[i, j]]
    if not pairs:
        return []
    n_x = len(pairs)
    c = np.concatenate([[cost[i, j] for i, j in pairs], q])  # x vars then u_i (unassigned)
    a_e = np.zeros((n_e, n_x + n_e))
    a_o = np.zeros((n_o, n_x + n_e))
    for k, (i, j) in enumerate(pairs):
        a_e[i, k] = 1
        a_o[j, k] = 1
    a_e[np.arange(n_e), n_x + np.arange(n_e)] = 1
    cons = [LinearConstraint(a_e, 1, 1), LinearConstraint(a_o, 0, 1)]
    res = milp(c, constraints=cons, integrality=np.ones(n_x + n_e), bounds=Bounds(0, 1),
               options={"mip_rel_gap": 0.0})
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")
    x = np.round(res.x[:n_x]).astype(int)
    return [(waiting[i].emergency_id, free_ops[j].operator_id) for k, (i, j) in enumerate(pairs) if x[k] == 1]

"""Event-driven simulator (D4, D9): heap of timestamped events, re-solve after every event batch
over waiting emergencies and free operators; no pre-emption."""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field

import numpy as np

from ..allocation import ALLOCATORS
from ..allocation.scoring import AllocContext, Weights
from ..evaluation.validate import validate_solution
from ..profiles import rho_from_latency, rho_prior
from .scenarios import Scenario

RELEASE, ARRIVAL, EXPIRY = 0, 1, 2  # processing order at equal timestamps


@dataclass
class RunResult:
    run_id: str
    scenario_id: str
    method: str
    seed: int
    records: dict            # emergency_id -> dict of times / outcome
    operators: list          # final operator states
    allocation_events: int
    allocation_compute_ms: list = field(default_factory=list)
    violations: list = field(default_factory=list)
    end_time_s: float = 0.0


def run(scenario: Scenario, method: str, cfg: dict) -> RunResult:
    sc = scenario.fresh()
    allocate = ALLOCATORS[method]
    weights = Weights(**cfg["weights"])
    history = bool(cfg.get("history", True))
    if method == "adaptive_no_fatigue":  # ablation: allocator does not model fatigue at all
        for o in sc.operators:
            o.rho = o.rho_prior = rho_prior(o.fatigue_score, cfg, use_fatigue=False)
    ems = {e.emergency_id: e for e in sc.emergencies}
    ops = {o.operator_id: o for o in sc.operators}
    noise = {o.operator_id: np.random.default_rng([sc.seed, 7919, k]) for k, o in enumerate(sc.operators)}
    rec = {e.emergency_id: {"severity": e.severity_level, "onset_s": e.event_time_s,
                            "deadline_s": e.response_deadline_s, "family": e.aircraft_family,
                            "assigned_s": None, "assistance_start_s": None, "operator_id": None,
                            "outcome": "waiting"} for e in sc.emergencies}
    heap, seq = [], 0

    def push(t, kind, ident):
        nonlocal seq
        heapq.heappush(heap, (t, kind, seq, ident))
        seq += 1

    for e in sc.emergencies:
        push(e.event_time_s, ARRIVAL, e.emergency_id)
        push(e.expires_at_s, EXPIRY, e.emergency_id)

    waiting: dict[str, object] = {}
    res = RunResult(f"{sc.scenario_id}-{method}", sc.scenario_id, method, sc.seed, rec, [], 0)
    now = 0.0
    while heap:
        now = heap[0][0]
        while heap and heap[0][0] == now:
            _, kind, _, ident = heapq.heappop(heap)
            if kind == ARRIVAL:
                waiting[ident] = ems[ident]
            elif kind == EXPIRY:
                if ident in waiting:
                    del waiting[ident]
                    ems[ident].state = "expired"
                    rec[ident]["outcome"] = "expired"
            elif kind == RELEASE:
                o = ops[ident]
                e = ems[o.assigned_emergency_id]
                e.state = "completed"
                rec[e.emergency_id]["outcome"] = "completed"
                lat = o.history[-1]["latency_s"]
                o.workload_s += lat + e.assistance_duration_s
                if history:  # TOA EMA update of the personal parameter (paper, D8)
                    o.rho = 7 / 8 * o.rho + 1 / 8 * rho_from_latency(lat, cfg["latency_ref_s"])
                o.assigned_emergency_id = None
                o.busy_until_s = None
        free = [o for o in ops.values() if not o.busy]
        wl = list(waiting.values())
        if not wl or not free:
            continue
        ctx = AllocContext(weights, max(o.workload_s for o in ops.values()), now)
        t0 = time.perf_counter()
        assignment = allocate(wl, free, ctx)
        res.allocation_compute_ms.append((time.perf_counter() - t0) * 1000)
        res.allocation_events += 1
        bad = validate_solution(assignment, wl, free)
        res.violations.extend(f"t={now:.1f} {v}" for v in bad)
        bad_ids = {v.split(":")[0].split("->")[0] for v in bad}
        for eid, oid in assignment:
            if eid in bad_ids or oid in bad_ids:
                continue  # never apply a pair that broke a constraint
            e, o = ems[eid], ops[oid]
            lat = o.base_latency_s * (1 + cfg["beta_world"] * o.fatigue_score) \
                * float(noise[oid].lognormal(0.0, cfg["latency_noise_sigma"]))
            start = now + lat
            end = start + e.assistance_duration_s
            del waiting[eid]
            e.state = "in_progress"
            o.assigned_emergency_id = eid
            o.busy_until_s = end
            o.n_assignments += 1
            o.history.append({"emergency_id": eid, "assigned_s": now, "latency_s": lat, "end_s": end})
            rec[eid].update(assigned_s=now, assistance_start_s=start, operator_id=oid, outcome="in_progress")
            push(end, RELEASE, oid)
    res.end_time_s = now
    res.operators = list(ops.values())
    return res

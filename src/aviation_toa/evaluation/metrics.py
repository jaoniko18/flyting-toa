"""Run metrics (brief section 8). Failures (expired / unserved) are separate columns, never
folded into an average (course rule, D16)."""
from __future__ import annotations

import numpy as np

from ..models import SEVERITY_WEIGHT


def run_metrics(res) -> dict:
    recs = list(res.records.values())
    n = len(recs)
    served = [r for r in recs if r["assistance_start_s"] is not None]
    expired = [r for r in recs if r["outcome"] == "expired"]
    crit = [r for r in recs if r["severity"] == "critical"]
    crit_ok = [r for r in crit if r["assistance_start_s"] is not None
               and r["assistance_start_s"] - r["onset_s"] <= r["deadline_s"]]
    met = [r for r in served if r["assistance_start_s"] - r["onset_s"] <= r["deadline_s"]]
    to_assign = [r["assigned_s"] - r["onset_s"] for r in served]
    to_assist = [r["assistance_start_s"] - r["onset_s"] for r in served]
    sw = [SEVERITY_WEIGHT[r["severity"]] for r in served]
    work = np.array([o.workload_s for o in res.operators])
    span = max(res.end_time_s, 1e-9)
    return {
        "run_id": res.run_id, "scenario_id": res.scenario_id, "method": res.method, "seed": res.seed,
        "n_requests": n,
        "served": len(served),
        "expired_count": len(expired),
        "coverage_rate": len(served) / n if n else np.nan,
        "deadline_met_rate": len(met) / n if n else np.nan,
        "n_critical": len(crit),
        "critical_covered_before_deadline_rate": len(crit_ok) / len(crit) if crit else np.nan,
        "mean_request_to_assignment_s": float(np.mean(to_assign)) if served else np.nan,
        "mean_request_to_assistance_s": float(np.mean(to_assist)) if served else np.nan,
        "p95_request_to_assistance_s": float(np.percentile(to_assist, 95)) if served else np.nan,
        "priority_weighted_wait_s": float(np.average(to_assist, weights=sw)) if served else np.nan,
        "utilization": float(work.sum() / (len(work) * span)) if len(work) else np.nan,
        "workload_cv": float(work.std() / work.mean()) if work.mean() > 0 else 0.0,
        "constraint_violations": len(res.violations),
        "allocation_events": res.allocation_events,
        "allocation_compute_ms_total": float(np.sum(res.allocation_compute_ms)),
        "allocation_compute_ms_mean": float(np.mean(res.allocation_compute_ms)) if res.allocation_compute_ms else 0.0,
    }

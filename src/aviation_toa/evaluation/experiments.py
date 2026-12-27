"""Factorial experiment runner (D12): same scenarios for every method, every individual run saved."""
from __future__ import annotations

import itertools
import pathlib

import pandas as pd

from ..simulation.engine import run
from ..simulation.scenarios import generate_scenario
from .metrics import run_metrics


def run_grid(cfg: dict, grid: dict, out_dir: pathlib.Path, progress=print) -> pd.DataFrame:
    rows = []
    combos = list(itertools.product(grid["load"], grid["pool"], grid["fatigue"], grid["seeds"]))
    variants = grid.get("variants", [{}])
    for k, (load, pool, fat, seed) in enumerate(combos):
        sc = generate_scenario(load, pool, fat, seed, cfg)
        for var in variants:
            vcfg = {**cfg, **var}
            tag = ",".join(f"{a}={b}" for a, b in var.items()) or "default"
            for method in grid["methods"]:
                m = run_metrics(run(sc, method, vcfg))
                m.update(load=load, pool=pool, fatigue=fat, variant=tag,
                         beta_world=vcfg["beta_world"], history=vcfg["history"])
                rows.append(m)
        if progress and (k + 1) % max(1, len(combos) // 10) == 0:
            progress(f"  {k + 1}/{len(combos)} scenarios")
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "runs.csv", index=False)
    return df


METRICS = ["coverage_rate", "deadline_met_rate", "critical_covered_before_deadline_rate",
           "mean_request_to_assistance_s", "priority_weighted_wait_s", "workload_cv",
           "expired_count", "constraint_violations", "allocation_compute_ms_mean"]


def summarise(df: pd.DataFrame, by=("variant", "method")) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(list(by)):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)), n_runs=len(g))
        for m in METRICS:
            row[f"{m}_mean"], row[f"{m}_sd"] = g[m].mean(), g[m].std()
        out.append(row)
    return pd.DataFrame(out)

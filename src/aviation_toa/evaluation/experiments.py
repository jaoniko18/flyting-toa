"""Factorial experiment runner (D12, D18): paired seeds, every individual run saved."""
from __future__ import annotations

import itertools
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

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


def bootstrap_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


METRICS = ["coverage_rate", "deadline_met_rate", "critical_covered_before_deadline_rate",
           "mean_request_to_assistance_s", "priority_weighted_wait_s", "workload_cv",
           "expired_count", "constraint_violations", "allocation_compute_ms_mean"]


def summarise(df: pd.DataFrame, by=("variant", "method")) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(list(by)):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)), n_runs=len(g))
        for m in METRICS:
            lo, hi = bootstrap_ci(g[m])
            row[f"{m}_mean"], row[f"{m}_sd"], row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = g[m].mean(), g[m].std(), lo, hi
        out.append(row)
    return pd.DataFrame(out)


LOWER_IS_BETTER = {"priority_weighted_wait_s", "mean_request_to_assistance_s", "workload_cv",
                   "expired_count", "allocation_compute_ms_mean"}


def paired_tests(df: pd.DataFrame, ref="adaptive", metrics=("deadline_met_rate", "priority_weighted_wait_s",
                                                          "critical_covered_before_deadline_rate")) -> pd.DataFrame:
    """Wilcoxon signed-rank, adaptive vs each other method, paired on identical scenario + variant."""
    out = []
    for var, g in df.groupby("variant"):
        piv = {m: g.pivot_table(index="scenario_id", columns="method", values=m) for m in metrics}
        for other in sorted(set(g["method"]) - {ref}):
            for m in metrics:
                p = piv[m][[ref, other]].dropna()
                d = p[ref] - p[other]
                if len(d) == 0 or np.allclose(d, 0):
                    stat, pv = np.nan, 1.0
                else:
                    stat, pv = wilcoxon(p[ref], p[other])
                better = d < 0 if m in LOWER_IS_BETTER else d > 0
                worse = d > 0 if m in LOWER_IS_BETTER else d < 0
                out.append(dict(variant=var, method=other, metric=m, n_pairs=len(p),
                                mean_diff_adaptive_minus_other=float(d.mean()) if len(d) else np.nan,
                                adaptive_better=int(better.sum()), adaptive_worse=int(worse.sum()),
                                ties=int((d == 0).sum()), p_value=pv))
    return pd.DataFrame(out)

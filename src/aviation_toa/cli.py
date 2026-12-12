"""Command line: demo, experiment."""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import pandas as pd
import yaml

from .allocation import ALLOCATORS
from .evaluation.experiments import paired_tests, run_grid, summarise
from .evaluation.metrics import run_metrics
from .simulation.engine import run
from .simulation.scenarios import generate_scenario, load_config

ROOT = pathlib.Path(__file__).resolve().parents[2]


def cmd_demo(a):
    cfg = load_config(a.config)
    sc = generate_scenario(a.load, a.pool, a.fatigue, a.seed, cfg)
    rows = [run_metrics(run(sc, m, cfg)) for m in ALLOCATORS]
    cols = ["method", "served", "expired_count", "deadline_met_rate", "critical_covered_before_deadline_rate",
            "priority_weighted_wait_s", "workload_cv", "constraint_violations", "allocation_compute_ms_mean"]
    pd.set_option("display.width", 200)
    print(f"Scenario {sc.scenario_id}  [synthetic: severity, ratings, fatigue, deadlines, durations]")
    print(pd.DataFrame(rows)[cols].round(3).to_string(index=False))


def cmd_experiment(a):
    cfg = load_config(a.config)
    with open(a.grid) as fh:
        grid = yaml.safe_load(fh)
    if a.quick:
        grid["seeds"] = grid["seeds"][:2]
    out = pathlib.Path(a.out)
    t0 = time.time()
    df = run_grid(cfg, grid, out)
    summarise(df).to_csv(out / "summary.csv", index=False)
    summarise(df, by=("variant", "load", "method")).to_csv(out / "summary_by_load.csv", index=False)
    paired_tests(df).to_csv(out / "paired_tests.csv", index=False)
    (out / "meta.json").write_text(json.dumps({"config": cfg, "grid": grid, "runs": len(df),
                                               "seconds": round(time.time() - t0, 1)}, indent=2))
    print(f"{len(df)} runs in {time.time() - t0:.1f}s -> {out}/ (runs.csv, summary.csv, paired_tests.csv)")
    print(f"total constraint violations: {int(df['constraint_violations'].sum())}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="aviation_toa")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run every method on one synthetic scenario")
    d.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--load", type=int, default=30)
    d.add_argument("--pool", type=int, default=10)
    d.add_argument("--fatigue", default="high", choices=["low", "medium", "high"])
    d.set_defaults(func=cmd_demo)
    e = sub.add_parser("experiment", help="run the factorial grid")
    e.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    e.add_argument("--grid", default=str(ROOT / "configs/experiment_grid.yaml"))
    e.add_argument("--out", default=str(ROOT / "reports/results/synthetic"))
    e.add_argument("--quick", action="store_true", help="2 seeds only (smoke test)")
    e.set_defaults(func=cmd_experiment)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()

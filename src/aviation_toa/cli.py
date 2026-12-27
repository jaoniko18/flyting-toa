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


def config(a) -> dict:
    cfg = load_config(a.config)
    if a.data == "real":
        cfg.update(fatigue_source="survey", flight_source="opensky")
    return cfg


def cmd_demo(a):
    cfg = config(a)
    sc = generate_scenario(a.load, a.pool, a.fatigue, a.seed, cfg)
    rows = [run_metrics(run(sc, m, cfg)) for m in ALLOCATORS]
    cols = ["method", "served", "expired_count", "deadline_met_rate", "critical_covered_before_deadline_rate",
            "priority_weighted_wait_s", "workload_cv", "constraint_violations", "allocation_compute_ms_mean"]
    pd.set_option("display.width", 200)
    print(f"Scenario {sc.scenario_id}  data={a.data}  [synthetic: severity, ratings, timing, deadlines, durations]")
    print(pd.DataFrame(rows)[cols].round(3).to_string(index=False))


def cmd_experiment(a):
    cfg = config(a)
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


def cmd_data(a):
    from .data import download, real, weather
    download.download_all()
    for k, v in real.build_all().items():
        print(f"{k:12s} {len(v):>7,d} rows")
    if a.weather:
        weather.download_weather()
    print(f"weather      {len(weather.build_weather()):>7,d} rows")


def cmd_advise(a):
    from .evaluation.advisory_eval import run_advisory
    t0 = time.time()
    df = run_advisory(config(a), pathlib.Path(a.out), seeds=a.seeds, with_replay=not a.no_replay)
    print(f"{df['flight_id'].nunique()} flights x {len(a.seeds)} seeds in {time.time() - t0:.1f}s "
          f"-> {a.out}/ (per_flight.csv, summary.json, meta.json)")
    results = json.loads((pathlib.Path(a.out) / "summary.json").read_text())["results"]
    print(pd.DataFrame(results).T.round(4).to_string())


def cmd_figures(a):
    from .evaluation.figures import make_all
    for f in make_all(config(a), ROOT):
        print(f.relative_to(ROOT))


def cmd_animate(a):
    from .evaluation.animations import make_all
    for f in make_all(config(a), ROOT):
        print(f.relative_to(ROOT))


def main(argv=None):
    p = argparse.ArgumentParser(prog="aviation_toa")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run every method on one synthetic scenario")
    d.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    d.add_argument("--data", default="synthetic", choices=["synthetic", "real"])
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--load", type=int, default=30)
    d.add_argument("--pool", type=int, default=10)
    d.add_argument("--fatigue", default="high", choices=["low", "medium", "high"])
    d.set_defaults(func=cmd_demo)
    g = sub.add_parser("data", help="download real data and build data/processed/ tables")
    g.add_argument("--weather", action="store_true", help="also download METAR weather (slow, ~1 h)")
    g.set_defaults(func=cmd_data)
    e = sub.add_parser("experiment", help="run the factorial grid on real flights and real pilot fatigue")
    e.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    e.add_argument("--data", default="real", choices=["real"])
    e.add_argument("--grid", default=str(ROOT / "configs/experiment_grid.yaml"))
    e.add_argument("--out", default=str(ROOT / "reports/results/real"))
    e.add_argument("--quick", action="store_true", help="2 seeds only (smoke test)")
    e.set_defaults(func=cmd_experiment)
    v = sub.add_parser("advise", help="run the TOA-inspired landing advisory on every real 7700 flight")
    v.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    v.add_argument("--data", default="real", choices=["real"])
    v.add_argument("--seeds", type=int, nargs="+", default=list(range(10)), help="one random severity draw per seed")
    v.add_argument("--out", default=str(ROOT / "reports/results/advisory"))
    v.add_argument("--no-replay", action="store_true", help="onset only, skip the minute-by-minute replay")
    v.set_defaults(func=cmd_advise)
    fg = sub.add_parser("figures", help="charts + visual demo (timeline, map) into reports/figures/")
    fg.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    fg.add_argument("--data", default="synthetic", choices=["synthetic", "real"])
    fg.set_defaults(func=cmd_figures)
    an = sub.add_parser("animate", help="animated GIFs (allocation race, advisory along a real track)")
    an.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    an.add_argument("--data", default="synthetic", choices=["synthetic", "real"])
    an.set_defaults(func=cmd_animate)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()

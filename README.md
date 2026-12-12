# Flying TOA — Adaptive Aircraft-Emergency Operator Allocation + TOA-Inspired Advisory

Course project, Software Engineering (7030910), semester A. Author: Nick (single-author project).
Based on Trabelsi et al., IUI 2023 (TOA). **Simulation only — not an operational aviation tool.**

## Install
```bash
python3.11 -m venv .venv && .venv/bin/pip install -e ".[test]"
```

## Small example (one synthetic scenario, every method)
```bash
.venv/bin/python -m aviation_toa.cli demo --seed 42 --load 30 --pool 10 --fatigue high
```

## Reproduce the experiments
```bash
.venv/bin/python -m aviation_toa.cli experiment            # 27 configs x 10 seeds x 6 methods x 4 variants
.venv/bin/python -m pytest -q
```
Output: `reports/results/synthetic/` — `runs.csv` (every run), `summary.csv`, `summary_by_load.csv`,
`paired_tests.csv` (Wilcoxon, paired on identical scenarios), `meta.json` (config + grid used).

## Methods (Algorithm A)
| name | description |
|---|---|
| `adaptive` | global min-cost matching (`scipy.optimize.linear_sum_assignment`) with dummy "unassigned" columns; lexicographic: coverage > severity > cost (time, fatigue, workload) |
| `milp` | the same objective solved as a MILP (`scipy.optimize.milp`, HiGHS) — independent correctness check + runtime comparison |
| `adaptive_no_fatigue` | ablation: no fatigue term, latency prior ignores fatigue |
| `first_available` | arrival order, first eligible operator by ID |
| `fifo_fastest` | oldest request first, eligible operator with lowest expected latency |
| `severity_first` | highest severity first, then fastest eligible operator |

A constraint checker (`evaluation/validate.py`) runs after every allocation event; violations
are counted per run and invalid pairs are never applied.

## Data provenance
Phase 1 uses **synthetic** scenarios only: severity, operator ratings, fatigue, latency,
deadlines and assistance durations are all simulation assumptions (`configs/default.yaml`).
Real data (OurAirports, OpenSky 7700 flights) is added in Phase 2.

# Flying TOA — Adaptive Aircraft-Emergency Operator Allocation + TOA-Inspired Advisory

Course project, Software Engineering (7030910), semester A. Authors: Nickolai Korgan, Shira Kahlon.
Based on Trabelsi et al., IUI 2023 (TOA). **Simulation only — not an operational aviation tool.**

## Install
Needs Python 3.12 or newer. `requirements.txt` holds the exact library versions we tested with.
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -e .
```

## Small example (one synthetic scenario, every method)
```bash
.venv/bin/python -m aviation_toa.cli demo --seed 42 --load 30 --pool 10 --fatigue high
```

Synthetic data is used only for this demo and for the tests.

## Get the real data (once)
The data is not in the repository (OpenSky license). Choose one:
```bash
# A. You have the project data zip: unpack it here, so that data/raw/ and data/processed/ exist, then rebuild the clean tables
.venv/bin/python -m aviation_toa.data.real
# B. No zip: download everything and build the clean tables (~1 h, mostly weather)
.venv/bin/python -m aviation_toa.cli data --weather
```

## Reproduce the experiments
```bash
.venv/bin/python -m pytest -q                       # all tests
.venv/bin/python -m aviation_toa.cli experiment     # part A, real data: 27 configs x 10 seeds x 6 methods x 4 variants
.venv/bin/python -m aviation_toa.cli advise         # part B: 832 real flights x 10 severity draws (~40 min; ~3 GB of memory)
.venv/bin/python -m aviation_toa.cli figures        # charts + visual demo -> reports/figures/
.venv/bin/python -m aviation_toa.cli animate        # animated GIFs: allocation race, advisory along a real track
```
`advise --no-replay` skips the minute-by-minute replay and takes a few minutes.

### Part A output: `reports/results/real/`
`runs.csv` (every run), `summary.csv`, `summary_by_load.csv`,
`paired_tests.csv` (Wilcoxon, paired on identical scenarios), `meta.json` (config + grid used).

### Part B output: `reports/results/advisory/`
`per_flight.csv` (one row per flight and seed: options, exclusions, goal scores, recommendation, nearest-airport
baseline, switches with/without hysteresis), `summary.json` (mean and standard deviation over the 10 draws, and each
draw's own results), `meta.json` (settings and seeds).
Every recommendation is marked `simulation_only`; agreement with the real landing airport is descriptive only.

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

## Real data sources
Code guide (how the code works and why): `docs/Flying_TOA_Code_Guide.pdf`.

| source | used for | license |
|---|---|---|
| [OurAirports](https://ourairports.com/data/) airports + runways | diversion candidates, runway length | public domain |
| [OpenSky 7700 emergencies](https://zenodo.org/record/3937483) (Zenodo 3937483), 832 flights 2018–2020 | real emergency flights: aircraft type, position and time of onset | OpenSky terms, non-profit research/education |
| [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/request/download.phtml) METAR archive | real weather at candidate airports at onset | free |
| [Fatigue at Work survey](https://data.mendeley.com/datasets/x9v58kt7jt/1), 1,066 Brazilian airline pilots | operator fatigue distribution | CC BY 4.0 |

Raw files live in `data/raw/` (not committed; `checksums.json` records SHA-256). Clean tables: `data/processed/`.

## Data provenance
Still **synthetic** with real data: severity class, operator ratings, latency, arrival timing inside the
30-minute window, deadlines and assistance durations (`configs/default.yaml`). Each emergency and operator
carries a provenance label (`observed` / `synthetic`).

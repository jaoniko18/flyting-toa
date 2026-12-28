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

Expected output (main columns; printed on the screen, not saved to a file).
The screen shows the raw column names and a few more columns.

| method | planes helped (of 30) | planes that ran out of time | critical planes helped in time (of 2) | workload unevenness (CV) |
|---|---|---|---|---|
| `adaptive` (ours) | 23 | 7 | 0 | 0.826 |
| `milp` | 23 | 7 | 0 | 0.826 |
| `first_available` | 22 | 8 | 1 | 0.865 |
| `fifo_fastest` | 22 | 8 | 0 | 0.800 |
| `severity_first` | 23 | 7 | 0 | 0.850 |

This is a single random scenario, so it does not show which method is better.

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
.venv/bin/python -m aviation_toa.cli experiment     # part A, real data: 27 configs x 10 seeds x 5 methods
.venv/bin/python -m aviation_toa.cli advise         # part B: 832 real flights x 10 seeds, matched by part A first (~40 min; ~3 GB of memory)
.venv/bin/python -m aviation_toa.cli figures        # charts + visual demo -> reports/figures/
.venv/bin/python -m aviation_toa.cli animate        # animated GIFs: allocation race, advisory along a real track
```
`advise --no-replay` skips the minute-by-minute replay and takes a few minutes.

### Part A output: `reports/results/real/`
`runs.csv` (every run), `summary.csv` and `summary_by_load.csv` (mean and standard deviation per method),
`meta.json` (config + grid used).

Expected result at heavy load (30 emergencies, mean of 90 runs per method):

| method | critical planes helped in time | planes that ran out of time, per run | workload unevenness (CV) |
|---|---|---|---|
| `adaptive` (ours) | 87.0% | 0.84 | 0.72 |
| `severity_first` | 85.2% | 0.84 | 0.97 |
| `fifo_fastest` | 80.6% | 1.30 | 0.96 |
| `first_available` | 80.1% | 1.31 | 1.04 |

`milp` reached the same cost as `adaptive` in every decision we compared (3,520); when several experts are equally good it may pick another one.

### Part B output: `reports/results/advisory/`
Part B uses the output of part A. For each seed, the 832 flights are shuffled and split into 27 groups of 30 and one
of 22. Part A (`adaptive`, 30 experts, medium fatigue) matches each group. Part B then advises each flight with the same
severity and with the rho (reaction speed) of its matched expert, as part A estimated it at the moment of the match.
A flight without an expert gets no recommendation (`NO_EXPERT`); it stays in the total and never counts as a match.

`per_flight.csv` (one row per flight and seed: group, severity, matched expert, rho, waiting time, options, exclusions,
goal scores, recommendation, nearest-airport baseline, switches with/without hysteresis), `summary.json` (mean and
standard deviation over the 10 seeds, and each seed's own results), `meta.json` (settings and seeds).
Every recommendation is marked `simulation_only`; agreement with the real landing airport is descriptive only.

Expected result (606 flights with a known landing airport, mean ± standard deviation over 10 seeds):

| rule | same airport as the real landing |
|---|---|
| our advisory | 196.7 ± 8.4 (32.5%) |
| nearest airport | 92 (15.2%) |
| always continue to the destination | 294 (48.5%) |

Advice changes per flight during the replay: 1.37 ± 0.03 without hysteresis, 0.85 ± 0.02 with it.

Per seed, out of 832 flights:

| result | mean ± standard deviation |
|---|---|
| no expert (part A) | 1.1 ± 1.4 |
| no suitable airport (part B) | 20.1 ± 2.1 |
| average wait for an expert, from onset to match | 12.5 ± 6.9 s |
| advice differs from the one with a typical expert (rho = 0.25) | 2.5 ± 0.5 flights (0.3%) |

The matched expert's rho rarely changes the advice at the emergency onset: in part A the values stay close to 0.25
(mean 0.28, range 0.23 to 0.44).

## Methods (Algorithm A)
| name | description |
|---|---|
| `adaptive` | global min-cost matching (`scipy.optimize.linear_sum_assignment`) with dummy "unassigned" columns; lexicographic: coverage > severity > cost (time, fatigue, workload) |
| `milp` | the same objective solved as a MILP (`scipy.optimize.milp`, HiGHS) — independent correctness check + runtime comparison |
| `first_available` | arrival order, first eligible operator by ID |
| `fifo_fastest` | oldest request first, eligible operator with lowest expected latency |
| `severity_first` | highest severity first, then fastest eligible operator |

A constraint checker (`evaluation/validate.py`) runs after every allocation event; violations
are counted per run and invalid pairs are never applied.

## Real data sources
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

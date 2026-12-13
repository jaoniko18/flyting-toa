# Brainstorming Session: Flying TOA — whole-project design decisions

**Date:** 2026-12-10
**Objective:** Turn the master brief (`Claude_Code_Aviation_Emergency_Project_Master_Prompt.md`) into concrete, approvable design decisions for Algorithm A (operator allocation), Algorithm B (TOA-inspired advisory), data, simulator and evaluation — before any code is written.
**Context:** University Software Engineering course project, lecturer has approved the topic. Project folder `~/Desktop/Flying TOA` is empty (no code, no data yet). Source paper read from `מאמר פרויקט.pdf` (Trabelsi et al., IUI 2023). No dataset has been downloaded or verified yet.
**Desired outcome:** Numbered decisions (D1…Dn) for the owner to approve / change.

> Status labels used below: **[paper]** = what the TOA paper actually does (read from the PDF), **[data?]** = depends on a dataset we have not verified yet, **[ours]** = our proposed adaptation, **[synthetic]** = invented scenario assumption.

---

## Techniques Used
1. **Starbursting** (who/what/where/when/why/how): surface every open question the brief leaves unanswered.
2. **SCAMPER on the TOA paper**: decide what we reuse, adapt or drop from the original algorithm.
3. **Reverse brainstorming** ("how do we get a bad grade / an invalid study?"): turn failure modes into guard rails.

---

## What the paper actually gives us (read from the PDF, §3–4)

| Paper element | Exact content | Reusable for us? |
|---|---|---|
| Problem π | operator τ, time t, ego vehicle ε, relevant objects Ω with properties | Yes → π = (operator, replay time t, aircraft state, candidate airports + weather) |
| Applicability filter λ(α, π, A_w) | expert rules; also uses the queue A_w of the last w recommendations (w = 10) to stop recommendations flip-flopping each tick | Yes → hard-constraint filter **plus hysteresis** (don't flip CONTINUE↔DIVERT every update) |
| Goals Ξ with weights w_ξ ∈ [0,1] | overtaking: collision 0.6, dangerous distance 0.1, emergency braking 0.1, cognitive load 0.2; traffic light: collision 0.4, distance 0.1, braking 0.15, load 0.1, red light 0.25 | Yes (structure). Our goals and weights are **ours**, not the paper's |
| Score μ(π, α, ξ, ρ) | expert rules, only a few (e.g. 3) discrete score levels per goal; in practice they used rules "because of lack of data" | Yes → 3-level discrete scores per goal, explainable |
| Personal parameter ρ_τ ∈ [0,1] | 0 = fast, 1 = slow, initialised from an online PVT; expected action time = average action time × ρ | Yes, adapted (see D8) |
| ρ update | after an action lasting t seconds: ρ = 7/8·ρ + 1/8·t (TCP RTT estimator) | Yes, but **note a unit mismatch in the paper**: ρ is in [0,1] while t is seconds. We normalise t before the update (D8) |
| Decision | argmax over applicable actions of Σ w_ξ·μ; if no applicable action → no advice | Yes → our `NO_RECOMMENDATION` |
| Tick rate | 30 ms, chosen by trial and error | No — sparse historic trajectories; re-evaluate on events / every N seconds |
| Evaluation | 22 participants in CARLA, mostly CS students | Not reusable; we have no human study |
| **Operator allocation** | **not in the paper** | Our main contribution (Algorithm A) |

---

## Technique 1 — Starbursting (open questions → ideas)

**Who**
- Who is an "operator"? → a virtual ground-based emergency-support specialist (not the flight crew). Profiles drawn from real pilot-survey distributions, never claimed to be real people. (I1)
- Who decides severity? → a scenario generator, never the 7700 code alone (I2)

**What**
- What is a "qualification"? → aircraft-family ratings: `narrowbody_jet`, `widebody_jet`, `regional_turboprop`, `business_jet`, `unknown` derived from the ICAO type designator **[data?]** (I3)
- What is an emergency "arrival"? → the first observed 7700 timestamp in the trajectory **[data?]**; load levels 5/15/30 created by re-timing flights into a common window (I4)
- What does "assistance" cost in time? → modeled delay = base latency × fatigue factor × ρ (I5)

**Where**
- Where do candidate diversion airports come from? → OurAirports `large_airport`/`medium_airport` within a radius of the current position, with longest-runway data when available (I6)
- Where does the result go? → JSON/CSV per run + aggregate tables + plots + event log (I7)

**When**
- When do we re-allocate? → on every event (arrival, operator release, deadline expiry) — rolling horizon (I8)
- When does TOA advise? → on assignment, then every N simulated seconds (config, default 60 s) and on state change (I9)
- When does a request expire? → synthetic deadline per severity class (I10)

**Why**
- Why global matching beats greedy? → it can give a scarce, uniquely qualified operator to the critical case (brief §6 counter-example) (I11)
- Why should fatigue matter? → only because our model says so → must ablate (I12)

**How**
- How do we solve the assignment? → `scipy.optimize.linear_sum_assignment` with dummy "unassigned" columns; brute force to cross-check in tests (I13)
- How do we prevent future-data leakage? → the simulator hands the advisory a `StateView` that only exposes points with `timestamp ≤ t` (I14)
- How do we keep provenance? → each field carries an origin tag; a provenance table is exported with every run (I15)

## Technique 2 — SCAMPER on TOA

| Lens | Idea |
|---|---|
| **Substitute** | ego vehicle → aircraft; nearby vehicles/traffic light → candidate airports + weather; PVT → research-informed latency distribution (I16) |
| **Combine** | use TOA's ρ also inside Algorithm A's pair cost, so allocation and advice share one operator model (I17) |
| **Adapt** | λ's anti-flip-flop queue → hysteresis: only switch recommendation if the new best beats the current one by a margin δ (I18) |
| **Modify** | add an explicit `data_quality` goal: candidates with unknown weather / runway are scored lower, not treated as safe (I19) |
| **Put to other use** | the same scoring engine produces explanations: "DIVERT:LLBG ranked 1st because time-proxy=high, runway=ok, weather=unknown" (I20) |
| **Eliminate** | no ML, no 30 ms loop, no human study, no real control commands (I21) |
| **Reverse** | instead of "best airport for the aircraft", also report "how many airports were excluded and why" as an advisory metric (I22) |

Extra adaptation ideas:
- Operator "cognitive load" goal from the paper → our `operator_workload` goal: a slow / tired operator gets a simpler, earlier option preferred (I23)
- Severity proxy from observed behaviour: rapid descent rate in trajectory → `derived_from_observed` urgency hint, used only as an optional feature (I24)
- Deadline from geometry: time-to-nearest-feasible-airport proxy as an urgency signal (I25)

## Technique 3 — Reverse brainstorming (how to fail → guard rail)

| How to fail | Guard rail |
|---|---|
| Adaptive wins only because it sees information the baselines don't | All methods get the same `AllocationInput`; baselines may ignore fields but never get less (I26) |
| FIFO and First Available behave identically → "3 baselines" is fake | Define them differently (D5) and add severity-first greedy; report when they coincide (I27) |
| Fatigue→latency relation is invented, then "discovered" in results | Three fatigue-effect settings including **zero effect**; report results as conditional (I28) |
| Solver leaves emergencies unassigned to save cost | q[i] > max possible pair cost, so covering always beats not covering (I29) |
| Dataset columns guessed wrong | Adapter reads, validates and prints the real schema first; synthetic fixtures until verified (I30) |
| Advisory uses future positions | `StateView` + a test that fails if any point after t is read (I31) |
| "Nearest airport = safe" claims | Wording rule: "highest-scoring under simplified assumptions", `simulation_only=true` on every output (I32) |
| Only synthetic data → grade penalty | Real OpenSky trajectories + real airports are the minimum real data; Brazil survey for fatigue distribution (I33) |
| Too much scope, nothing finished | Phase gates: synthetic MVP end-to-end first, then real data, then TOA, then experiments (I34) |
| Results not reproducible | One seed → numpy `Generator` per component (arrivals, operators, latency), config hash in each result (I35) |
| Busy operator assigned twice | invariant check after every allocation event + test (I36) |
| Results without variance | 10+ seeds per config, paired comparisons, bootstrap CI, save per-run rows (I37) |
| Report overclaims safety | limitations section written alongside code, not at the end (I38) |
| Missing AI-use / contribution disclosure | template in `docs/` from day 1 (I39) |

---

## Ideas Organised by Category

### A. Allocation (Algorithm A)
I11, I13, I17, I29, I36, I8, I10, I26, I27

### B. Advisory (Algorithm B)
I6, I9, I16, I18, I19, I20, I22, I23, I24, I25, I32

### C. Operators & fatigue model
I1, I5, I12, I28

### D. Data & provenance
I2, I3, I4, I14, I15, I30, I31, I33

### E. Engineering & evaluation
I7, I21, I34, I35, I37, I38, I39

---

## Key Insights

### Insight 1: TOA's personal parameter ρ is the bridge between the two algorithms
**Description:** One operator model (ρ, fatigue, workload) feeds both the allocation pair cost and the advisory's time estimates. This makes the project one coherent system instead of two separate ones.
**Source:** SCAMPER (Combine), Starbursting (How).
**Impact:** High · **Effort:** Low
**Why it matters:** Gives a clear "adaptation of the paper" story, and the EMA update of ρ affects future allocations.

### Insight 2: The paper's own update formula has a unit mismatch, so we must define ρ cleanly
**Description:** The paper keeps ρ ∈ [0,1] but updates it with a raw duration in seconds (ρ = 7/8·ρ + 1/8·t). We define ρ as a normalised latency (observed / reference latency, clipped) and say so in the report.
**Source:** close reading of §4.1.
**Impact:** Medium · **Effort:** Low
**Why it matters:** Shows critical engagement with the source paper, which graders reward.

### Insight 3: The fatigue effect must be an experimental variable, not a hidden assumption
**Description:** Fatigue-effect strength {none, moderate, strong} protects validity. If adaptive allocation only wins when fatigue matters, that is an honest, reportable finding.
**Source:** Reverse brainstorming, brief §8.
**Impact:** High · **Effort:** Low

### Insight 4: Covering must dominate cost
**Description:** Setting q[i] = M + severity_weight[i] with M > max pair cost makes the solver cover as many emergencies as possible, then prefer critical ones, then minimise cost. This is a lexicographic objective in a single matrix that `linear_sum_assignment` solves exactly.
**Source:** Reverse brainstorming, Starbursting (How).
**Impact:** High · **Effort:** Low

### Insight 5: Real trajectories plus synthetic timing is the honest middle ground
**Description:** Flight paths and the 7700 onset come from OpenSky (observed). Putting 5/15/30 of them into one window is a scenario re-timing (synthetic) and is labelled that way.
**Source:** Starbursting (What/When), reverse brainstorming (I33).
**Impact:** High · **Effort:** Medium

### Insight 6: Hysteresis is the paper's A_w queue in aviation form
**Description:** TOA refuses to flip-flop between recommendations. Our advisory only switches CONTINUE→DIVERT:X→DIVERT:Y if the new score beats the current one by δ. "Recommendation stability" then becomes a measurable advisory metric.
**Source:** SCAMPER (Adapt).
**Impact:** Medium · **Effort:** Low

---

## Decisions for Approval

| # | Decision | Recommendation |
|---|---|---|
| **D1** | Repo & stack | New git repo **inside `~/Desktop/Flying TOA`** (not the home-folder repo). Python 3.11+, `src/aviation_toa/` layout from the brief, `dataclasses` + explicit validators (no Pydantic), deps: numpy, scipy, pandas, pyyaml, matplotlib, pytest. No OR-Tools unless needed. |
| **D2** | Allocation solver | `scipy.optimize.linear_sum_assignment` on a square matrix: real operators + one dummy "unassigned" column per emergency with cost q[i]; ineligible pairs = forbidden (large cost, then rejected). Brute-force solver in tests (≤ 6×6) to cross-check optimality. Deterministic tie-break by (emergency_id, operator_id). |
| **D3** | Objective | Pair cost = w_t·T_norm + w_f·F_norm + w_w·W_norm, all in [0,1], default weights 0.5/0.3/0.2. Unassigned penalty q[i] = M + s[i] with M > max pair cost (coverage first), s by severity: critical 4, high 3, medium 2, low 1, unknown 2. |
| **D4** | Re-allocation policy | Rolling horizon: re-solve on every arrival / release / expiry over **waiting** emergencies and **free** operators. No pre-emption of in-progress assistance in the MVP. |
| **D5** | Baselines | (1) **First Available**: requests in arrival order, operators in ID order, first eligible. (2) **FIFO-fastest**: oldest waiting request first, gets the eligible operator with the lowest expected latency. (3) **Severity-first greedy**: highest severity first, then FIFO-fastest. Plus ablation **Adaptive-no-fatigue** (w_f = 0, latency ignores fatigue). |
| **D6** | Severity | Never from 7700 alone. Scenario generator samples categories {critical, high, medium, low, unknown} from a configurable distribution **[synthetic]**. Optional `derived_from_observed` urgency hint (rapid descent) only as a feature, off by default. |
| **D7** | Qualifications | Aircraft families from the ICAO type in the flight data **[data?]**; unknown type → `unknown` family needs an operator with the `generalist` rating. Operator ratings are **[synthetic]**; captains get more ratings than first officers if the survey has role **[data?]**. |
| **D8** | Operator model (TOA ρ) | latency_s = base_s × (1 + β·fatigue) × ρ-scaling; base from a log-normal PVT-like distribution with parameters cited from published PVT norms; β ∈ {0, 0.5, 1.0} as the **fatigue-effect** experiment variable. ρ = normalised latency (observed / reference, clipped to [0,1]), updated with the paper's EMA 7/8·ρ + 1/8·ρ_obs. Fatigue score drawn from the Brazil survey's distribution once verified **[data?]**; until then a labelled synthetic distribution. |
| **D9** | Time model | Event-driven heap; simulated clock in UTC seconds. Emergency onset = first 7700 point **[data?]**; scenario re-timing puts N flights into a 30-min window (labelled synthetic). Deadlines per severity: critical 120 s, high 300 s, medium 600 s, low 1200 s **[synthetic]**. Assistance duration log-normal per severity **[synthetic]**. |
| **D10** | Advisory (Algorithm B) | Paper structure kept: λ filter → Σ w·μ argmax → recommend / `NO_RECOMMENDATION`. Candidates: CONTINUE + DIVERT:ICAO for `large/medium_airport` within 300 km. λ rules: runway ≥ family minimum (if runway known), distance-time proxy ≤ limit, destination known for CONTINUE. Goals (ours): time-to-ground proxy 0.4, runway adequacy 0.2, weather 0.15, data completeness 0.15, operator workload 0.1. Scores on a 3-level scale {0, 0.5, 1}, like the paper. Hysteresis margin δ = 0.1. Unknown weather/runway → low score, never "OK". |
| **D11** | Advisory baseline & metrics | Baseline `nearest_modeled_feasible_airport`. Metrics: abstention rate, stability (number of switches), excluded-candidate reasons, input completeness, compute time. Agreement with the historically observed landing airport is reported as **descriptive only**, not accuracy. |
| **D12** | Experiment | 3 variables × 3 levels from the brief (load 5/15/30 × pool 10/30/50 × fatigue low/med/high) = 27 configs × **10 seeds** × 5 methods (3 baselines + adaptive + ablation). β is run as a sensitivity sweep on a subset of configs. Paired comparisons on identical seeds, mean ± sd, 95% bootstrap CI, Wilcoxon signed-rank for adaptive vs. each baseline. |
| **D13** | Data order | 1) OurAirports (simple CSV), 2) OpenSky Zenodo 7700 set, 3) Brazil fatigue survey, 4) NOAA ISD weather (optional, later), PhysioNet / APERO / ASRS = context only unless freely downloadable. Everything in `data/raw/` gitignored, with a download script + checksum. |
| **D14** | Phase gates | Phase 1 = synthetic end-to-end MVP + tests (allocation only). Phase 2 = real data adapters + advisory. Phase 3 = experiments, plots, report. No phase starts before the previous one's tests pass. |
| **D15** | Honesty guard rails | `simulation_only=true` on every advisory output, provenance column on every table, leakage test, "highest-scoring under simplified assumptions" wording, limitations file written alongside the code. |

---

## Statistics
- Total ideas: 39 (I1–I39)
- Categories: 5
- Key insights: 6
- Decisions for approval: 18 (D1–D18, D5 and D14 revised after reading the course instructions)
- Techniques applied: 3

## Recommended Next Steps
1. **Owner reviews D1–D15** and approves or changes them (the numbers in D3, D8, D9, D10 are starting values and can change later without changing the design).
2. Answer the open questions below.
3. Then `/bmad:tech-spec` (or straight to Phase 1 MVP, since the brief already defines architecture and data contracts).

### Open questions — answered 2026-12-10
- Q1 Team: **owner works alone.** The course says teams of 2–3, so a solo project should be confirmed with the lecturer. The contributions section will state single-author work.
- Q2 Dates: **soon** (exact date not given). Report due one day before the first presentation, so scope must stay tight.
- Q3 Course instructions: `הנחיות_לפרויקט_בהנדסת_תוכנה.docx` (course 7030910, semester A). Read; changes in the addendum below. It takes priority over the brief's summary.
- Q4 Data: **ask the owner before every download.**
- Language: **all work in English** (code, docs, report, presentation).

---

## Addendum — changes after reading the official course instructions

What the instructions add or change compared with the brief:

| Course requirement (from the .docx) | Effect on our design |
|---|---|
| Baseline: "where possible implement a suitable **linear or non-linear program**; an efficient alternative algorithm or original alternatives score better" | **D5 revised**: add a **MILP baseline** (`scipy.optimize.milp`, same objective, same online information) next to the greedy baselines. Also an **offline hindsight MILP** that sees all arrivals in advance, reported only as an upper-bound reference and never as a fair competitor. |
| "An online method gets only the information available at decision time" | Already D4/D15; the hindsight bound is labelled clearly as not online. |
| "In every experiment check the output meets the constraints; failures / no solution must be reported explicitly, not hidden in averages" | **D16 (new)**: a `validate_solution()` checker runs after every allocation event in every run. Violations and unserved/expired requests go to separate columns and tables, never only into a mean. |
| "Command line is enough for minimal submission but may hurt the presentation grade" | **D17 (new)**: a visual demo. Recommendation: static HTML/matplotlib timeline (Gantt of operators × emergencies) + map of trajectories and candidate airports, generated by one CLI command. Streamlit only if time allows. |
| "Synthetic only or the paper's own data hurts the grade; real, original data is valued" | Confirms D13: OpenSky + OurAirports are the minimum real inputs. Downloads only after owner approval. |
| Example research question: "does using allocation **history** reduce service gaps over time?" | **D18 (new)**: one experiment question on TOA's ρ history: allocation with the ρ (EMA) update vs. a static profile. Metrics: workload balance across operators and wait-time spread between emergencies. |
| "Discuss at least one scenario where the result differs from expectation or shows a limitation" | Planned: the β = 0 (fatigue not predictive) setting, and the "pool much larger than load" setting where all methods tie. |
| "Explain the trade-off: improving one metric costs which other" | Report coverage vs. mean wait vs. workload balance together for every method. |
| Milestones: proposal ≤1 page → design + first version ≤3 pages → experiments ≤4 pages → final report ≤2 pages (English PDF) + slides | Docs written per milestone in `docs/`. The final report is short, so the analysis must be precise. |
| README: team names, install, small-example command, reproduce-experiments command, expected output location | Part of Phase 1 (D14). |
| "Keep a work history that shows the development process" | Own git repo (D1), small meaningful commits per step. |
| AI-use disclosure: which tools, for what, how outputs were checked | D15 template; every result must come from a real run. |

### Revised / new decisions
- **D5 (revised) Baselines:** First Available, FIFO-fastest, Severity-first greedy, **MILP (same objective, online)**, plus the **Adaptive-no-fatigue** ablation. Offline hindsight MILP = reference bound only.
  - Note: with the same objective, the online MILP and the Hungarian solver should give the same cost each step. That gives two uses: an **independent correctness check** of our solver and a **runtime comparison**. The real differences come from the greedy baselines and from the hindsight bound.
- **D16 (new) Constraint checker** on every allocation event; explicit failure reporting.
- **D17 (new) Visual demo** for the presentation (HTML/matplotlib timeline + map).
- **D18 (new) History experiment:** ρ-EMA updates on vs. off.
- **D14 (tightened, deadline soon):** order is (1) synthetic end-to-end allocation + tests + MILP, (2) OurAirports + OpenSky real data, (3) advisory, (4) experiments + plots, (5) report + slides. Weather (NOAA) and Brazil survey are **stretch goals**; if Brazil data is not used, the fatigue distribution is labelled research-informed synthetic.

---

*Generated by BMAD Method v6 - Creative Intelligence*
*Session duration: ~30 minutes*

---

## Addendum 2 — 2026-12-13 (owner decisions)
- ~~Solo work confirmed~~ **Correction (2026-12-13): the team is Nickolai Korgan and Shira Kahlon**, working together on one machine.
- **Deadline:** ~2–3 days (≈ 2026-12-15/16).
- **D13/D14 revised:** real weather and the Brazil pilot-fatigue survey are **required**, not stretch goals.
  - Weather: historical METAR reports from the Iowa Environmental Mesonet ASOS archive (free, per airport and time), used in the advisory's weather goal.
  - Fatigue: Mendeley Data "Fatigue at Work: Database for the Validation of the Feeling of Fatigue Scale in Civil Aviation" (1,066 Brazilian airline pilots), used for the operators' fatigue distribution (replaces the synthetic one).
- **Process:** after every step, results are shown to the owner before the next step starts.

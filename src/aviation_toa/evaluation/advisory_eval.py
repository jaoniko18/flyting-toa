"""Part A -> Part B on every real 7700 flight (D11). Per seed the flights are shuffled into groups; Part A
matches each group with experts; Part B then advises each flight with its Part A severity [synthetic] and the
rho of its matched expert. No expert -> no advice. Reported as mean and standard deviation over the seeds;
agreement with the historically observed landing airport is DESCRIPTIVE only, not accuracy."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from ..advisory import NO_REC, advise, nearest_feasible, options, replay, switches
from ..data.real import RAW, load
from ..simulation.engine import run
from ..simulation.scenarios import generate_scenario

RHO_LEVELS = {"fast": 0.1, "typical": 0.25, "slow": 0.8}   # comparison only, never used as the advice
NO_EXPERT = "NO_EXPERT"      # Part A found no expert in time (NO_REC = Part B found no suitable airport)
PART_A = {"method": "adaptive", "group_size": 30, "experts": 30, "fatigue": "medium"}

MAX_WORKERS = 3   # each replay worker needs ~850 MB of memory


def match_experts(em: pd.DataFrame, seed: int, cfg: dict) -> pd.DataFrame:
    """Part A: shuffle the flights, split them into groups and match each group with its own experts.
    One row per flight (index flight_id): severity, matched expert, rho at the match (NaN = no expert), waits."""
    order = np.random.default_rng(seed).permutation(len(em))
    rows = []
    for g, start in enumerate(range(0, len(em), PART_A["group_size"])):
        flights = em.iloc[order[start:start + PART_A["group_size"]]]
        sc = generate_scenario(len(flights), PART_A["experts"], PART_A["fatigue"], 1000 * (seed + 1) + g, cfg, flights)
        records = run(sc, PART_A["method"], cfg).records
        for e in sc.emergencies:
            r = records[e.emergency_id]
            got = r["operator_id"] is not None
            rows.append({"flight_id": e.flight_id, "group": g, "severity": e.severity_level,
                         "operator_id": r["operator_id"], "rho": r["rho_at_match"] if got else np.nan,
                         "wait_s": r["assigned_s"] - r["onset_s"] if got else np.nan,
                         "help_s": r["assistance_start_s"] - r["onset_s"] if got else np.nan})
    matches = pd.DataFrame(rows).set_index("flight_id")
    if not matches.index.is_unique or len(matches) != len(em):
        raise ValueError("every flight must appear exactly once")
    return matches


def advise_flight(f: dict, match, airports: pd.DataFrame, weather: pd.DataFrame, cfg: dict, track=None) -> dict:
    """Part B for one flight, using the severity and expert rho in `match` (one row of match_experts)."""
    sev, fam, rho = match["severity"], f["aircraft_family"], match["rho"]
    opts = options(f["onset_lat"], f["onset_lon"], f["onset_altitude_ft"], f, airports, weather, cfg)
    row = {"flight_id": f["flight_id"], "typecode": f["typecode"], "family": fam, "problem": f["problem"],
           **match, "recommendation": NO_EXPERT, "n_options": len(opts),
           "weather_known": bool(opts["visibility_mi"].notna().any()),
           "baseline": nearest_feasible(opts, fam, cfg),
           "observed_landing": f["landing"], "observed_destination": f["destination"], "simulation_only": True}
    if pd.isna(rho):
        return row      # no expert: no advice, but the flight stays in the table
    t0 = time.perf_counter()
    a = advise(opts, fam, sev, rho, cfg)
    row.update(compute_ms=round((time.perf_counter() - t0) * 1000, 2), recommendation=a.recommendation,
               score=a.score, time_min=a.reasons.get("time_min"), n_excluded=sum(a.excluded.values()),
               excl_runway=a.excluded.get("runway_too_short", 0), excl_far=a.excluded.get("too_far_for_severity", 0))
    row.update({f"rec_{name}": advise(opts, fam, sev, level, cfg).recommendation for name, level in RHO_LEVELS.items()})
    row.update({f"mu_{g}": a.reasons.get(g) for g in cfg["advisory"]["weights"][sev]})
    if track is not None:
        r = replay(track, f, airports, weather, sev, rho, cfg)
        row.update(steps=len(r), switches_raw=switches(r["raw"]), switches_hysteresis=switches(r["held"]))
    return row


def run_seed(seed: int, cfg: dict, with_replay: bool = True) -> pd.DataFrame:
    """One seed: Part A on every group, then Part B on every flight; one row per flight."""
    em, ap = load("emergencies"), load("airports")
    wx = pd.read_csv(RAW.parent / "processed" / "weather.csv")
    matches = match_experts(em, seed, cfg).to_dict("index")
    tracks = {}
    if with_replay:
        tr = pd.read_parquet(RAW / "squawk7700_trajectories.parquet.gz",
                             columns=["flight_id", "timestamp", "latitude", "longitude", "altitude"])
        tr = tr.join(em.set_index("flight_id")["onset_utc"], on="flight_id")
        tracks = dict(tuple(tr[tr["timestamp"] >= tr["onset_utc"]].dropna(subset=["latitude"]).groupby("flight_id")))
    rows = []
    for f in em.to_dict("records"):
        fid = f["flight_id"]
        w = wx[wx["flight_id"] == fid].drop_duplicates("ident").set_index("ident")
        rows.append({"seed": seed, **advise_flight(f, matches[fid], ap, w, cfg, tracks.get(fid))})
    return pd.DataFrame(rows)


def run_advisory(cfg: dict, out: Path, seeds=range(10), with_replay: bool = True) -> pd.DataFrame:
    """Repeat run_seed for every seed (several at the same time) and save rows, summary and settings."""
    out.mkdir(parents=True, exist_ok=True)
    seeds, t0, parts = list(seeds), time.time(), []
    workers = min(MAX_WORKERS, len(seeds), os.cpu_count() or 1)
    with ProcessPoolExecutor(workers) as pool:
        for seed, part in zip(seeds, pool.map(partial(run_seed, cfg=cfg, with_replay=with_replay), seeds)):
            parts.append(part)
            print(f"seed {seed} done ({len(parts)}/{len(seeds)})", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out / "per_flight.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summarise_seeds(df), indent=2, default=float))
    (out / "meta.json").write_text(json.dumps({"config": cfg, "seeds": seeds, "rho_levels": RHO_LEVELS, "part_a": PART_A,
                                               "with_replay": with_replay, "flights": int(df["flight_id"].nunique()),
                                               "seconds": round(time.time() - t0, 1)}, indent=2))
    return df


def summarise_seeds(df: pd.DataFrame) -> dict:
    """Mean and (sample) standard deviation of every result over the seeds, plus each seed's own results."""
    per_seed = {int(s): summarise(g) for s, g in df.groupby("seed")}
    table = pd.json_normalize(list(per_seed.values()))
    std = table.std() if len(table) > 1 else table.iloc[0] * 0
    return {"seeds": list(per_seed),
            "results": {c: {"mean": table[c].mean(), "std": std[c]} for c in table},
            "per_seed": per_seed}


def summarise(df: pd.DataFrame) -> dict:
    special = {NO_REC: "no_recommendation", NO_EXPERT: "no_expert"}
    kind = df["recommendation"].map(lambda r: special.get(r, r.split(":")[0].lower()))
    advised = df[kind != "no_expert"]
    landed = df["observed_landing"].notna()
    # airport the advisory chose: CONTINUE means the planned destination; no recommendation / no expert stay as text,
    # so it never matches a landing but the flight still counts in the total
    adv_ap = df["recommendation"].str.removeprefix("DIVERT:").where(kind != "continue", df["observed_destination"])
    # airport the baseline chose: CONTINUE means the planned destination
    base_ap = df["baseline"].str.removeprefix("DIVERT:").where(df["baseline"] != "CONTINUE", df["observed_destination"])
    s = {
        "flights": len(df),
        "recommendation_kind": {k: int((kind == k).sum()) for k in ("divert", "continue", "no_recommendation", "no_expert")},
        "abstention_rate": float((df["recommendation"] == NO_REC).mean()),
        "abstention_by_severity": df.groupby("severity")["recommendation"].apply(lambda r: float((r == NO_REC).mean())).to_dict(),
        "mean_options": float(df["n_options"].mean()),
        "mean_excluded_runway": float(df["excl_runway"].mean()),
        "mean_excluded_far": float(df["excl_far"].mean()),
        "same_as_nearest_baseline": float((df["recommendation"] == df["baseline"]).mean()),
        "rho_changes_advice_fast_vs_slow": float((advised["rec_fast"] != advised["rec_slow"]).mean()),
        "compute_ms_mean": float(df["compute_ms"].mean()),
        "descriptive_only": {
            "advisory_matches_observed_landing": float((adv_ap[landed] == df["observed_landing"][landed]).mean()),
            "baseline_matches_observed_landing": float((base_ap[landed] == df["observed_landing"][landed]).mean()),
            "always_continue_matches_observed_landing": float((df["observed_destination"][landed]
                                                               == df["observed_landing"][landed]).mean()),
            "n_with_observed_landing": int(landed.sum()),
            "n_no_recommendation_with_observed_landing": int((kind[landed] == "no_recommendation").sum()),
            "n_no_expert_with_observed_landing": int((kind[landed] == "no_expert").sum()),
        },
    }
    if "rho" in df:   # the Part A -> Part B link; flights with an expert only
        differs = advised["recommendation"] != advised["rec_typical"]
        s["mean_wait_for_expert_s"] = float(advised["wait_s"].mean())
        s["mean_time_until_help_starts_s"] = float(advised["help_s"].mean())
        s["mean_expert_rho"] = float(advised["rho"].mean())
        s["n_differs_from_typical_expert"] = int(differs.sum())
        s["share_differs_from_typical_expert"] = float(differs.mean())
    if "switches_raw" in df:
        s["mean_switches_without_hysteresis"] = float(df["switches_raw"].mean())
        s["mean_switches_with_hysteresis"] = float(df["switches_hysteresis"].mean())
        s["mean_replay_steps"] = float(df["steps"].mean())
    return s

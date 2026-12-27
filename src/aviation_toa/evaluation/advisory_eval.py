"""Run the advisory on every real 7700 flight (D11). Severity per flight is [synthetic] (seeded draw);
agreement with the historically observed landing airport is DESCRIPTIVE only, not accuracy."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..advisory import NO_REC, advise, nearest_feasible, options, replay, switches
from ..data.real import RAW, load

RHO_LEVELS = {"fast": 0.1, "typical": 0.25, "slow": 0.8}


def run_advisory(cfg: dict, out: Path, seed: int = 0, with_replay: bool = True) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    em, ap = load("emergencies"), load("airports")
    wx = pd.read_csv(RAW.parent / "processed" / "weather.csv")
    sev_names = list(cfg["severity_distribution"])
    sev_p = np.array(list(cfg["severity_distribution"].values()), float)
    severities = rng.choice(sev_names, size=len(em), p=sev_p / sev_p.sum())
    tracks = None
    if with_replay:
        tr = pd.read_parquet(RAW / "squawk7700_trajectories.parquet.gz",
                             columns=["flight_id", "timestamp", "latitude", "longitude", "altitude"])
        tr = tr.join(em.set_index("flight_id")["onset_utc"], on="flight_id")
        tracks = dict(tuple(tr[tr["timestamp"] >= tr["onset_utc"]].dropna(subset=["latitude"]).groupby("flight_id")))
    rows = []
    for k, f in enumerate(em.to_dict("records")):
        sev, fam = str(severities[k]), f["aircraft_family"]
        w = wx[wx["flight_id"] == f["flight_id"]].drop_duplicates("ident").set_index("ident")
        t0 = time.perf_counter()
        opts = options(f["onset_lat"], f["onset_lon"], f["onset_altitude_ft"], f, ap, w, cfg)
        adv = {name: advise(opts, fam, sev, rho, cfg) for name, rho in RHO_LEVELS.items()}
        ms = (time.perf_counter() - t0) * 1000 / len(RHO_LEVELS)
        a = adv["typical"]
        row = {"flight_id": f["flight_id"], "typecode": f["typecode"], "family": fam, "severity": sev,
               "problem": f["problem"], "n_options": a.n_options, "n_excluded": sum(a.excluded.values()),
               "excl_runway": a.excluded.get("runway_too_short", 0), "excl_far": a.excluded.get("too_far_for_severity", 0),
               "recommendation": a.recommendation, "score": a.score, "time_min": a.reasons.get("time_min"),
               "weather_known": bool(opts["visibility_mi"].notna().any()), "compute_ms": round(ms, 2),
               "rec_fast": adv["fast"].recommendation, "rec_slow": adv["slow"].recommendation,
               "baseline": nearest_feasible(opts, fam, cfg),
               "observed_landing": f["landing"], "observed_destination": f["destination"],
               "simulation_only": True}
        row.update({f"mu_{g}": a.reasons.get(g) for g in cfg["advisory"]["weights"][sev]})
        if tracks is not None and f["flight_id"] in tracks:
            r = replay(tracks[f["flight_id"]], f, ap, w, sev, RHO_LEVELS["typical"], cfg)
            row.update(steps=len(r), switches_raw=switches(r["raw"]), switches_hysteresis=switches(r["held"]))
        rows.append(row)
        if (k + 1) % 100 == 0:
            print(f"{k + 1}/{len(em)} flights", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_flight.csv", index=False)
    summary = summarise(df)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return df


def summarise(df: pd.DataFrame) -> dict:
    kind = df["recommendation"].map(lambda r: "no_recommendation" if r == NO_REC else r.split(":")[0].lower())
    landed = df["observed_landing"].notna()
    # airport the advisory chose: CONTINUE means the planned destination; no recommendation stays as text,
    # so it never matches a landing but the flight still counts in the total
    adv_ap = df["recommendation"].str.removeprefix("DIVERT:").where(kind != "continue", df["observed_destination"])
    # airport the baseline chose: CONTINUE means the planned destination
    base_ap = df["baseline"].str.removeprefix("DIVERT:").where(df["baseline"] != "CONTINUE", df["observed_destination"])
    s = {
        "flights": len(df),
        "recommendation_kind": kind.value_counts().to_dict(),
        "abstention_rate": float((df["recommendation"] == NO_REC).mean()),
        "abstention_by_severity": df.groupby("severity")["recommendation"].apply(lambda r: float((r == NO_REC).mean())).to_dict(),
        "mean_options": float(df["n_options"].mean()),
        "mean_excluded_runway": float(df["excl_runway"].mean()),
        "mean_excluded_far": float(df["excl_far"].mean()),
        "same_as_nearest_baseline": float((df["recommendation"] == df["baseline"]).mean()),
        "rho_changes_advice_fast_vs_slow": float((df["rec_fast"] != df["rec_slow"]).mean()),
        "compute_ms_mean": float(df["compute_ms"].mean()),
        "descriptive_only": {
            "advisory_matches_observed_landing": float((adv_ap[landed] == df["observed_landing"][landed]).mean()),
            "baseline_matches_observed_landing": float((base_ap[landed] == df["observed_landing"][landed]).mean()),
            "always_continue_matches_observed_landing": float((df["observed_destination"][landed]
                                                               == df["observed_landing"][landed]).mean()),
            "n_with_observed_landing": int(landed.sum()),
            "n_no_recommendation_with_observed_landing": int((kind[landed] == "no_recommendation").sum()),
        },
    }
    if "switches_raw" in df:
        s["mean_switches_without_hysteresis"] = float(df["switches_raw"].mean())
        s["mean_switches_with_hysteresis"] = float(df["switches_hysteresis"].mean())
        s["mean_replay_steps"] = float(df["steps"].mean())
    return s

"""Algorithm B: TOA-inspired landing advisory (D10, D11). SIMULATION ONLY, not operational advice.

Paper structure kept (Trabelsi et al., IUI 2023):
  options   CONTINUE (to the planned destination) + DIVERT:<ICAO> for large/medium airports within radius
  lambda    hard filter -> excluded options with a reason (runway too short, too far for this severity)
  mu        each goal scored on 3 levels {0, 0.5, 1}; unknown inputs score 0, never "OK"
  weights   one weight set per severity (the paper also uses different sets per situation)
  argmax    sum(w * mu); nothing left -> NO_RECOMMENDATION
  rho       the operator's personal reaction parameter adds coordination time and lowers the load score
  A_w queue hysteresis: switch only if the new best beats the current one by `hysteresis`
Baseline: nearest airport that passes the runway rule; the planned destination counts too (CONTINUE).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data.real import haversine_km

NO_REC = "NO_RECOMMENDATION"


@dataclass
class Advice:
    recommendation: str
    score: float
    reasons: dict                  # chosen option's goal scores, for the explanation
    excluded: dict = field(default_factory=dict)   # reason -> count
    n_options: int = 0
    all_scores: dict = field(default_factory=dict)  # every applicable option -> total score
    simulation_only: bool = True


def weather_level(vis_mi, ceiling_ft) -> float:
    """Flight-category style: good 1, moderate 0.5, poor / unknown 0."""
    if pd.isna(vis_mi) or pd.isna(ceiling_ft):
        return 0.0
    if ceiling_ft > 3000 and vis_mi > 5:
        return 1.0
    if ceiling_ft >= 1000 and vis_mi >= 3:
        return 0.5
    return 0.0


def options(lat, lon, alt_ft, flight, airports, weather, cfg) -> pd.DataFrame:
    """All options with their inputs. `weather` = this flight's METAR rows indexed by ICAO."""
    a = cfg["advisory"]
    d = haversine_km(lat, lon, airports["latitude_deg"].to_numpy(), airports["longitude_deg"].to_numpy())
    near = airports.assign(distance_km=d)[d <= a["radius_km"]]
    opts = near.assign(option="DIVERT:" + near["ident"])
    dest = flight.get("destination")
    if isinstance(dest, str) and dest in airports["ident"].values:
        row = airports[airports["ident"] == dest].iloc[0]
        dkm = float(haversine_km(lat, lon, row["latitude_deg"], row["longitude_deg"]))
        opts = opts[opts["ident"] != dest]
        opts = pd.concat([pd.DataFrame([{**row.to_dict(), "distance_km": dkm, "option": "CONTINUE"}]), opts])
    opts = opts.reset_index(drop=True)
    opts["time_min"] = opts["distance_km"] / a["speed_km_per_min"] + a["approach_overhead_min"]
    w = weather.reindex(opts["ident"])
    opts["visibility_mi"], opts["ceiling_ft"] = w["visibility_mi"].to_numpy(), w["ceiling_ft"].to_numpy()
    return opts


def advise(opts: pd.DataFrame, family: str, severity: str, rho: float, cfg: dict) -> Advice:
    a = cfg["advisory"]
    coord_min = rho * cfg["latency_ref_s"] / 60          # TOA rho: slower operator -> more time
    t = opts["time_min"] + coord_min
    rmin = a["min_runway_ft"][family]
    rwy = opts["longest_runway_ft"]
    excl = pd.Series("", index=opts.index)
    excl[rwy.notna() & (rwy < rmin)] = "runway_too_short"
    excl[(excl == "") & (t > a["time_limit_min"][severity])] = "too_far_for_severity"
    ok = opts[excl == ""]
    excluded = excl[excl != ""].value_counts().to_dict()
    if ok.empty:
        return Advice(NO_REC, 0.0, {}, excluded, len(opts))
    tk, lim = t[ok.index], a["time_limit_min"][severity]
    mu = pd.DataFrame({
        "time": np.select([tk <= lim / 3, tk <= 2 * lim / 3], [1.0, 0.5], 0.0),  # relative to severity limit
        "runway": np.select([ok["longest_runway_ft"] >= 1.5 * rmin, ok["longest_runway_ft"] >= rmin], [1.0, 0.5], 0.0),
        "weather": [weather_level(v, c) for v, c in zip(ok["visibility_mi"], ok["ceiling_ft"])],
        "data": (ok["longest_runway_ft"].notna().astype(float) + ok["visibility_mi"].notna().astype(float)) / 2,
        "load": np.where(ok["option"] == "CONTINUE", 1.0, 0.5 if rho <= 0.5 else 0.0),
        "continuity": (ok["option"] == "CONTINUE").astype(float),   # stay on the flight plan
    }, index=ok.index)
    weights = a["weights"][severity]                                 # per-severity weight set
    total = sum(weights[g] * mu[g] for g in mu)
    best = total.idxmax()  # ties -> first row: CONTINUE first, then nearest
    return Advice(ok.at[best, "option"], round(float(total[best]), 3),
                  {**mu.loc[best].to_dict(), "time_min": round(float(tk[best]), 1)}, excluded, len(opts),
                  dict(zip(ok["option"], total.round(3))))


def nearest_feasible(opts: pd.DataFrame, family: str, cfg: dict) -> str:
    """Baseline: nearest airport whose runway is known and long enough (no weather, no severity).
    The planned destination competes like any other airport; if it is the nearest -> CONTINUE."""
    rmin = cfg["advisory"]["min_runway_ft"][family]
    ok = opts[opts["longest_runway_ft"] >= rmin]
    return ok.sort_values("distance_km")["option"].iat[0] if len(ok) else NO_REC


def replay(track: pd.DataFrame, flight, airports, weather, severity, rho, cfg) -> pd.DataFrame:
    """Re-advise every step_s along the real track after onset; count switches with and without hysteresis."""
    a = cfg["advisory"]
    track = track.set_index("timestamp").sort_index()[["latitude", "longitude", "altitude"]]
    track = track[~track.index.duplicated()]
    times = pd.date_range(track.index[0], track.index[-1], freq=f"{a['step_s']}s")[: a["max_steps"]]
    pts = track.reindex(track.index.union(times)).interpolate("time").loc[times]
    rows, current = [], None
    for ts, p in pts.iterrows():
        opts = options(p["latitude"], p["longitude"], p["altitude"], flight, airports, weather, cfg)
        adv = advise(opts, flight["aircraft_family"], severity, rho, cfg)
        held_score = adv.all_scores.get(current, -1.0)   # -1: held option no longer applicable
        if current is None or held_score < 0 or adv.score > held_score + a["hysteresis"]:
            current = adv.recommendation
        rows.append({"t": ts, "raw": adv.recommendation, "held": current, "score": adv.score})
    return pd.DataFrame(rows)


def switches(seq) -> int:
    seq = list(seq)
    return sum(a != b for a, b in zip(seq, seq[1:]))

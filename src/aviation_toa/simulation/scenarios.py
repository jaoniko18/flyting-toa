"""Scenario generator (D6, D9). With cfg flight_source=opensky the emergencies are real OpenSky 7700
flights (id, aircraft family) [observed]; arrival timing, severity, deadlines and durations stay [synthetic]."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import yaml

from ..models import DEADLINE_S, EmergencyRequest, VirtualOperator
from ..profiles import generate_operators


def load_config(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


@dataclass
class Scenario:
    scenario_id: str
    seed: int
    n_emergencies: int
    n_operators: int
    fatigue_level: str
    emergencies: list[EmergencyRequest]
    operators: list[VirtualOperator]

    def fresh(self) -> "Scenario":
        """Independent copy so every method starts from the identical state (paired seeds)."""
        return copy.deepcopy(self)


def generate_scenario(n_emergencies: int, n_operators: int, fatigue_level: str, seed: int, cfg: dict,
                      flights=None) -> Scenario:
    """`flights` (optional): table with exactly these real flights to use, instead of a random sample."""
    if flights is not None and len(flights) != n_emergencies:
        raise ValueError(f"expected {n_emergencies} flights, got {len(flights)}")
    rng = np.random.default_rng(seed)
    ops = generate_operators(n_operators, fatigue_level, cfg, rng)
    sev_names = list(cfg["severity_distribution"].keys())
    sev_p = np.array(list(cfg["severity_distribution"].values()), dtype=float)
    fam_names = list(cfg["aircraft_families"].keys())
    fam_p = np.array(list(cfg["aircraft_families"].values()), dtype=float)
    times = np.sort(rng.uniform(0, cfg["window_s"], size=n_emergencies))
    real = flights
    if real is None and cfg.get("flight_source") == "opensky":  # real 7700 flights, re-timed into the window [synthetic timing]
        from ..data.real import load
        fl = load("emergencies")
        real = fl.iloc[rng.choice(len(fl), size=n_emergencies, replace=False)]
    ems = []
    for k, t in enumerate(times):
        sev = str(rng.choice(sev_names, p=sev_p / sev_p.sum()))
        fam = str(rng.choice(fam_names, p=fam_p / fam_p.sum()))
        fid, prov = f"SYN{seed}-{k:03d}", "synthetic"
        if real is not None:
            fam, fid, prov = real["aircraft_family"].iat[k], real["flight_id"].iat[k], "observed"
        dur = float(rng.lognormal(np.log(cfg["duration_median_s"][sev]), cfg["duration_sigma"]))
        deadline = DEADLINE_S[sev]
        ems.append(EmergencyRequest(
            emergency_id=f"E{k:03d}", flight_id=fid, event_time_s=float(t), provenance=prov,
            aircraft_family=fam, severity_level=sev, response_deadline_s=deadline,
            assistance_duration_s=dur, expires_at_s=float(t) + cfg["expiry_multiplier"] * deadline))
    sid = f"L{n_emergencies}-P{n_operators}-F{fatigue_level}-S{seed}"
    return Scenario(sid, seed, n_emergencies, n_operators, fatigue_level, ems, ops)

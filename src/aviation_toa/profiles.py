"""Virtual operator generation (D7, D8). Ratings and latency are [synthetic] (log-normal, reaction-time-like).
Fatigue is either [synthetic] Beta draws or [observed] Brazil pilot-survey values (cfg fatigue_source)."""
from __future__ import annotations

import numpy as np

from .models import GENERALIST, VirtualOperator

FATIGUE_BETA = {"low": (2.0, 8.0), "medium": (5.0, 5.0), "high": (8.0, 2.0)}  # Beta(a, b) params


def rho_from_latency(latency_s: float, latency_ref_s: float) -> float:
    """TOA personal parameter: normalised latency, clipped to [0, 1] (D8)."""
    return float(np.clip(latency_s / latency_ref_s, 0.0, 1.0))


def rho_prior(fatigue: float, cfg: dict, use_fatigue: bool = True) -> float:
    """What an allocator may know before any history: population median latency, scaled by the
    modelled fatigue effect (beta_model). The operator's own base latency is hidden."""
    beta = cfg["beta_model"] if use_fatigue else 0.0
    return rho_from_latency(cfg["latency_median_s"] * (1.0 + beta * fatigue), cfg["latency_ref_s"])


def survey_fatigue_groups() -> dict[str, np.ndarray]:
    """Real fatigue values from the Brazil pilot survey [observed], split into thirds by score:
    low = least tired third, medium = middle third, high = most tired third."""
    from .data.real import load
    f = load("fatigue")["fatigue"].to_numpy()
    lo, hi = np.quantile(f, [1 / 3, 2 / 3])
    return {"low": f[f <= lo], "medium": f[(f > lo) & (f < hi)], "high": f[f >= hi]}


def generate_operators(n: int, fatigue_level: str, cfg: dict, rng: np.random.Generator) -> list[VirtualOperator]:
    fams = list(cfg["aircraft_families"].keys())
    fams = [f for f in fams if f != "unknown"]
    p = np.array([cfg["aircraft_families"][f] for f in fams], dtype=float)
    p /= p.sum()
    a, b = FATIGUE_BETA[fatigue_level]
    survey = survey_fatigue_groups()[fatigue_level] if cfg.get("fatigue_source") == "survey" else None
    ops = []
    for k in range(n):
        role = "captain" if rng.random() < cfg["captain_share"] else "first_officer"
        n_ratings = 2 if role == "captain" else 1
        quals = set(rng.choice(fams, size=n_ratings, replace=False, p=p).tolist())
        if rng.random() < cfg["generalist_share"]:
            quals.add(GENERALIST)
        fatigue = float(rng.choice(survey)) if survey is not None else float(rng.beta(a, b))
        base = float(rng.lognormal(np.log(cfg["latency_median_s"]), cfg["latency_sigma"]))
        rp = rho_prior(fatigue, cfg)
        ops.append(VirtualOperator(operator_id=f"OP{k:03d}", qualifications=frozenset(quals), role=role,
                                   fatigue_score=fatigue, base_latency_s=base, rho=rp, rho_prior=rp))
        if survey is not None:
            ops[-1].provenance["fatigue_score"] = "observed"
    return ops

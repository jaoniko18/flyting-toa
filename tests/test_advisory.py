import numpy as np
import pandas as pd
import pytest

from aviation_toa.advisory import NO_REC, advise, nearest_feasible, options, replay, switches, weather_level
from aviation_toa.evaluation.advisory_eval import summarise, summarise_seeds

# Tiny world on the equator: 1 degree of longitude ~ 111 km.
AIRPORTS = pd.DataFrame({
    "ident": ["AAAA", "BBBB", "CCCC", "DDDD"],
    "latitude_deg": [0.0, 0.0, 0.0, 0.0],
    "longitude_deg": [0.2, 0.5, 2.0, 10.0],          # ~22 km, ~55 km, ~222 km, ~1110 km (destination)
    "longest_runway_ft": [4000.0, 9000.0, 12000.0, 10000.0],
})
GOOD = {"visibility_mi": 10.0, "ceiling_ft": float("inf")}
FLIGHT = {"destination": "DDDD", "aircraft_family": "A320fam"}


def wx(**by_ident):
    return pd.DataFrame([{"ident": k, **v} for k, v in by_ident.items()],
                        columns=["ident", "visibility_mi", "ceiling_ft"]).set_index("ident")


def opts(weather=None, lon=0.0):
    w = weather if weather is not None else wx(AAAA=GOOD, BBBB=GOOD, CCCC=GOOD, DDDD=GOOD)
    return options(0.0, lon, 30000, FLIGHT, AIRPORTS, w, CFG)


@pytest.fixture(autouse=True)
def _cfg(cfg):
    global CFG
    CFG = cfg


def test_short_runway_is_excluded_with_reason():
    a = advise(opts(), "A320fam", "critical", 0.25, CFG)
    assert a.recommendation != "DIVERT:AAAA"             # 4,000 ft < 6,000 ft minimum
    assert a.excluded.get("runway_too_short") == 1
    assert a.simulation_only is True


def test_critical_prefers_close_airport_and_excludes_far_continue():
    a = advise(opts(), "A320fam", "critical", 0.25, CFG)
    assert a.recommendation == "DIVERT:BBBB"
    assert "CONTINUE" not in a.all_scores               # ~160 min away > 30 min limit
    assert a.excluded.get("too_far_for_severity", 0) >= 1


def test_unknown_weather_scores_zero_not_ok():
    assert weather_level(np.nan, np.nan) == 0.0
    assert weather_level(10, float("inf")) == 1.0
    assert weather_level(4, 2000) == 0.5
    assert weather_level(0.5, 200) == 0.0
    # same airports, but only CCCC has known good weather -> it gains on the weather and data goals
    a = advise(opts(wx(CCCC=GOOD)), "A320fam", "medium", 0.25, CFG)
    b = advise(opts(), "A320fam", "medium", 0.25, CFG)
    assert a.all_scores["DIVERT:BBBB"] < b.all_scores["DIVERT:BBBB"]


def test_no_applicable_option_gives_no_recommendation():
    big = advise(opts(), "B777_787", "critical", 0.25, CFG)   # needs 8,000 ft within 30 min
    assert big.recommendation in ("DIVERT:BBBB", "DIVERT:CCCC")
    far = opts(lon=-5.0)                                       # nothing within radius, CONTINUE too far
    a = advise(far, "A320fam", "critical", 0.25, CFG)
    assert a.recommendation == NO_REC and a.score == 0.0


def test_slow_operator_rho_adds_time_and_load():
    fast = advise(opts(), "A320fam", "high", 0.1, CFG)
    slow = advise(opts(), "A320fam", "high", 0.8, CFG)
    assert slow.reasons["time_min"] > fast.reasons["time_min"]
    assert slow.all_scores["DIVERT:BBBB"] < fast.all_scores["DIVERT:BBBB"]


def test_baseline_is_nearest_with_long_enough_runway():
    assert nearest_feasible(opts(), "A320fam", CFG) == "DIVERT:BBBB"
    assert nearest_feasible(opts(), "B777_787", CFG) == "DIVERT:BBBB"
    assert nearest_feasible(opts(lon=-5.0), "A320fam", CFG) == "CONTINUE"   # only the destination is possible


def test_baseline_can_choose_the_destination():
    assert nearest_feasible(opts(lon=9.9), "A320fam", CFG) == "CONTINUE"    # destination DDDD is ~11 km away
    no_dest = options(0.0, -5.0, 30000, {"destination": None}, AIRPORTS, wx(), CFG)
    assert nearest_feasible(no_dest, "A320fam", CFG) == NO_REC              # nothing nearby, destination unknown


def test_summary_counts_baseline_continue_as_landing_at_destination():
    df = pd.DataFrame({
        "baseline": ["CONTINUE", "CONTINUE", "DIVERT:BBBB", "DIVERT:BBBB"],
        "observed_destination": ["DDDD", "DDDD", "DDDD", None],
        "observed_landing": ["DDDD", "CCCC", "BBBB", "CCCC"],
        "recommendation": "DIVERT:AAAA", "severity": "high", "rec_fast": "x", "rec_slow": "x",
        "n_options": 1, "excl_runway": 0, "excl_far": 0, "compute_ms": 1.0})
    d = summarise(df)["descriptive_only"]
    assert d["baseline_matches_observed_landing"] == 0.5           # flights 1 and 3
    assert d["always_continue_matches_observed_landing"] == 0.25   # flight 1 only


def test_summary_never_counts_no_recommendation_as_match():
    df = pd.DataFrame({
        "recommendation": [NO_REC, "CONTINUE", "DIVERT:BBBB", "DIVERT:BBBB"],
        "observed_destination": "DDDD", "observed_landing": ["DDDD", "DDDD", "BBBB", "CCCC"],
        "baseline": "DIVERT:AAAA", "severity": "high", "rec_fast": "x", "rec_slow": "x",
        "n_options": 1, "excl_runway": 0, "excl_far": 0, "compute_ms": 1.0})
    d = summarise(df)["descriptive_only"]
    assert d["advisory_matches_observed_landing"] == 0.5           # flights 2 and 3, out of all 4
    assert d["n_no_recommendation_with_observed_landing"] == 1


def test_seed_summary_gives_mean_and_std():
    df = pd.DataFrame({
        "seed": [0, 0, 1, 1], "recommendation": ["CONTINUE", "CONTINUE", "CONTINUE", "DIVERT:BBBB"],
        "observed_destination": "DDDD", "observed_landing": "DDDD",
        "baseline": "CONTINUE", "severity": "high", "rec_fast": "x", "rec_slow": "x",
        "n_options": 1, "excl_runway": 0, "excl_far": 0, "compute_ms": 1.0})
    s = summarise_seeds(df)
    assert s["seeds"] == [0, 1]
    adv = s["results"]["descriptive_only.advisory_matches_observed_landing"]   # 1.0 and 0.5
    assert adv["mean"] == pytest.approx(0.75) and adv["std"] == pytest.approx(np.std([1.0, 0.5], ddof=1))
    assert s["results"]["descriptive_only.baseline_matches_observed_landing"] == {"mean": 1.0, "std": 0.0}


def test_switches_counter():
    assert switches(["A", "A", "B", "B", "A"]) == 2
    assert switches([]) == 0


def test_hysteresis_never_switches_more_than_raw():
    # plane flies east past the airports; the best option changes along the way
    t = pd.date_range("2019-01-01", periods=21, freq="60s", tz="UTC")
    track = pd.DataFrame({"timestamp": t, "latitude": 0.0, "longitude": np.linspace(-1.0, 3.0, 21), "altitude": 30000.0})
    r = replay(track, FLIGHT, AIRPORTS, wx(AAAA=GOOD, BBBB=GOOD, CCCC=GOOD, DDDD=GOOD), "high", 0.25, CFG)
    assert len(r) == 21
    assert switches(r["held"]) <= switches(r["raw"])
    assert set(r["held"]) <= set(r["raw"])                # only ever holds an option that was once best


def test_low_severity_continues_but_critical_diverts():
    # destination DDDD is ~165 min away with good weather: fine for a low-danger plane, not for a critical one
    assert advise(opts(), "A320fam", "low", 0.25, CFG).recommendation == "CONTINUE"
    assert advise(opts(), "A320fam", "critical", 0.25, CFG).recommendation.startswith("DIVERT")
    assert all(abs(sum(w.values()) - 1) < 1e-9 for w in CFG["advisory"]["weights"].values())

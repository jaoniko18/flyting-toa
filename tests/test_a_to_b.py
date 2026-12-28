"""The link from Part A (expert matching) to Part B (landing advice)."""
import numpy as np
import pandas as pd
import pytest

from aviation_toa.advisory import NO_REC, advise, options
from aviation_toa.data.real import OUT
from aviation_toa.evaluation import advisory_eval as ev
from aviation_toa.evaluation.metrics import run_metrics
from aviation_toa.simulation.engine import run
from aviation_toa.simulation.scenarios import generate_scenario
from conftest import ROOT

needs_data = pytest.mark.skipif(not (OUT / "emergencies.csv").exists(),
                                reason="run `python -m aviation_toa.cli data` first")
FAMILIES = ["A320fam", "B737fam", "B777_787", "A330_350", "Ejet", "unknown"]
AIRPORTS = pd.DataFrame({"ident": ["BBBB", "CCCC", "DDDD"], "latitude_deg": 0.0,
                         "longitude_deg": [0.5, 2.0, 10.0], "longest_runway_ft": [9000.0, 12000.0, 10000.0]})
WX = pd.DataFrame({"visibility_mi": 10.0, "ceiling_ft": 9000.0}, index=["BBBB", "CCCC", "DDDD"])


def flights(n):
    return pd.DataFrame({"flight_id": [f"F{k:03d}" for k in range(n)],
                         "aircraft_family": [FAMILIES[k % 6] for k in range(n)], "typecode": "X", "problem": None,
                         "onset_lat": 0.0, "onset_lon": 0.0, "onset_altitude_ft": 30000,
                         "destination": "DDDD", "landing": "DDDD"})


def test_every_flight_appears_exactly_once_and_last_group_is_smaller(cfg):
    em = flights(832)
    a, b = ev.match_experts(em, 0, cfg), ev.match_experts(em, 1, cfg)
    for m in (a, b):
        assert len(m) == 832 and sorted(m.index) == sorted(em["flight_id"])
        assert m.groupby("group").size().tolist() == [30] * 27 + [22]
    assert list(a.index) != list(b.index)                          # another seed, another shuffle
    pd.testing.assert_frame_equal(a, ev.match_experts(em, 0, cfg))   # same seed, same result


def test_match_table_equals_the_part_a_runs(cfg, monkeypatch):
    seen = []

    def spy(sc, method, c):
        assert method == "adaptive" and sc.n_operators == 30 and sc.fatigue_level == "medium"
        seen.append((sc, run(sc, method, c)))
        return seen[-1][1]

    monkeypatch.setattr(ev, "run", spy)
    em = flights(70)
    m = ev.match_experts(em, 3, cfg)
    families = em.set_index("flight_id")["aircraft_family"]
    for sc, res in seen:
        for e in sc.emergencies:
            r = res.records[e.emergency_id]
            assert e.aircraft_family == families[e.flight_id]
            assert m.at[e.flight_id, "severity"] == r["severity"] == e.severity_level
            if r["operator_id"] is None:                           # no expert: everything stays empty
                assert m.loc[e.flight_id, ["operator_id", "rho", "wait_s", "help_s"]].isna().all()
                continue
            assert m.at[e.flight_id, "operator_id"] == r["operator_id"]
            assert m.at[e.flight_id, "rho"] == r["rho_at_match"]
            assert m.at[e.flight_id, "wait_s"] == r["assigned_s"] - r["onset_s"]


def test_rho_is_the_value_at_the_match_not_the_final_one(cfg):
    sc = generate_scenario(30, 5, "medium", 1, cfg)
    res = run(sc, "adaptive", cfg)
    updated = 0
    for o in res.operators:
        rho = o.rho_prior
        for h in o.history:                                        # replay the documented update by hand
            got = res.records[h["emergency_id"]]["rho_at_match"]
            assert got == pytest.approx(rho)
            updated += got != o.rho_prior
            rho = 7 / 8 * rho + 1 / 8 * min(h["latency_s"] / cfg["latency_ref_s"], 1.0)
        assert o.rho == pytest.approx(rho)
    assert updated > 0                                             # some experts really had an earlier job


def test_part_b_uses_severity_and_rho_of_the_match(cfg, monkeypatch):
    f = flights(1).iloc[0].to_dict()
    match = {"group": 0, "severity": "high", "operator_id": "OP001", "rho": 0.61, "wait_s": 5.0, "help_s": 40.0}
    seen = []
    monkeypatch.setattr(ev, "replay", lambda tr, fl, ap, w, sev, rho, c:
                        seen.append((sev, rho)) or pd.DataFrame({"raw": ["x"], "held": ["x"]}))
    row = ev.advise_flight(f, match, AIRPORTS, WX, cfg, track="track")
    want = advise(options(0.0, 0.0, 30000, f, AIRPORTS, WX, cfg), "A320fam", "high", 0.61, cfg)
    assert (row["severity"], row["rho"]) == ("high", 0.61)
    assert (row["recommendation"], row["score"], row["time_min"]) == \
        (want.recommendation, want.score, want.reasons["time_min"])
    assert seen == [("high", 0.61)]                                # the replay gets them too


def test_no_expert_gives_no_advice_and_is_counted_apart(cfg, monkeypatch):
    none = {"group": 0, "severity": "low", "operator_id": None, "rho": np.nan, "wait_s": np.nan, "help_s": np.nan}
    some = {"group": 0, "severity": "low", "operator_id": "OP001", "rho": 0.25, "wait_s": 10.0, "help_s": 40.0}
    f = flights(1).iloc[0].to_dict()
    rows = [ev.advise_flight(f, some, AIRPORTS, WX, cfg)]          # CONTINUE = the real landing
    rows.append({**rows[0], "recommendation": NO_REC, "rec_typical": NO_REC})
    monkeypatch.setattr(ev, "advise", lambda *a: pytest.fail("no expert, so no advice"))
    monkeypatch.setattr(ev, "replay", lambda *a: pytest.fail("no expert, so no replay"))
    rows.append(ev.advise_flight(f, none, AIRPORTS, WX, cfg, track="track"))
    assert rows[2]["recommendation"] == ev.NO_EXPERT
    s = ev.summarise(pd.DataFrame(rows))
    assert s["flights"] == 3
    assert s["recommendation_kind"] == {"divert": 0, "continue": 1, "no_recommendation": 1, "no_expert": 1}
    assert s["descriptive_only"]["advisory_matches_observed_landing"] == pytest.approx(1 / 3)
    assert s["mean_wait_for_expert_s"] == 10.0
    assert s["n_differs_from_typical_expert"] == 0                 # the missing expert is not a difference


def test_no_expert_really_comes_out_of_part_a(cfg, monkeypatch):
    monkeypatch.setitem(ev.PART_A, "experts", 1)
    m = ev.match_experts(flights(30), 0, cfg)
    assert len(m) == 30 and m["operator_id"].isna().any()
    assert (m["rho"].isna() == m["operator_id"].isna()).all()


def test_wrong_number_of_flights_is_refused(cfg):
    with pytest.raises(ValueError):
        generate_scenario(5, 5, "medium", 0, cfg, flights(4))


@needs_data
def test_part_a_results_are_unchanged(cfg):
    saved = pd.read_csv(ROOT / "reports/results/real/runs.csv")
    real = dict(cfg, fatigue_source="survey", flight_source="opensky")
    for load, pool, fatigue, seed in [(30, 10, "high", 0), (30, 30, "medium", 4), (15, 10, "low", 9)]:
        got = run_metrics(run(generate_scenario(load, pool, fatigue, seed, real), "adaptive", real))
        old = saved[(saved["scenario_id"] == got["scenario_id"]) & (saved["method"] == "adaptive")]
        assert len(old) == 1
        for k, v in got.items():
            if not k.startswith("allocation_compute_ms"):
                assert old[k].iat[0] == (pytest.approx(v) if isinstance(v, float) else v), k

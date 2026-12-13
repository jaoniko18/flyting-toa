import numpy as np
import pytest

from aviation_toa.data.real import OUT, aircraft_family, haversine_km
from aviation_toa.simulation.scenarios import generate_scenario

needs_data = pytest.mark.skipif(not (OUT / "emergencies.csv").exists(),
                                reason="run `python -m aviation_toa.cli data` first")


def test_aircraft_family_mapping():
    assert aircraft_family("A320") == aircraft_family("A21N") == "A320fam"
    assert aircraft_family("B738") == aircraft_family("B38M") == "B737fam"
    assert aircraft_family("B77W") == aircraft_family("B789") == "B777_787"
    assert aircraft_family("E75L") == "Ejet"
    assert aircraft_family("C172") == aircraft_family(None) == "unknown"


def test_haversine_known_distance():
    # Tel Aviv LLBG -> London EGLL is about 3,580 km
    assert haversine_km(32.011, 34.887, 51.471, -0.461) == pytest.approx(3580, rel=0.02)


@needs_data
def test_processed_tables_sane():
    from aviation_toa.data.real import load
    em, ap, c, f = load("emergencies"), load("airports"), load("candidates"), load("fatigue")
    assert em["flight_id"].is_unique and len(em) > 800
    assert ap["ident"].str.fullmatch(r"[A-Z]{4}").all()
    assert (c["distance_km"] <= 300).all() and (c["distance_km"] >= 0).all()
    assert f["fatigue"].between(0, 1).all()


@needs_data
def test_survey_fatigue_groups_are_ordered():
    from aviation_toa.profiles import survey_fatigue_groups
    g = survey_fatigue_groups()
    assert g["low"].max() <= g["medium"].min() and g["medium"].max() <= g["high"].min()


@needs_data
def test_real_scenario_uses_observed_flights_and_fatigue(cfg):
    real = dict(cfg, fatigue_source="survey", flight_source="opensky")
    sc = generate_scenario(15, 10, "high", seed=3, cfg=real)
    assert all(e.provenance == "observed" and not e.flight_id.startswith("SYN") for e in sc.emergencies)
    assert len({e.flight_id for e in sc.emergencies}) == 15
    assert all(o.provenance["fatigue_score"] == "observed" for o in sc.operators)
    again = generate_scenario(15, 10, "high", seed=3, cfg=real)
    assert [e.flight_id for e in again.emergencies] == [e.flight_id for e in sc.emergencies]
    assert np.allclose([o.fatigue_score for o in again.operators], [o.fatigue_score for o in sc.operators])

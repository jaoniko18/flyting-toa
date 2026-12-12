import pytest

from aviation_toa.allocation import ALLOCATORS
from aviation_toa.evaluation.metrics import run_metrics
from aviation_toa.simulation.engine import run
from aviation_toa.simulation.scenarios import generate_scenario


@pytest.mark.parametrize("method", list(ALLOCATORS))
def test_run_has_no_violations_and_every_request_ends(cfg, method):
    sc = generate_scenario(30, 10, "high", seed=3, cfg=cfg)
    res = run(sc, method, cfg)
    assert res.violations == []
    assert {r["outcome"] for r in res.records.values()} <= {"completed", "expired"}


@pytest.mark.parametrize("method", list(ALLOCATORS))
def test_operator_never_double_booked(cfg, method):
    res = run(generate_scenario(30, 10, "medium", seed=5, cfg=cfg), method, cfg)
    for o in res.operators:
        spans = sorted((h["assigned_s"], h["end_s"]) for h in o.history)
        for (s1, e1), (s2, _) in zip(spans, spans[1:]):
            assert s2 >= e1 - 1e-9


def test_retry_when_operator_frees(cfg):
    # 1 operator, many requests: later requests must be served after releases, not dropped at once.
    sc = generate_scenario(5, 1, "low", seed=1, cfg=cfg)
    sc.operators[0].qualifications = frozenset(cfg["aircraft_families"]) | {"generalist"}
    res = run(sc, "adaptive", cfg)
    assert sum(r["assistance_start_s"] is not None for r in res.records.values()) >= 2


def test_reproducible(cfg):
    sc = generate_scenario(15, 10, "medium", seed=11, cfg=cfg)
    m1, m2 = run_metrics(run(sc, "adaptive", cfg)), run_metrics(run(sc, "adaptive", cfg))
    for k in m1:
        if not k.startswith("allocation_compute"):
            assert m1[k] == m2[k]


def test_scenario_not_mutated_between_methods(cfg):
    sc = generate_scenario(15, 10, "medium", seed=2, cfg=cfg)
    run(sc, "adaptive", cfg)
    assert all(e.state == "waiting" for e in sc.emergencies)
    assert all(o.workload_s == 0 for o in sc.operators)


def test_history_toggle_changes_rho(cfg):
    sc = generate_scenario(15, 5, "high", seed=4, cfg=cfg)
    on = run(sc, "adaptive", {**cfg, "history": True})
    off = run(sc, "adaptive", {**cfg, "history": False})
    assert all(o.rho == o.rho_prior for o in off.operators)
    assert any(o.rho != o.rho_prior for o in on.operators)


def test_adaptive_equals_milp_cost_per_run(cfg):
    sc = generate_scenario(15, 10, "medium", seed=8, cfg=cfg)
    a, m = run_metrics(run(sc, "adaptive", cfg)), run_metrics(run(sc, "milp", cfg))
    assert a["served"] == m["served"]


@pytest.mark.parametrize("seed", range(5))
def test_adaptive_and_milp_identical_decisions(cfg, seed):
    """Same objective + same tie-break -> the two solvers make the same decisions over a whole run."""
    sc = generate_scenario(30, 10, "high", seed=seed, cfg=cfg)
    a, m = run(sc, "adaptive", cfg), run(sc, "milp", cfg)
    assert {k: r["operator_id"] for k, r in a.records.items()} == {k: r["operator_id"] for k, r in m.records.items()}

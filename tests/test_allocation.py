import itertools

import numpy as np
import pytest

from aviation_toa.allocation import ALLOCATORS, adaptive, first_available, milp_online, severity_first
from aviation_toa.allocation.scoring import AllocContext, Weights, objective
from aviation_toa.eligibility import is_eligible
from helpers import em, op

CTX = AllocContext(Weights(), pool_max_workload=0.0)


def brute_force(waiting, ops, ctx):
    """Exhaustive optimum, only for tiny instances (<= 6 x 6), used to cross-check solvers."""
    best, best_val = [], float("inf")
    choices = [[None] + [o for o in ops if is_eligible(e, o)] for e in waiting]
    for combo in itertools.product(*choices):
        used = [o.operator_id for o in combo if o is not None]
        if len(used) != len(set(used)):
            continue
        a = [(e.emergency_id, o.operator_id) for e, o in zip(waiting, combo) if o is not None]
        v = objective(a, waiting, ops, ctx.weights, ctx.pool_max_workload)
        if v < best_val - 1e-12:
            best, best_val = a, v
    return best, best_val


def test_manual_example_global_beats_first_available():
    """Brief section 6: B (low) arrives first, A (critical) second. Only O1 is rated for A;
    O1 and O2 are rated for B. First Available gives O1 to B and leaves A unserved;
    global matching gives O1->A and O2->B."""
    b = em("B", fam="A320fam", sev="low", t=0.0)
    a = em("A", fam="B777_787", sev="critical", t=1.0)
    o1 = op("O1", quals=("A320fam", "B777_787"), rho=0.3)
    o2 = op("O2", quals=("A320fam",), rho=0.6)
    assert sorted(first_available([b, a], [o1, o2], CTX)) == [("B", "O1")]
    assert sorted(adaptive([b, a], [o1, o2], CTX)) == [("A", "O1"), ("B", "O2")]
    assert sorted(milp_online([b, a], [o1, o2], CTX)) == [("A", "O1"), ("B", "O2")]


def test_declared_scores_of_manual_example():
    b = em("B", sev="low")
    a = em("A", fam="B777_787", sev="critical")
    o1 = op("O1", quals=("A320fam", "B777_787"), fatigue=0.2, rho=0.3)
    o2 = op("O2", quals=("A320fam",), fatigue=0.4, rho=0.6)
    # c(O1) = 0.5*0.3 + 0.3*0.2 + 0.2*0 = 0.21 ; c(O2) = 0.5*0.6 + 0.3*0.4 = 0.42
    v = objective([("A", "O1"), ("B", "O2")], [b, a], [o1, o2], Weights(), 0.0)
    assert v == pytest.approx(0.63)


def test_more_emergencies_than_operators_prefers_critical():
    es = [em("E1", sev="low", t=0), em("E2", sev="critical", t=5), em("E3", sev="medium", t=2)]
    out = adaptive(es, [op("O1")], CTX)
    assert out == [("E2", "O1")]


def test_cardinality_before_cost():
    # O1 is cheap but rated for both; O2 expensive, rated only for E1. Best: cover both.
    es = [em("E1"), em("E2", fam="B737fam")]
    o1 = op("O1", quals=("A320fam", "B737fam"), rho=0.0, fatigue=0.0)
    o2 = op("O2", quals=("A320fam",), rho=1.0, fatigue=1.0)
    assert sorted(adaptive(es, [o1, o2], CTX)) == [("E1", "O2"), ("E2", "O1")]


def test_no_qualified_operator_for_critical():
    es = [em("E1", fam="unknown", sev="critical")]
    assert adaptive(es, [op("O1")], CTX) == []
    assert milp_online(es, [op("O1")], CTX) == []


def test_empty_inputs():
    for f in ALLOCATORS.values():
        assert f([], [op("O1")], CTX) == []
        assert f([em("E1")], [], CTX) == []


def test_operator_qualified_for_many_used_once():
    es = [em("E1"), em("E2"), em("E3")]
    out = adaptive(es, [op("O1"), op("O2")], CTX)
    assert len(out) == 2 and len({o for _, o in out}) == 2


def test_severity_first_order():
    es = [em("E1", sev="low", t=0), em("E2", sev="critical", t=10)]
    assert severity_first(es, [op("O1")], CTX) == [("E2", "O1")]


@pytest.mark.parametrize("seed", range(40))
def test_solvers_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    fams = ["A320fam", "B737fam", "unknown"]
    sevs = ["critical", "high", "medium", "low", "unknown"]
    es = [em(f"E{i}", fam=str(rng.choice(fams)), sev=str(rng.choice(sevs)), t=float(i))
          for i in range(int(rng.integers(1, 6)))]
    ops = [op(f"O{j}", quals=tuple(rng.choice(["A320fam", "B737fam", "generalist"],
                                              size=int(rng.integers(1, 3)), replace=False)),
              fatigue=float(rng.random()), rho=float(rng.random()), workload=float(rng.random() * 100))
           for j in range(int(rng.integers(1, 6)))]
    ctx = AllocContext(Weights(), pool_max_workload=100.0)
    _, best = brute_force(es, ops, ctx)
    for f in (adaptive, milp_online):
        assert objective(f(es, ops, ctx), es, ops, ctx.weights, 100.0) == pytest.approx(best, abs=1e-9)

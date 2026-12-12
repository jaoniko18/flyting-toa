from aviation_toa.eligibility import eligibility_reasons, is_eligible
from helpers import em, op


def test_rated_operator_eligible():
    assert is_eligible(em("E1"), op("O1"))


def test_type_mismatch():
    assert eligibility_reasons(em("E1", fam="B737fam"), op("O1")) == ["not_rated_for:B737fam"]


def test_unknown_type_needs_generalist():
    assert not is_eligible(em("E1", fam="unknown"), op("O1"))
    assert is_eligible(em("E1", fam="unknown"), op("O2", quals=("A320fam", "generalist")))


def test_busy_operator_not_eligible():
    o = op("O1")
    o.assigned_emergency_id = "E9"
    assert "operator_busy" in eligibility_reasons(em("E1"), o)

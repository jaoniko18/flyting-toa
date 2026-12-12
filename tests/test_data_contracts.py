import pytest

from aviation_toa.models import EmergencyRequest, ValidationError, VirtualOperator


def test_bad_severity_rejected():
    with pytest.raises(ValidationError):
        EmergencyRequest("E1", "F1", 0.0, "A320fam", "deadly", 120.0, 60.0)


def test_negative_time_rejected():
    with pytest.raises(ValidationError):
        EmergencyRequest("E1", "F1", -1.0, "A320fam", "low", 120.0, 60.0)


def test_operator_fatigue_range():
    with pytest.raises(ValidationError):
        VirtualOperator("O1", frozenset({"A320fam"}), "captain", 1.5, 30.0, 0.3)


def test_operator_needs_rating():
    with pytest.raises(ValidationError):
        VirtualOperator("O1", frozenset(), "captain", 0.5, 30.0, 0.3)

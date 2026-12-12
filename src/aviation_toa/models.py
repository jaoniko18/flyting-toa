"""Typed domain objects with explicit validators (decision D1: dataclasses, no Pydantic).

Units: all times are simulated seconds since scenario start (UTC anchor kept in the run
record). Provenance labels: "synthetic", "observed", "derived", "model".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

SEVERITIES = ("critical", "high", "medium", "low", "unknown")
# D3: severity weight used in the unassigned penalty q[i].
SEVERITY_WEIGHT = {"critical": 4, "high": 3, "medium": 2, "low": 1, "unknown": 2}
# D9: response deadlines per severity, seconds [synthetic].
DEADLINE_S = {"critical": 120.0, "high": 300.0, "medium": 600.0, "low": 1200.0, "unknown": 600.0}

STATES = ("waiting", "assigned", "in_progress", "completed", "expired")
UNKNOWN_FAMILY = "unknown"
GENERALIST = "generalist"
PROVENANCE = ("synthetic", "observed", "derived", "model")


class ValidationError(ValueError):
    pass


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValidationError(msg)


@dataclass
class EmergencyRequest:
    emergency_id: str
    flight_id: str
    event_time_s: float
    aircraft_family: str
    severity_level: str
    response_deadline_s: float
    assistance_duration_s: float
    severity_source: str = "synthetic"
    provenance: str = "synthetic"
    state: str = "waiting"
    expires_at_s: Optional[float] = None

    def __post_init__(self) -> None:
        _check(bool(self.emergency_id), "emergency_id empty")
        _check(self.event_time_s >= 0, f"{self.emergency_id}: negative event time")
        _check(self.severity_level in SEVERITIES, f"{self.emergency_id}: bad severity {self.severity_level}")
        _check(self.response_deadline_s > 0, f"{self.emergency_id}: deadline must be > 0")
        _check(self.assistance_duration_s > 0, f"{self.emergency_id}: duration must be > 0")
        _check(self.severity_source in PROVENANCE, f"{self.emergency_id}: bad severity_source")
        _check(self.provenance in PROVENANCE, f"{self.emergency_id}: bad provenance")
        _check(self.state in STATES, f"{self.emergency_id}: bad state")
        _check(bool(self.aircraft_family), f"{self.emergency_id}: empty aircraft_family (use 'unknown')")

    @property
    def severity_weight(self) -> int:
        return SEVERITY_WEIGHT[self.severity_level]


@dataclass
class VirtualOperator:
    """A simulated remote-assistance operator. Ratings and fatigue are synthetic (D7, D8).

    base_latency_s : the operator's true (hidden) baseline latency [synthetic].
    rho            : TOA personal parameter = normalised expected latency in [0, 1] (D8);
                     this is what allocators see, never base_latency_s directly.
    """

    operator_id: str
    qualifications: frozenset
    role: str
    fatigue_score: float
    base_latency_s: float
    rho: float
    rho_prior: float = 0.0
    workload_s: float = 0.0
    busy_until_s: Optional[float] = None
    assigned_emergency_id: Optional[str] = None
    n_assignments: int = 0
    history: list = field(default_factory=list)
    provenance: dict = field(default_factory=lambda: {
        "qualifications": "synthetic", "fatigue_score": "synthetic", "base_latency_s": "synthetic"})

    def __post_init__(self) -> None:
        _check(bool(self.operator_id), "operator_id empty")
        _check(self.role in ("captain", "first_officer"), f"{self.operator_id}: bad role")
        _check(0.0 <= self.fatigue_score <= 1.0, f"{self.operator_id}: fatigue must be in [0,1]")
        _check(self.base_latency_s > 0, f"{self.operator_id}: base latency must be > 0")
        _check(0.0 <= self.rho <= 1.0, f"{self.operator_id}: rho must be in [0,1]")
        _check(len(self.qualifications) > 0, f"{self.operator_id}: needs at least one rating")
        self.qualifications = frozenset(self.qualifications)
        if not self.rho_prior:
            self.rho_prior = self.rho

    @property
    def busy(self) -> bool:
        return self.assigned_emergency_id is not None


@dataclass(frozen=True)
class AssignmentDecision:
    emergency_id: str
    operator_id: str
    decision_time_s: float
    pair_cost: float
    algorithm_name: str
    run_id: str
    feature_breakdown: tuple = ()

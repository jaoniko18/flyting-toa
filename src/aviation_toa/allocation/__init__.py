"""Allocation methods. Every allocator has the signature

    allocate(waiting, free_ops, ctx) -> list[(emergency_id, operator_id)]

and receives exactly the same information (no hindsight)."""
from .adaptive import adaptive, adaptive_no_fatigue
from .baselines import first_available, fifo_fastest, severity_first
from .milp import milp_online

ALLOCATORS = {
    "adaptive": adaptive,
    "adaptive_no_fatigue": adaptive_no_fatigue,
    "milp": milp_online,
    "first_available": first_available,
    "fifo_fastest": fifo_fastest,
    "severity_first": severity_first,
}

"""PairGap: a certificate, computed before deployment from rollouts at a saved state, that bounds the task success
lost by executing a received prefix in place of any option the controller could wait for."""

from .clopper_pearson import clopper_pearson_lower, clopper_pearson_upper
from .decision_graph import DecisionGraph, RegretCertificate
from .fresh_paired import (
    EdgeEvidence,
    FreshPair,
    FreshPairedResult,
    RolloutOutcome,
    collect_fresh_pairs,
    empirical_bernstein_radius,
)
from .planned_betting import PlannedBetting

__all__ = [
    "DecisionGraph",
    "EdgeEvidence",
    "FreshPair",
    "FreshPairedResult",
    "PlannedBetting",
    "RegretCertificate",
    "RolloutOutcome",
    "clopper_pearson_lower",
    "clopper_pearson_upper",
    "collect_fresh_pairs",
    "empirical_bernstein_radius",
]

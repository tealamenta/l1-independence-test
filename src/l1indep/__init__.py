"""L1-norm test of independence (Berrahou, Bouzebda and Douge, 2025)."""

from l1indep.bandwidth import BandwidthSelection, select_bandwidths_loo
from l1indep.combinatorial import (
    CombinatorialSelection,
    select_bandwidths_combinatorial,
)
from l1indep.core import (
    L1Components,
    L1TestResult,
    l1_components,
    l1_independence_test,
    rule_bandwidths,
)
from l1indep.variance import phi, sigma_squared_uniform

__all__ = [
    "BandwidthSelection",
    "CombinatorialSelection",
    "L1Components",
    "L1TestResult",
    "l1_components",
    "l1_independence_test",
    "phi",
    "rule_bandwidths",
    "select_bandwidths_combinatorial",
    "select_bandwidths_loo",
    "sigma_squared_uniform",
]

__version__ = "0.1.0"

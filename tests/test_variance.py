import math

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from l1indep.variance import phi, sigma_squared_uniform


def test_phi_endpoints():
    assert phi(0.0) == pytest.approx(0.0, abs=1e-15)
    # Cov(|Z|, |Z|) = Var|Z| = 1 - 2 / pi.
    assert phi(1.0) == pytest.approx(1.0 - 2.0 / math.pi, rel=1e-12)


@pytest.mark.parametrize("rho", [0.2, 0.5, 0.9])
def test_phi_matches_monte_carlo_covariance(rho):
    rng = np.random.default_rng(0)
    z1, z2 = rng.standard_normal((2, 2_000_000))
    a = np.abs(math.sqrt(1.0 - rho**2) * z1 + rho * z2)
    b = np.abs(z2)
    empirical = np.cov(a, b)[0, 1]
    assert phi(rho) == pytest.approx(empirical, abs=2e-3)


def test_sigma_squared_closed_form_in_dimension_one():
    # 2 * int_0^1 phi(v) dv = 3/2 - 4/pi.
    assert sigma_squared_uniform(1) == pytest.approx(
        1.5 - 4.0 / math.pi, rel=1e-9
    )


@pytest.mark.parametrize("d", [2, 3])
def test_sigma_squared_matches_tensor_quadrature(d):
    # Direct quadrature of int_{[-1, 1]^d} phi(prod_k (1 - |t_k|)) dt.
    nodes, weights = leggauss(60)
    v = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    grids = np.meshgrid(*([v] * d), indexing="ij")
    wgrid = np.ones_like(grids[0])
    for g in np.meshgrid(*([w] * d), indexing="ij"):
        wgrid = wgrid * g
    prod = np.ones_like(grids[0])
    for g in grids:
        prod = prod * g
    direct = 2.0**d * np.sum(wgrid * phi(prod))
    assert sigma_squared_uniform(d) == pytest.approx(direct, rel=1e-6)


@pytest.mark.parametrize("bad", [0, -1, 1.5])
def test_sigma_squared_rejects_bad_dimension(bad):
    with pytest.raises(ValueError):
        sigma_squared_uniform(bad)

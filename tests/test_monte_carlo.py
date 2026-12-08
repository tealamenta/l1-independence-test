import numpy as np
import pytest

from l1indep import l1_components, l1_independence_test, rule_bandwidths
from l1indep.core import _a_n_from_counts, _validate
from l1indep.models import (
    multiplicative_noise,
    pairwise_independent_triple,
    radial_noise_vector,
)


def _normal(n, d, seed):
    return np.random.default_rng(seed).standard_normal((n, d))


@pytest.mark.parametrize(
    "x, dims",
    [
        (multiplicative_noise(70, 0), (1, 1)),
        (_normal(50, 3, 1), (2, 1)),
        (pairwise_independent_triple(50, 2), (1, 1, 1)),
    ],
)
def test_monte_carlo_agrees_with_the_exact_integration(x, dims):
    h = rule_bandwidths(x, 2.0)
    exact = l1_components(x, dims, h)
    sampled = l1_components(
        x, dims, h, integration="monte_carlo", n_draws=2000, random_state=0
    )
    assert exact.mc_standard_error is None
    assert sampled.a_n == pytest.approx(exact.a_n, rel=1e-12)
    error = sampled.mc_standard_error
    assert 0.0 < error < 0.1
    assert abs(sampled.statistic - exact.statistic) < 4.0 * error


def test_centring_term_by_sampling_agrees_with_the_finite_sum():
    x, blocks = _validate(_normal(60, 3, 3), (1, 1, 1))
    h = rule_bandwidths(x, 2.0)
    rng = np.random.default_rng(0)
    exact, zero = _a_n_from_counts(x, blocks, h, 10**7, rng)
    sampled, error = _a_n_from_counts(x, blocks, h, 10**7, rng, max_terms=1)
    assert zero == 0.0
    assert 0.0 < error < 1e-3
    assert abs(sampled - exact) < 5.0 * error


def test_auto_switches_to_monte_carlo_when_the_grid_is_too_large():
    x = _normal(40, 2, 4)
    small = l1_components(x, (1, 1), integration="auto")
    large = l1_components(
        x, (1, 1), integration="auto", max_cells=100, random_state=0
    )
    assert small.mc_standard_error is None
    assert large.mc_standard_error is not None
    with pytest.raises(MemoryError):
        l1_components(x, (1, 1), max_cells=100)
    with pytest.raises(ValueError):
        l1_components(x, (1, 1), integration="quadrature")


def test_monte_carlo_handles_four_coordinates_and_is_reproducible():
    x = radial_noise_vector(60, 5, d=2)
    assert x.shape == (60, 4)
    assert abs(np.corrcoef(x.T)[0, 2]) < 0.4
    kwargs = {
        "bandwidths": rule_bandwidths(x, 2.0),
        "method": "permutation",
        "n_permutations": 19,
        "integration": "monte_carlo",
        "n_draws": 100,
    }
    first = l1_independence_test(x, (2, 2), random_state=1, **kwargs)
    again = l1_independence_test(x, (2, 2), random_state=1, **kwargs)
    assert first.p_value == again.p_value
    assert first.statistic == again.statistic
    assert np.all(np.isfinite(first.permutation_statistics))
    assert 0.0 < first.p_value <= 1.0

import numpy as np
import pytest
from scipy import stats

from l1indep import select_bandwidths_loo
from l1indep.competitors import (
    _distances,
    _equiprobable_cells,
    _hhg_statistic,
    _l1_partition_statistic,
    dcov_test,
    hhg_test,
    hsic_test,
    l1_partition_test,
)
from l1indep.models import (
    circle,
    diamond,
    disk_mixture,
    four_clouds,
    heteroscedastic,
    independent_normal,
    independent_uniform,
    independent_version,
    multiplicative_noise,
    pairwise_independent_triple,
    parabola,
    radial_noise,
    sinusoidal,
    two_parabolas,
    w_shape,
)

HELLER = [four_clouds, two_parabolas, w_shape, parabola, diamond, circle]


@pytest.mark.parametrize(
    "sampler",
    [
        lambda n, s: independent_normal(n, s),
        lambda n, s: multiplicative_noise(n, s),
        lambda n, s: sinusoidal(n, 2, s),
        lambda n, s: disk_mixture(n, 0.5, s),
        lambda n, s: heteroscedastic(n, 1.0, s),
        lambda n, s: independent_uniform(n, s),
        *HELLER,
        lambda n, s: independent_version(circle, n, s),
    ],
)
def test_models_shape_and_reproducibility(sampler):
    a = sampler(40, 1)
    b = sampler(40, 1)
    assert a.shape == (40, 2)
    np.testing.assert_array_equal(a, b)


def test_sinusoidal_support_and_uniform_marginals():
    x = sinusoidal(4000, 3, 2)
    assert np.all(np.abs(x) <= np.pi)
    for k in range(2):
        u = (x[:, k] + np.pi) / (2 * np.pi)
        assert stats.kstest(u, "uniform").pvalue > 0.01


@pytest.mark.parametrize("theta", [0.0, 0.5, 1.0])
def test_disk_mixture_mass_inside_disk(theta):
    x = disk_mixture(20000, theta, 3)
    inside = np.mean(x[:, 0] ** 2 + x[:, 1] ** 2 <= 2.0 / np.pi)
    assert inside == pytest.approx((1.0 - theta) / 2.0, abs=0.01)
    assert np.all(np.abs(x) <= 1.0)


def test_invalid_model_parameters():
    with pytest.raises(ValueError):
        sinusoidal(10, 0)
    with pytest.raises(ValueError):
        disk_mixture(10, 1.5)
    with pytest.raises(ValueError):
        heteroscedastic(10, -1.0)


def test_heller_examples_follow_their_definition():
    n = 2000
    x = four_clouds(n, 0)
    assert np.all(np.abs(np.abs(x) - 1.0) < 2.0)
    assert abs(np.mean(np.sign(x[:, 0]) * np.sign(x[:, 1]))) < 0.1
    x = two_parabolas(n, 0)
    assert np.all(np.abs(x[:, 1]) >= x[:, 0] ** 2)
    assert np.all(np.abs(x[:, 1]) <= x[:, 0] ** 2 + 0.5)
    x = parabola(n, 0)
    assert np.all(2 * x[:, 1] - x[:, 0] ** 2 >= 0)
    assert np.all(2 * x[:, 1] - x[:, 0] ** 2 <= 1)
    x = w_shape(n, 0)
    assert np.all((x[:, 1] >= 0) & (x[:, 1] <= 1.0 + 4 / 500))
    x = diamond(n, 0)
    assert np.all(np.abs(x[:, 0]) + np.abs(x[:, 1]) <= np.sqrt(2) + 1e-12)
    x = circle(n, 0)
    radius = np.hypot(x[:, 0], x[:, 1])
    assert abs(radius.mean() - 1.0) < 0.05


def test_heller_latent_variable_is_random_unless_grid_is_asked():
    for sampler in (two_parabolas, parabola):
        on_grid = sampler(11, 0, grid=True)
        np.testing.assert_allclose(on_grid[:, 0], np.linspace(-1, 1, 11))
        random = sampler(11, 0)
        assert np.all(np.abs(random[:, 0]) <= 1.0)
        assert not np.allclose(np.sort(random[:, 0]), on_grid[:, 0])


def test_independent_version_keeps_marginals_and_breaks_dependence():
    dep = circle(400, 1)
    ind = independent_version(circle, 400, 1)
    assert stats.ks_2samp(dep[:, 1], ind[:, 1]).pvalue > 0.01
    assert hsic_test(dep[:, :1], dep[:, 1:], random_state=0) < 0.05
    assert hsic_test(ind[:, :1], ind[:, 1:], random_state=0) > 0.01


def test_models_with_three_coordinates():
    x = pairwise_independent_triple(500, 2)
    assert x.shape == (500, 3)
    assert np.all(x[:, 0] * x[:, 1] * x[:, 2] > 0)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        assert abs(np.corrcoef(x[:, i], x[:, j])[0, 1]) < 0.15
    y = radial_noise(500, 3)
    assert y.shape == (500, 3)
    assert independent_normal(10, 0, d=3).shape == (10, 3)


def _hhg_brute_force(dx, dy):
    n = len(dx)
    total = 0.0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ks = [k for k in range(n) if k not in (i, j)]
            bx = dx[i, ks] <= dx[i, j]
            by = dy[i, ks] <= dy[i, j]
            a11, a12 = np.sum(bx & by), np.sum(bx & ~by)
            a21, a22 = np.sum(~bx & by), np.sum(~bx & ~by)
            den = (a11 + a12) * (a21 + a22) * (a11 + a21) * (a12 + a22)
            if den > 0:
                total += (n - 2) * (a12 * a21 - a11 * a22) ** 2 / den
    return total


@pytest.mark.parametrize("round_y", [False, True])
def test_hhg_statistic_matches_definition(round_y):
    # parabola has ties in the distances of X (even grid); rounding Y
    # adds ties in the distances of Y.
    z = parabola(21, 2)
    if round_y:
        z[:, 1] = np.round(z[:, 1], 1)
    dx, dy = _distances(z[:, 0]), _distances(z[:, 1])
    assert _hhg_statistic()(dx, dy) == pytest.approx(
        _hhg_brute_force(dx, dy), rel=1e-10
    )


def test_competitors_detect_dependence_and_accept_independence():
    dep = multiplicative_noise(150, 4)
    ind = independent_normal(150, 5)
    for test in (dcov_test, hsic_test, hhg_test):
        assert test(dep[:, :1], dep[:, 1:], random_state=0) < 0.05
        assert test(ind[:, :1], ind[:, 1:], random_state=0) > 0.01


def test_loo_bandwidth_selection_returns_grid_value():
    x = multiplicative_noise(60, 6)
    grid = [1.0, 1.5, 2.0]
    sel = select_bandwidths_loo(x, (1, 1), grid)
    assert sel.c in grid
    assert sel.bandwidths.shape == (2,)
    assert np.all(sel.bandwidths > 0)


def test_loo_per_coordinate_improves_the_criterion():
    x = multiplicative_noise(80, 8)
    common = select_bandwidths_loo(x, (1, 1))
    free = select_bandwidths_loo(x, (1, 1), per_coordinate=True)
    assert np.all(common.constants == common.c)
    assert free.value >= common.value
    assert free.constants.shape == (2,)
    assert set(free.constants) <= set(free.grid)


def test_loo_bandwidth_selection_infeasible_grid():
    x = independent_normal(30, 7)
    with pytest.raises(ValueError):
        select_bandwidths_loo(x, (1, 1), [0.01], min_count=10)


def test_equiprobable_cells_are_balanced():
    z = np.random.default_rng(0).standard_normal((400, 2))
    index, m = _equiprobable_cells(z, 4)
    assert m == 16
    assert index.min() >= 0 and index.max() < 16
    one_dim, m1 = _equiprobable_cells(z[:, 0], 4)
    assert m1 == 4
    np.testing.assert_array_equal(np.bincount(one_dim), [100] * 4)


def test_l1_partition_statistic_matches_definition():
    rng = np.random.default_rng(1)
    ix, iy = rng.integers(0, 3, 60), rng.integers(0, 4, 60)
    expected = 0.0
    for a in range(3):
        for b in range(4):
            joint = np.mean((ix == a) & (iy == b))
            expected += abs(joint - np.mean(ix == a) * np.mean(iy == b))
    assert _l1_partition_statistic(ix, iy, 3, 4) == pytest.approx(expected)
    # L1 distance between two probability vectors: between 0 and 2.
    assert 0.0 <= expected <= 2.0
    assert _l1_partition_statistic(ix, ix, 3, 3) > 0.5


def test_l1_partition_test_level_and_power():
    rng = np.random.default_rng(2)
    null = [
        l1_partition_test(z[:, :1], z[:, 1:])
        for z in (independent_normal(200, rng) for _ in range(300))
    ]
    # Corollary 4 uses an upper bound of the centring: conservative.
    assert np.mean(np.array(null) <= 0.05) <= 0.05
    dep = multiplicative_noise(200, 3)
    ind = independent_normal(200, 4)
    for method in ("asymptotic", "permutation"):
        kwargs = {"method": method, "random_state": 0}
        assert l1_partition_test(dep[:, :1], dep[:, 1:], **kwargs) < 0.05
        assert l1_partition_test(ind[:, :1], ind[:, 1:], **kwargs) > 0.01
    with pytest.raises(ValueError):
        l1_partition_test(dep[:, :1], dep[:, 1:], method="bootstrap")
    with pytest.raises(ValueError):
        l1_partition_test(dep[:, :1], dep[:, 1:], n_bins=1)


def test_gaussian_correlation_has_the_requested_correlation():
    from l1indep.models import gaussian_correlation

    x = gaussian_correlation(20000, 0.6, 0)
    assert x.shape == (20000, 2)
    assert abs(np.corrcoef(x.T)[0, 1] - 0.6) < 0.02
    assert abs(x[:, 1].std() - 1.0) < 0.02
    with pytest.raises(ValueError):
        gaussian_correlation(10, 1.0, 0)


def test_four_clouds_shared_noise_is_dependent_inside_each_cloud():
    from l1indep.models import four_clouds

    x = four_clouds(4000, 0, shared_noise=True)
    gap = x[:, 0] - x[:, 1]
    assert np.allclose(gap, np.round(gap / 2.0) * 2.0)
    assert abs(np.corrcoef(x.T)[0, 1] - 0.1) < 0.05
    y = four_clouds(4000, 0)
    gap = y[:, 0] - y[:, 1]
    assert not np.allclose(gap, np.round(gap / 2.0) * 2.0)
    assert abs(np.corrcoef(y.T)[0, 1]) < 0.05

import itertools
import math

import numpy as np
import pytest

from l1indep import (
    l1_components,
    l1_independence_test,
    rule_bandwidths,
)
from l1indep.core import MEAN_ABS_NORMAL, _cells, _counts, _outer
from l1indep.models import (
    independent_normal,
    independent_uniform,
    multiplicative_noise,
)


def _kernel(u):
    """Uniform kernel K(u) = 1{|u| <= 1/2}, product over the last axis."""
    return np.all(np.abs(u) <= 0.5, axis=-1).astype(float)


def _pointwise(x, dims, h, point):
    """Estimators of the paper evaluated at one point, from their formulas.

    Direct transcription of Sections 2-3 (no partition trick).
    """
    n = x.shape[0]
    bounds = np.cumsum([0, *dims])
    blocks = [slice(bounds[i], bounds[i + 1]) for i in range(len(dims))]
    joint = np.mean(_kernel((point - x) / h)) / np.prod(h)
    f_l, v_l, g_l = [], [], []
    for b in blocks:
        k = _kernel((point[b] - x[:, b]) / h[b])
        hb = np.prod(h[b])
        f_l.append(k.sum() / (n * hb))
        v_l.append(np.sum(k**2) / (n * hb**2))
        pair = np.outer(k, k)
        np.fill_diagonal(pair, 0.0)
        g_l.append(pair.sum() / (n * (n - 1) * hb**2))
    p = len(blocks)
    l_hat = np.prod(v_l) + (p - 1) * np.prod(g_l)
    for idx in range(p):
        l_hat -= np.prod([v_l[j] if j == idx else g_l[j] for j in range(p)])
    return joint, np.prod(f_l), l_hat


@pytest.fixture
def sample():
    return independent_normal(25, random_state=3)


def test_estimators_integrate_to_one(sample):
    h = rule_bandwidths(sample)
    geometry = [_cells(sample[:, k], h[k]) for k in range(2)]
    widths = [w for w, _ in geometry]
    spans = [a for _, a in geometry]
    sizes = [len(w) for w in widths]
    n = sample.shape[0]
    joint = _counts(spans, sizes) / (n * np.prod(h))
    f1 = _counts(spans[:1], sizes[:1]) / (n * h[0])
    f2 = _counts(spans[1:], sizes[1:]) / (n * h[1])
    vol = _outer(widths)
    assert np.sum(joint * vol) == pytest.approx(1.0, rel=1e-12)
    assert np.sum(_outer([f1, f2]) * vol) == pytest.approx(1.0, rel=1e-12)
    assert np.sum(f1 * widths[0]) == pytest.approx(1.0, rel=1e-12)


def test_exact_integrals_match_brute_force_grid(sample):
    # V_n and a_n by a fine midpoint rule on the definitions of the paper.
    h = rule_bandwidths(sample)
    comp = l1_components(sample, (1, 1), h)
    lo = sample.min(axis=0) - h / 2
    hi = sample.max(axis=0) + h / 2
    m = 500
    gx = lo[0] + (np.arange(m) + 0.5) * (hi[0] - lo[0]) / m
    gy = lo[1] + (np.arange(m) + 0.5) * (hi[1] - lo[1]) / m
    cell = (hi[0] - lo[0]) * (hi[1] - lo[1]) / m**2
    v_n = a_n = 0.0
    for xv in gx:
        for yv in gy[::1]:
            joint, prod, l_hat = _pointwise(
                sample, (1, 1), h, np.array([xv, yv])
            )
            v_n += abs(joint - prod) * cell
            a_n += math.sqrt(max(l_hat, 0.0)) * cell
    a_n *= MEAN_ABS_NORMAL
    assert comp.v_n == pytest.approx(v_n, rel=1e-2)
    assert comp.a_n == pytest.approx(a_n, rel=1e-2)


@pytest.mark.parametrize("dims", [(1, 1, 1), (2, 1), (1, 2)])
def test_exact_integrals_with_three_coordinates(dims):
    # The estimators are constant on every cell, so evaluating the
    # formulas of the paper at the cell centres gives V_n and a_n exactly.
    # Covers p = 3 (term (p - 1) prod g) and blocks of dimension 2.
    x = np.random.default_rng(11).standard_normal((7, 3))
    h = rule_bandwidths(x, 2.0)
    comp = l1_components(x, dims, h)
    axes = []
    for k in range(3):
        edges = np.unique(
            np.concatenate([x[:, k] - h[k] / 2, x[:, k] + h[k] / 2])
        )
        axes.append((0.5 * (edges[:-1] + edges[1:]), np.diff(edges)))
    v_n = a_n = 0.0
    for cell in itertools.product(*(range(len(m)) for m, _ in axes)):
        point = np.array([axes[k][0][c] for k, c in enumerate(cell)])
        volume = math.prod(axes[k][1][c] for k, c in enumerate(cell))
        joint, prod, l_hat = _pointwise(x, dims, h, point)
        v_n += abs(joint - prod) * volume
        a_n += math.sqrt(max(l_hat, 0.0)) * volume
    a_n *= MEAN_ABS_NORMAL
    assert comp.v_n == pytest.approx(v_n, rel=1e-10)
    assert comp.a_n == pytest.approx(a_n, rel=1e-10)


def test_counts_match_direct_count(sample):
    h = rule_bandwidths(sample)
    geometry = [_cells(sample[:, k], h[k]) for k in range(2)]
    spans = [a for _, a in geometry]
    sizes = [len(w) for w, _ in geometry]
    counts = _counts(spans, sizes)
    inside = [
        (np.arange(m)[:, None] >= s[:, 0]) & (np.arange(m)[:, None] < s[:, 1])
        for s, m in zip(spans, sizes, strict=True)
    ]
    direct = inside[0].astype(float) @ inside[1].astype(float).T
    np.testing.assert_array_equal(counts, direct)


def test_statistic_definition(sample):
    comp = l1_components(sample, (1, 1))
    expected = (math.sqrt(comp.n) * comp.v_n - comp.a_n) / comp.sigma
    assert comp.statistic == pytest.approx(expected, rel=1e-12)


def test_v_n_lies_in_zero_two(sample):
    comp = l1_components(sample, (1, 1))
    assert 0.0 <= comp.v_n <= 2.0


def test_invariance_to_joint_row_order(sample):
    perm = np.random.default_rng(0).permutation(sample.shape[0])
    a = l1_components(sample, (1, 1)).statistic
    b = l1_components(sample[perm], (1, 1)).statistic
    assert a == pytest.approx(b, rel=1e-12)


def test_invariance_to_affine_maps_of_each_coordinate(sample):
    moved = sample * np.array([3.0, 0.2]) + np.array([-5.0, 10.0])
    a = l1_components(sample, (1, 1)).statistic
    b = l1_components(moved, (1, 1)).statistic
    assert a == pytest.approx(b, rel=1e-9)


def test_multivariate_blocks_run():
    x = np.random.default_rng(1).standard_normal((30, 3))
    result = l1_independence_test(x, (2, 1))
    assert np.isfinite(result.statistic)
    assert 0.0 <= result.p_value <= 1.0


def test_strong_dependence_is_detected():
    rng = np.random.default_rng(5)
    z = rng.standard_normal(100)
    x = np.column_stack([z, z + 0.1 * rng.standard_normal(100)])
    assert l1_independence_test(x, (1, 1)).p_value < 1e-3


def test_multiplicative_noise_is_detected():
    x = multiplicative_noise(200, random_state=6)
    assert l1_independence_test(x, (1, 1)).reject


def test_permutation_p_value_is_valid_and_reproducible(sample):
    r1 = l1_independence_test(
        sample,
        (1, 1),
        method="permutation",
        n_permutations=49,
        random_state=7,
    )
    r2 = l1_independence_test(
        sample,
        (1, 1),
        method="permutation",
        n_permutations=49,
        random_state=7,
    )
    assert r1.p_value == r2.p_value
    assert 1.0 / 50.0 <= r1.p_value <= 1.0
    assert r1.permutation_statistics.shape == (49,)


@pytest.mark.parametrize("dims", [(1, 1), (2, 1), (1, 1, 1)])
def test_permutation_statistics_match_recomputation(dims):
    # The permutation loop reuses the marginal quantities; it must give
    # the statistic of the explicitly permuted sample.
    d = sum(dims)
    x = np.random.default_rng(12).standard_normal((20, d))
    result = l1_independence_test(
        x, dims, method="permutation", n_permutations=4, random_state=3
    )
    h = result.components.bandwidths
    bounds = np.cumsum([0, *dims])
    rng = np.random.default_rng(3)
    expected = []
    for _ in range(4):
        y = x.copy()
        for i in range(1, len(dims)):
            cols = slice(bounds[i], bounds[i + 1])
            y[:, cols] = x[rng.permutation(20)][:, cols]
        expected.append(l1_components(y, dims, h).statistic)
    np.testing.assert_allclose(
        result.permutation_statistics, expected, rtol=1e-10
    )


def test_asymptotic_calibration_on_uniform_data():
    # Theorem 3.2 on a density bounded away from zero: T_n is close to
    # N(0, 1) and the level close to 5 % already for n = 200.
    rng = np.random.default_rng(13)
    stats_ = np.array(
        [
            l1_components(independent_uniform(200, rng), (1, 1)).statistic
            for _ in range(300)
        ]
    )
    assert abs(stats_.mean()) < 0.25
    assert 0.8 < stats_.std(ddof=1) < 1.15
    assert 0.01 < np.mean(stats_ > 1.6449) < 0.10


def test_permutation_size_under_null():
    rng = np.random.default_rng(8)
    rejections = [
        l1_independence_test(
            independent_normal(30, rng),
            (1, 1),
            method="permutation",
            n_permutations=39,
            random_state=rng,
        ).reject
        for _ in range(150)
    ]
    # Exact level 0.05: a rate above 0.12 has probability < 0.1 %.
    assert np.mean(rejections) < 0.12


@pytest.mark.parametrize(
    ("x", "dims"),
    [
        (np.zeros((10, 2)), (1, 1)),
        (np.ones(10), (1,)),
        (np.random.default_rng(0).normal(size=(10, 2)), (1, 2)),
        (np.random.default_rng(0).normal(size=(2, 2)), (1, 1)),
    ],
)
def test_invalid_inputs_raise(x, dims):
    with pytest.raises(ValueError):
        l1_independence_test(x, dims)


def test_invalid_method_raises(sample):
    with pytest.raises(ValueError):
        l1_independence_test(sample, (1, 1), method="bootstrap")


def test_memory_guard(sample):
    with pytest.raises(MemoryError):
        l1_components(sample, (1, 1), max_cells=10)

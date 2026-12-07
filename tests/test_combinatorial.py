import numpy as np
import pytest

from l1indep import rule_bandwidths, select_bandwidths_combinatorial
from l1indep.combinatorial import (
    DEFAULT_GRID,
    _counts_on_grid,
    _density_at,
)


def _normal(n, seed, d=2):
    return np.random.default_rng(seed).standard_normal((n, d))


def test_grid_estimates_are_densities_and_match_pointwise_values():
    train = _normal(30, 0)
    candidates = np.array([rule_bandwidths(train, c) for c in (0.5, 1, 2)])
    counts, volume = _counts_on_grid(train, candidates)
    values = counts / (30 * np.prod(candidates, axis=1))[:, None]
    assert np.allclose((values * volume).sum(axis=1), 1.0)
    # A point drawn inside a cell must see the value stored for that cell.
    edges = [
        np.unique(
            np.concatenate(
                [
                    train[:, k] + s * h / 2
                    for h in candidates[:, k]
                    for s in (-1, 1)
                ]
            )
        )
        for k in range(2)
    ]
    rng = np.random.default_rng(1)
    cells = [rng.integers(0, len(e) - 1, size=200) for e in edges]
    points = np.column_stack(
        [(e[c] + e[c + 1]) / 2 for e, c in zip(edges, cells, strict=True)]
    )
    flat = cells[0] * (len(edges[1]) - 1) + cells[1]
    for j, h in enumerate(candidates):
        assert np.allclose(values[j, flat], _density_at(points, train, h))


def test_selection_returns_a_candidate_of_the_grid():
    x = _normal(60, 2)
    out = select_bandwidths_combinatorial(x)
    assert out.c in DEFAULT_GRID
    assert out.exact and out.n_holdout == 30
    assert out.criterion.shape == (len(DEFAULT_GRID),)
    assert (
        out.criterion.min() == out.criterion[list(DEFAULT_GRID).index(out.c)]
    )
    assert np.allclose(out.bandwidths, rule_bandwidths(x, out.c))


def test_sampling_agrees_with_the_exact_computation():
    x = _normal(60, 3)
    exact = select_bandwidths_combinatorial(x)
    sampled = select_bandwidths_combinatorial(
        x, max_cells=1, n_draws=20000, random_state=0
    )
    assert not sampled.exact
    assert np.max(np.abs(exact.criterion - sampled.criterion)) < 0.03


def test_selection_works_in_three_dimensions_by_sampling():
    out = select_bandwidths_combinatorial(_normal(80, 4, d=3), random_state=0)
    assert not out.exact
    assert out.bandwidths.shape == (3,)


def test_selection_is_invariant_to_rescaling_the_coordinates():
    x = _normal(60, 5)
    a = select_bandwidths_combinatorial(x)
    b = select_bandwidths_combinatorial(x * np.array([10.0, 0.1]) + 3.0)
    assert a.c == b.c
    assert np.allclose(a.criterion, b.criterion)


def test_selection_adapts_to_the_scale_of_the_structure():
    rng = np.random.default_rng(6)
    centres = rng.choice([-1.0, 1.0], size=(80, 2))
    clusters = centres + 0.05 * rng.standard_normal((80, 2))
    smooth = _normal(80, 7)
    narrow = select_bandwidths_combinatorial(clusters).c
    wide = select_bandwidths_combinatorial(smooth).c
    assert narrow < wide


def test_selection_rejects_bad_arguments():
    x = _normal(40, 8)
    with pytest.raises(ValueError):
        select_bandwidths_combinatorial(x, grid=[1.0])
    with pytest.raises(ValueError):
        select_bandwidths_combinatorial(x, holdout_fraction=1.0)
    with pytest.raises(ValueError):
        select_bandwidths_combinatorial(x[:4])
    with pytest.raises(ValueError):
        select_bandwidths_combinatorial(x[:, 0])

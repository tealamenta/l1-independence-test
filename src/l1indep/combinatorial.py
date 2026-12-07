"""Combinatorial bandwidth choice of Devroye and Lugosi (Section 5).

Section 5 of the paper selects the bandwidth vector with the minimum
distance estimate of Devroye and Lugosi (2001, Chapter 10), and Section 6
says it is applied to the *joint* density estimate, each component of the
selected vector being then used for the marginal estimates.

The sample is split into ``n - m`` points, which give the kernel
estimates ``f_theta`` for the candidate bandwidths ``theta``, and ``m``
held-out points, which give the empirical measure ``mu_m``.  The Yatracos
class is made of the sets ``A = {f_a > f_b}`` for every ordered pair of
candidates, and the selected candidate minimises

    ``Delta_theta = sup_A | int_A f_theta - mu_m(A) |``.

With the product uniform kernel every ``f_theta`` is piecewise constant
on the grid formed by the points ``X_ik +/- h_k / 2`` of all candidates,
so the integrals ``int_A f_theta`` are finite sums: they are computed
exactly when that grid is small enough.  Otherwise ``int_A f_theta`` is
the probability of ``A`` under ``f_theta`` and is estimated by sampling
from ``f_theta`` (a data point plus a uniform shift).

The paper does not report the set of candidates nor the size ``m`` of
the held-out sample.  Here the candidates are the bandwidths
``c * s_k * n^(-1/(3d+1))`` for ``c`` in a grid, the estimates use the
first ``n - m`` rows and ``m = n / 2`` by default.  The constant selected
on the ``n - m`` points is then applied at sample size ``n``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from l1indep.core import rule_bandwidths

#: Constants examined by default.
DEFAULT_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)


@dataclass(frozen=True)
class CombinatorialSelection:
    """Result of :func:`select_bandwidths_combinatorial`.

    Attributes
    ----------
    c : float
        Selected constant.
    bandwidths : ndarray
        Selected bandwidths ``c * s_k * n^(-1/(3d+1))`` for the full
        sample.
    grid : ndarray
        Constants examined.
    criterion : ndarray
        ``Delta_theta`` for every constant.
    n_holdout : int
        Size ``m`` of the held-out sample.
    exact : bool
        Whether the integrals were computed exactly (grid) or by sampling.
    """

    c: float
    bandwidths: np.ndarray
    grid: np.ndarray
    criterion: np.ndarray
    n_holdout: int
    exact: bool


def _density_at(
    points: np.ndarray, train: np.ndarray, h: np.ndarray
) -> np.ndarray:
    """Evaluate the product uniform kernel estimate at ``points``."""
    inside = np.ones((points.shape[0], train.shape[0]), dtype=bool)
    for k in range(train.shape[1]):
        gap = np.abs(points[:, k, None] - train[None, :, k])
        inside &= gap <= h[k] / 2.0
    return inside.sum(axis=1) / (train.shape[0] * np.prod(h))


def _counts_on_grid(
    train: np.ndarray, candidates: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the counts of every estimate on the common grid.

    The grid of coordinate ``k`` is formed by the points
    ``X_ik +/- h_k / 2`` of all candidates; each estimate is constant on
    its cells, equal to its count divided by ``n * prod(h)``.  Returns
    the counts, of shape ``(K, cells)``, and the cell volumes.
    """
    n, d = train.shape
    edges, spans = [], []
    for k in range(d):
        lower = train[None, :, k] - candidates[:, None, k] / 2.0
        upper = train[None, :, k] + candidates[:, None, k] / 2.0
        edge = np.unique(np.concatenate([lower.ravel(), upper.ravel()]))
        edges.append(edge)
        spans.append(
            (np.searchsorted(edge, lower), np.searchsorted(edge, upper))
        )
    shape = tuple(len(edge) - 1 for edge in edges)
    volume = np.ones(1)
    for edge in edges:
        volume = np.multiply.outer(volume, np.diff(edge))
    values = np.empty((len(candidates), int(np.prod(shape))), dtype=np.int64)
    for j in range(len(candidates)):
        # Each point adds 1 on a box of cells: +/-1 at the corners of the
        # box, then cumulative sums along every axis.
        counts = np.zeros(tuple(s + 1 for s in shape), dtype=np.int64)
        for corner in itertools.product((0, 1), repeat=d):
            index = tuple(spans[k][corner[k]][j] for k in range(d))
            np.add.at(counts, index, (-1) ** sum(corner))
        for axis in range(d):
            counts = np.cumsum(counts, axis=axis)
        inner = counts[tuple(slice(0, s) for s in shape)]
        values[j] = inner.ravel()
    return values, volume.ravel()


def _merge_cells(
    counts: np.ndarray, volume: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Merge the cells on which all the estimates have the same counts.

    Only the total volume of such cells matters for the integrals, and
    there are far fewer distinct patterns of counts than cells.  The
    pattern of a cell is encoded as one integer, re-labelled whenever it
    would no longer fit in 62 bits, so that only integers are sorted.
    """
    label = np.zeros(counts.shape[1], dtype=np.int64)
    size = 1
    for row in counts:
        base = int(row.max()) + 1
        if size * base >= 2**62:
            _, label = np.unique(label, return_inverse=True)
            size = int(label.max()) + 1
        label = label * base + row
        size *= base
    _, label = np.unique(label, return_inverse=True)
    _, first = np.unique(label, return_index=True)
    return counts[:, first], np.bincount(label, weights=volume)


def select_bandwidths_combinatorial(
    x: np.ndarray,
    grid: Sequence[float] = DEFAULT_GRID,
    *,
    holdout_fraction: float = 0.5,
    max_cells: int = 4_000_000,
    n_draws: int = 4000,
    random_state: int | np.random.Generator | None = None,
) -> CombinatorialSelection:
    """Select the bandwidths by the minimum distance estimate.

    Parameters
    ----------
    x : array of shape (n, d)
        Sample; the joint density of all the coordinates is estimated.
    grid : sequence of float
        Constants ``c`` of the candidates ``c * s_k * n^(-1/(3d+1))``.
    holdout_fraction : float
        Fraction ``m / n`` of the sample (its last rows) held out for the
        empirical measure.
    max_cells : int
        Largest grid for which the integrals are computed exactly.
    n_draws : int
        Number of draws from each estimate when sampling is used.
    random_state : int, Generator or None
        Seed of the draws (unused when the computation is exact).

    Returns
    -------
    CombinatorialSelection
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.all(np.isfinite(x)):
        raise ValueError("x must be a finite 2-D array of shape (n, d).")
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or len(grid) < 2 or np.any(grid <= 0):
        raise ValueError("grid must contain at least two positive values.")
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must lie in (0, 1).")
    n, d = x.shape
    m = int(round(holdout_fraction * n))
    if m < 2 or n - m < 3:
        raise ValueError("The sample is too small to be split.")
    split = n - m
    train, holdout = x[:split], x[split:]
    candidates = np.array([rule_bandwidths(train, c) for c in grid])
    pairs = list(itertools.permutations(range(len(grid)), 2))

    at_holdout = np.array([_density_at(holdout, train, h) for h in candidates])
    empirical = np.array(
        [np.mean(at_holdout[a] > at_holdout[b]) for a, b in pairs]
    )

    n_cells = float(np.prod([2.0 * (n - m) * len(grid)] * d))
    exact = n_cells <= max_cells
    if exact:
        counts, volume = _counts_on_grid(train, candidates)
        counts, volume = _merge_cells(counts, volume)
        scale = (n - m) * np.prod(candidates, axis=1)
        values = counts / scale[:, None]
        mass = values * volume
        integrals = np.empty((len(grid), len(pairs)))
        for index, (a, b) in enumerate(pairs):
            integrals[:, index] = mass @ (values[a] > values[b])
    else:
        rng = np.random.default_rng(random_state)
        integrals = np.empty((len(grid), len(pairs)))
        for j, h in enumerate(candidates):
            centres = train[rng.integers(0, n - m, size=n_draws)]
            draws = centres + (rng.uniform(size=(n_draws, d)) - 0.5) * h
            at_draws = np.array(
                [_density_at(draws, train, g) for g in candidates]
            )
            integrals[j] = [
                np.mean(at_draws[a] > at_draws[b]) for a, b in pairs
            ]
    criterion = np.max(np.abs(integrals - empirical[None, :]), axis=1)
    best = int(np.argmin(criterion))
    return CombinatorialSelection(
        c=float(grid[best]),
        bandwidths=rule_bandwidths(x, float(grid[best])),
        grid=grid,
        criterion=criterion,
        n_holdout=m,
        exact=exact,
    )

"""Appendix: leave-one-out bandwidth choice of the 2021 preprint.

The first versions of the paper (arXiv:2105.02164v1-v2, 2021, Section 3.1)
select the bandwidths by maximising a leave-one-out criterion over
bandwidths of order ``n^(-1/(3d+1))``, under the constraint that each
neighbourhood contains more than a minimal number of points and fewer
than ``n - 1``.  **This criterion is not in the published version**
(Bernoulli, 2025; arXiv v3): there, Section 5, the authors use the
combinatorial method of Devroye and Lugosi (2001), implemented in
:mod:`l1indep.combinatorial`.  This module is kept only to document why
the criterion was dropped: it inflates the level on some models.

The search grid and the constants are not reported in the preprint; here
the bandwidths are ``c_k * s_k * n^(-1/(3d+1))`` and the constants are
searched over a user-supplied grid: either one constant common to all
coordinates (default), or one constant per coordinate
(``per_coordinate=True``, coordinate-wise search).  The criterion
maximises a pointwise version of the test statistic, so it depends on the
joint law and can inflate the level; it is kept separate from the test
itself, for comparison.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from l1indep.core import MEAN_ABS_NORMAL, _validate, rule_bandwidths


@dataclass(frozen=True)
class BandwidthSelection:
    """Result of :func:`select_bandwidths_loo`.

    Attributes
    ----------
    c : float
        Selected common constant (first stage of the search).
    bandwidths : ndarray
        Selected bandwidths ``c_k * s_k * n^(-1/(3d+1))``.
    grid : ndarray
        Constants examined.
    criterion : ndarray
        Criterion value for each common constant (``nan`` if infeasible).
    constants : ndarray
        Selected constant of every coordinate; all equal to ``c`` unless
        ``per_coordinate=True``.
    value : float
        Criterion value at the selected bandwidths.
    """

    c: float
    bandwidths: np.ndarray
    grid: np.ndarray
    criterion: np.ndarray
    constants: np.ndarray
    value: float


def _loo_criterion(
    gaps: list[np.ndarray],
    blocks: list[list[int]],
    h: np.ndarray,
    min_count: int,
    min_fraction: float,
) -> float:
    """Leave-one-out criterion of the 2021 preprint for fixed bandwidths.

    The sum runs over the observations whose leave-one-out neighbourhood
    contains more than ``min_count`` and fewer than ``n - 1`` points in
    every block (the criterion divides by the marginal estimates, so
    isolated points must be excluded).  Returns ``nan`` when fewer than
    ``min_fraction`` of the observations qualify.  ``gaps[k]`` is the
    matrix ``|X_ik - X_jk|``.
    """
    n = gaps[0].shape[0]
    m = n - 1  # size of every leave-one-out sample
    near = [gap <= hk / 2.0 for gap, hk in zip(gaps, h, strict=True)]
    off_diag = ~np.eye(n, dtype=bool)

    joint = np.logical_and.reduce(near) & off_diag
    f_joint = joint.sum(axis=1) / (m * np.prod(h))

    block_counts, f_blocks, v_blocks, g_blocks = [], [], [], []
    for b in blocks:
        cnt = (np.logical_and.reduce([near[k] for k in b]) & off_diag).sum(
            axis=1
        )
        hb = np.prod(h[b])
        block_counts.append(cnt)
        f_blocks.append(cnt / (m * hb))
        v_blocks.append(cnt / (m * hb**2))
        g_blocks.append(cnt * (cnt - 1.0) / (m * (m - 1.0) * hb**2))

    counts = np.array(block_counts)
    keep = np.all((counts > min_count) & (counts < n - 1), axis=0)
    if keep.mean() < min_fraction:
        return float("nan")

    p = len(blocks)
    prod_f = np.prod(f_blocks, axis=0)
    l_hat = np.prod(v_blocks, axis=0) + (p - 1.0) * np.prod(g_blocks, axis=0)
    for idx in range(p):
        l_hat = l_hat - np.prod(
            [v_blocks[j] if j == idx else g_blocks[j] for j in range(p)],
            axis=0,
        )
    terms = (
        math.sqrt(n) * np.abs(f_joint[keep] - prod_f[keep])
        - MEAN_ABS_NORMAL * np.sqrt(np.clip(l_hat[keep], 0.0, None))
    ) / prod_f[keep]
    return float(np.sum(terms))


def select_bandwidths_loo(
    x: np.ndarray,
    dims: Sequence[int],
    grid: Sequence[float] | None = None,
    *,
    per_coordinate: bool = False,
    n_sweeps: int = 2,
    min_count: int = 10,
    min_fraction: float = 0.5,
) -> BandwidthSelection:
    """Choose the bandwidths by the leave-one-out criterion (2021 preprint).

    Parameters
    ----------
    x : array_like of shape (n, d)
        Sample, columns grouped by block.
    dims : sequence of int
        Block dimensions.
    grid : sequence of float, optional
        Candidate constants; defaults to ``0.5, 0.6, ..., 3.0``.
    per_coordinate : bool, default False
        If ``False``, one constant ``c`` is common to all coordinates.
        If ``True``, the search starts from the best common constant and
        then optimises the constant of each coordinate in turn, the
        others being fixed, as the preprint selects one bandwidth per
        coordinate.  The criterion can only increase.
    n_sweeps : int, default 2
        Number of passes over the coordinates when ``per_coordinate``.
    min_count : int, default 10
        Observations whose leave-one-out neighbourhood, in some block,
        contains ``min_count`` points or fewer (or ``n - 1`` or more) are
        left out of the criterion.  The preprint states this constraint for
        every observation, which cannot hold for the extreme points of a
        sample; it is applied point by point here.
    min_fraction : float, default 0.5
        Bandwidths are feasible only if at least this fraction of the
        observations satisfies the neighbourhood constraint.

    Returns
    -------
    BandwidthSelection
        Selected constants and bandwidths.

    Raises
    ------
    ValueError
        If no constant of the grid satisfies the constraint.
    """
    x, blocks = _validate(x, dims)
    d = x.shape[1]
    grid_arr = (
        np.round(np.arange(0.5, 3.0001, 0.1), 10)
        if grid is None
        else np.asarray(grid, dtype=float)
    )
    unit = rule_bandwidths(x, 1.0)
    gaps = [np.abs(x[:, k][:, None] - x[:, k][None, :]) for k in range(d)]

    def criterion(constants: np.ndarray) -> float:
        return _loo_criterion(
            gaps, blocks, constants * unit, min_count, min_fraction
        )

    values = np.array([criterion(np.full(d, c)) for c in grid_arr])
    if np.all(np.isnan(values)):
        raise ValueError(
            "No constant of the grid satisfies the neighbourhood "
            "constraint; enlarge the grid or lower min_count."
        )
    best_index = int(np.nanargmax(values))
    best = float(grid_arr[best_index])
    constants = np.full(d, best)
    value = float(values[best_index])

    if per_coordinate:
        for _ in range(n_sweeps):
            changed = False
            for k in range(d):
                for c in grid_arr:
                    trial = constants.copy()
                    trial[k] = c
                    trial_value = criterion(trial)
                    if trial_value > value:
                        constants, value, changed = trial, trial_value, True
            if not changed:
                break

    return BandwidthSelection(
        c=best,
        bandwidths=constants * unit,
        grid=grid_arr,
        criterion=values,
        constants=constants,
        value=value,
    )

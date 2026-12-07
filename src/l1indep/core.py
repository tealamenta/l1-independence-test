"""L1-distance test of mutual independence between random vectors.

Reference
---------
N.-E. Berrahou, S. Bouzebda and L. Douge (2025). A nonparametric
distribution-free test of independence among continuous random vectors
based on L1-norm. Bernoulli 31(2), 1325-1350.
https://doi.org/10.3150/24-BEJ1772 (arXiv:2105.02164v3).

Section, theorem and remark numbers are those of that final version.

Notation follows the paper.  The sample is ``X_1, ..., X_n`` in ``R^d``,
split into ``p`` blocks ``X^1, ..., X^p`` of dimensions ``d_1, ..., d_p``.
With the product uniform kernel ``K(u) = 1{|u| <= 1/2}`` and one bandwidth
per coordinate, every kernel estimator of the paper is piecewise constant
on the grid formed by the points ``X_ik +/- h_k / 2``.  All integrals
(``V_n`` and the centring term ``a_n``) are therefore computed *exactly*
as finite sums over the cells of that grid; no numerical quadrature is
involved.

Main quantities (Sections 2-3 of the paper):

* ``f_n``      joint kernel density estimator,
* ``f_{n,l}``  kernel density estimator of block ``l``,
* ``V_n = int |f_n - prod_l f_{n,l}|``,
* ``a_n = E|Z| int sqrt(L_hat_n)``, with ``E|Z| = sqrt(2 / pi)`` (3.1),
* ``T_n = (sqrt(n) V_n - a_n) / sigma``, rejected for large values.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from l1indep.variance import sigma_squared_uniform

#: ``E|Z|`` for ``Z ~ N(0, 1)``, used in the centring term ``a_n``.
MEAN_ABS_NORMAL = math.sqrt(2.0 / math.pi)

#: Safety limit on the number of grid cells (memory guard).
DEFAULT_MAX_CELLS = 20_000_000


@dataclass(frozen=True)
class L1Components:
    """Building blocks of the test statistic for one sample.

    Attributes
    ----------
    v_n : float
        ``V_n``, the L1 distance between ``f_n`` and ``prod_l f_{n,l}``.
    a_n : float
        Centring term ``a_n``.
    sigma : float
        Square root of the asymptotic variance ``sigma^2``.
    statistic : float
        ``T_n = (sqrt(n) V_n - a_n) / sigma``.
    n : int
        Sample size.
    bandwidths : ndarray
        Bandwidth used for each coordinate.
    """

    v_n: float
    a_n: float
    sigma: float
    statistic: float
    n: int
    bandwidths: np.ndarray


@dataclass(frozen=True)
class L1TestResult:
    """Result of :func:`l1_independence_test`.

    Attributes
    ----------
    statistic : float
        Observed ``T_n``.
    p_value : float
        p-value of the test.
    reject : bool
        ``True`` if the null hypothesis of independence is rejected at
        level ``alpha``.
    alpha : float
        Significance level.
    method : str
        ``"asymptotic"`` (rule of Theorem 3.2) or ``"permutation"``.
    components : L1Components
        ``V_n``, ``a_n``, ``sigma`` and the bandwidths.
    n_permutations : int or None
        Number of permutations, for the permutation method.
    permutation_statistics : ndarray or None
        Statistics computed on the permuted samples.
    """

    statistic: float
    p_value: float
    reject: bool
    alpha: float
    method: str
    components: L1Components
    n_permutations: int | None = None
    permutation_statistics: np.ndarray | None = field(default=None, repr=False)


def _validate(x: np.ndarray, dims: Sequence[int]) -> tuple[np.ndarray, list]:
    """Check the inputs and return the data and the block index ranges."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("x must be a 2-D array of shape (n, d).")
    n, d = x.shape
    if n < 3:
        raise ValueError("At least 3 observations are required.")
    dims = [int(k) for k in dims]
    if len(dims) < 2 or any(k < 1 for k in dims):
        raise ValueError("dims must contain at least two positive sizes.")
    if sum(dims) != d:
        raise ValueError(
            f"sum(dims) = {sum(dims)} does not match x.shape[1] = {d}."
        )
    if not np.all(np.isfinite(x)):
        raise ValueError("x contains NaN or infinite values.")
    bounds = np.cumsum([0, *dims])
    blocks = [list(range(bounds[i], bounds[i + 1])) for i in range(len(dims))]
    return x, blocks


def rule_bandwidths(x: np.ndarray, c: float = 1.0) -> np.ndarray:
    """Return one bandwidth per coordinate, ``c * s_k * n^(-1/(3d+1))``.

    The rate ``n^(-1/(3d+1))`` satisfies ``h -> 0`` and
    ``n h^(3d) -> infinity`` (Theorem 3.1; Remark 3.1 allows any rate
    ``n^(-t)`` with ``0 < t < 1/(3d)``).  One bandwidth per coordinate is
    the vector bandwidth of Remark 2.1.  The scale ``s_k`` is the sample
    standard deviation of coordinate ``k``, which makes the test invariant
    to rescaling each coordinate.

    This rule is a choice of this implementation.  In their simulations
    (Section 6) the authors select the bandwidth vector by the
    combinatorial method of Devroye and Lugosi (2001) described in their
    Section 5 (see :func:`l1indep.select_bandwidths_combinatorial`,
    which selects ``c``); ``c`` is also exposed for sensitivity studies.

    Parameters
    ----------
    x : array_like of shape (n, d)
        Sample.
    c : float, default 1.0
        Multiplicative constant.

    Returns
    -------
    ndarray of shape (d,)
        Bandwidths.
    """
    x = np.asarray(x, dtype=float)
    n, d = x.shape
    if c <= 0:
        raise ValueError("c must be positive.")
    scale = x.std(axis=0, ddof=1)
    if np.any(scale <= 0):
        raise ValueError("Every coordinate must have a positive variance.")
    return c * scale * n ** (-1.0 / (3 * d + 1))


def _cells(column: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the cell widths and the cell range covered by each point.

    The estimator in this coordinate is constant between consecutive
    points of ``{X_i - h/2, X_i + h/2}``.  The kernel window of
    observation ``i`` is the union of the cells ``span[i, 0], ...,
    span[i, 1] - 1``.
    """
    lower = column - h / 2.0
    upper = column + h / 2.0
    edges = np.unique(np.concatenate([lower, upper]))
    widths = np.diff(edges)
    span = np.column_stack(
        [np.searchsorted(edges, lower), np.searchsorted(edges, upper)]
    )
    return widths, span


def _counts(spans: list[np.ndarray], sizes: list[int]) -> np.ndarray:
    """Return, for every cell, the number of windows that contain it.

    ``spans[k]`` is the cell range of every observation along axis ``k``
    and ``sizes[k]`` the number of cells along that axis.  Each window is
    a box of cells; the counts are obtained by adding ``+1 / -1`` at the
    corners of every box and taking cumulative sums along every axis
    (inclusion-exclusion), in a time proportional to the number of cells
    instead of ``n`` times that number.
    """
    diff = np.zeros([m + 1 for m in sizes])
    for corner in itertools.product((0, 1), repeat=len(spans)):
        index = tuple(s[:, c] for s, c in zip(spans, corner, strict=True))
        np.add.at(diff, index, (-1.0) ** sum(corner))
    for axis in range(len(spans)):
        np.cumsum(diff, axis=axis, out=diff)
    return diff[tuple(slice(0, m) for m in sizes)]


def _outer(arrays: list[np.ndarray]) -> np.ndarray:
    """Outer product of tensors, keeping the order of their axes."""
    out = arrays[0]
    for arr in arrays[1:]:
        out = np.multiply.outer(out, arr)
    return out


@dataclass(frozen=True)
class _Grid:
    """Everything that depends on the marginal samples only.

    Permuting the rows of a block changes none of these quantities: the
    cells, the marginal estimators and the centring term ``a_n`` are the
    same for every permuted sample.  Only the joint estimator changes.
    """

    spans: list[np.ndarray]
    sizes: list[int]
    volume: np.ndarray
    product: np.ndarray
    a_n: float


def _grid(
    x: np.ndarray, blocks: list[list[int]], h: np.ndarray, max_cells: int
) -> _Grid:
    """Build the grid, the product of the marginals and ``a_n``."""
    n, d = x.shape
    geometry = [_cells(x[:, k], h[k]) for k in range(d)]
    widths = [w for w, _ in geometry]
    spans = [a for _, a in geometry]
    sizes = [len(w) for w in widths]
    n_cells = math.prod(sizes)
    if n_cells > max_cells:
        raise MemoryError(
            f"{n_cells} grid cells exceed max_cells={max_cells}; reduce n "
            "or d, or raise max_cells."
        )

    block_counts = [
        _counts([spans[k] for k in b], [sizes[k] for k in b]) for b in blocks
    ]
    block_h = [np.prod(h[b]) for b in blocks]
    pairs = list(zip(block_counts, block_h, strict=True))
    volume = _outer(widths)
    product = _outer([c / (n * hb) for c, hb in pairs])

    # Centring term (3.1): L_hat_n = prod v - sum v_l prod_{j!=l} g_j
    # + (p - 1) prod g, with v_l = sum K^2 / (n h^(2 d_l)) and
    # g_l = sum_{i != j} K K / (n (n - 1) h^(2 d_l)).  For the indicator
    # kernel, K^2 = K and sum_{i != j} K_i K_j = c (c - 1).
    v_hat = [c / (n * hb**2) for c, hb in pairs]
    g_hat = [c * (c - 1.0) / (n * (n - 1.0) * hb**2) for c, hb in pairs]
    p = len(blocks)
    l_hat = _outer(v_hat) + (p - 1.0) * _outer(g_hat)
    for idx in range(p):
        terms = [v_hat[j] if j == idx else g_hat[j] for j in range(p)]
        l_hat = l_hat - _outer(terms)
    # L_hat_n estimates a variance; finite-sample negative values are set
    # to zero before taking the square root.
    a_n = MEAN_ABS_NORMAL * float(
        np.sum(np.sqrt(np.clip(l_hat, 0.0, None)) * volume)
    )
    return _Grid(spans, sizes, volume, product, a_n)


def _v_n(grid: _Grid, spans: list[np.ndarray], n: int, h: np.ndarray) -> float:
    """Return ``V_n`` for the joint sample whose cell ranges are ``spans``."""
    joint = _counts(spans, grid.sizes) / (n * np.prod(h))
    return float(np.sum(np.abs(joint - grid.product) * grid.volume))


def _bandwidths(x: np.ndarray, bandwidths: np.ndarray | None) -> np.ndarray:
    """Return validated bandwidths, defaulting to :func:`rule_bandwidths`."""
    h = rule_bandwidths(x) if bandwidths is None else bandwidths
    h = np.asarray(h, dtype=float)
    if h.shape != (x.shape[1],) or np.any(h <= 0):
        raise ValueError("bandwidths must be d positive numbers.")
    return h


def l1_components(
    x: np.ndarray,
    dims: Sequence[int],
    bandwidths: np.ndarray | None = None,
    *,
    max_cells: int = DEFAULT_MAX_CELLS,
) -> L1Components:
    """Compute ``V_n``, ``a_n``, ``sigma`` and ``T_n`` for one sample.

    The integration domain is the bounding box of the supports of the
    marginal estimators, the product over ``k`` of the intervals
    ``[min_i X_ik - h_k/2, max_i X_ik + h_k/2]``, on which
    ``int f_{n,l} = 1`` exactly; this is the estimate of the set ``C``
    used by the authors in Section 6.

    Parameters
    ----------
    x : array_like of shape (n, d)
        Sample, columns grouped by block.
    dims : sequence of int
        Block dimensions ``(d_1, ..., d_p)``, with ``sum(dims) == d``.
    bandwidths : array_like of shape (d,), optional
        One bandwidth per coordinate.  Defaults to :func:`rule_bandwidths`.
    max_cells : int
        Maximum number of grid cells allowed (memory guard).

    Returns
    -------
    L1Components
        The building blocks of the statistic.
    """
    x, blocks = _validate(x, dims)
    n, d = x.shape
    h = _bandwidths(x, bandwidths)
    grid = _grid(x, blocks, h, max_cells)
    v_n = _v_n(grid, grid.spans, n, h)
    sigma = math.sqrt(sigma_squared_uniform(d))
    return L1Components(
        v_n=v_n,
        a_n=grid.a_n,
        sigma=sigma,
        statistic=(math.sqrt(n) * v_n - grid.a_n) / sigma,
        n=n,
        bandwidths=h,
    )


def _permute_spans(
    spans: list[np.ndarray], blocks: list[list[int]], rng: np.random.Generator
) -> list[np.ndarray]:
    """Permute the rows of every block but the first, independently.

    Works on the cell ranges, which is the same as permuting the rows of
    the data: the cells themselves do not depend on the pairing.
    """
    out = list(spans)
    n = spans[0].shape[0]
    for b in blocks[1:]:
        perm = rng.permutation(n)
        for k in b:
            out[k] = spans[k][perm]
    return out


def l1_independence_test(
    x: np.ndarray,
    dims: Sequence[int],
    *,
    alpha: float = 0.05,
    method: str = "asymptotic",
    bandwidths: np.ndarray | None = None,
    n_permutations: int = 199,
    random_state: int | np.random.Generator | None = None,
    max_cells: int = DEFAULT_MAX_CELLS,
) -> L1TestResult:
    """Test mutual independence of the blocks of ``x`` with the L1 test.

    Parameters
    ----------
    x : array_like of shape (n, d)
        Sample, columns grouped by block.
    dims : sequence of int
        Block dimensions ``(d_1, ..., d_p)``.
    alpha : float, default 0.05
        Significance level.
    method : {"asymptotic", "permutation"}
        ``"asymptotic"`` applies the rule of Theorem 3.2: reject when
        ``T_n > z_(1 - alpha)``, with p-value ``1 - Phi(T_n)``.
        ``"permutation"`` calibrates the same ``T_n`` by permuting the
        rows of every block but the first; this is an addition to the
        paper, exact in finite samples under the null hypothesis.
    bandwidths : array_like of shape (d,), optional
        Defaults to :func:`rule_bandwidths`.  The same bandwidths are used
        for every permuted sample (permutations leave the marginals
        unchanged).
    n_permutations : int, default 199
        Number of permutations for ``method="permutation"``.
    random_state : int or numpy Generator, optional
        Seed or generator for the permutations.
    max_cells : int
        Memory guard passed to :func:`l1_components`.

    Returns
    -------
    L1TestResult
        Statistic, p-value and decision.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1).")
    x, blocks = _validate(x, dims)
    h = _bandwidths(x, bandwidths)
    observed = l1_components(x, dims, h, max_cells=max_cells)

    if method == "asymptotic":
        p_value = float(stats.norm.sf(observed.statistic))
        return L1TestResult(
            statistic=observed.statistic,
            p_value=p_value,
            reject=bool(observed.statistic > stats.norm.ppf(1.0 - alpha)),
            alpha=alpha,
            method=method,
            components=observed,
        )

    if method == "permutation":
        if n_permutations < 1:
            raise ValueError("n_permutations must be positive.")
        rng = np.random.default_rng(random_state)
        n = x.shape[0]
        # The marginal estimators and a_n are the same for every permuted
        # sample, so only the joint estimator is recomputed.
        grid = _grid(x, blocks, h, max_cells)
        scale = math.sqrt(n) / observed.sigma
        shift = grid.a_n / observed.sigma
        permuted = np.array(
            [
                scale
                * _v_n(grid, _permute_spans(grid.spans, blocks, rng), n, h)
                - shift
                for _ in range(n_permutations)
            ]
        )
        exceed = int(np.sum(permuted >= observed.statistic))
        p_value = (1.0 + exceed) / (1.0 + n_permutations)
        return L1TestResult(
            statistic=observed.statistic,
            p_value=p_value,
            reject=bool(p_value <= alpha),
            alpha=alpha,
            method=method,
            components=observed,
            n_permutations=n_permutations,
            permutation_statistics=permuted,
        )

    raise ValueError("method must be 'asymptotic' or 'permutation'.")

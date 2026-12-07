"""Reference tests used for comparison: distance covariance, HSIC, HHG.

All are calibrated by permutation, as in Section 6 of the paper.
"""

from __future__ import annotations

import functools

import numpy as np


def dcov_test(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_permutations: int = 199,
    random_state: int | np.random.Generator | None = None,
) -> float:
    """Return the permutation p-value of the distance covariance test.

    Uses ``dcor.independence.distance_covariance_test`` (Szekely, Rizzo
    and Bakirov, 2007).
    """
    import dcor

    rng = np.random.default_rng(random_state)
    result = dcor.independence.distance_covariance_test(
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
        num_resamples=n_permutations,
        random_state=rng,
    )
    return float(result.pvalue)


def _gaussian_gram(z: np.ndarray) -> np.ndarray:
    """Gaussian Gram matrix with the median heuristic bandwidth."""
    z = np.asarray(z, dtype=float).reshape(len(z), -1)
    sq = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=-1)
    positive = sq[sq > 0]
    scale = np.median(positive) if positive.size else 1.0
    return np.exp(-sq / scale)


def hsic_test(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_permutations: int = 199,
    random_state: int | np.random.Generator | None = None,
) -> float:
    """Return the permutation p-value of the HSIC test (Gretton et al.).

    Gaussian kernels with the median heuristic; biased HSIC statistic
    ``trace(K H L H) / n^2``.
    """
    rng = np.random.default_rng(random_state)
    k = _gaussian_gram(x)
    gram_y = _gaussian_gram(y)
    n = k.shape[0]
    centre = np.eye(n) - 1.0 / n
    kc = centre @ k @ centre

    def statistic(lmat: np.ndarray) -> float:
        return float(np.sum(kc * lmat)) / n**2

    observed = statistic(gram_y)
    exceed = 0
    for _ in range(n_permutations):
        perm = rng.permutation(n)
        exceed += statistic(gram_y[np.ix_(perm, perm)]) >= observed
    return (1.0 + exceed) / (1.0 + n_permutations)


def _distances(z: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix of the rows of ``z``."""
    z = np.asarray(z, dtype=float).reshape(len(z), -1)
    return np.sqrt(np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=-1))


def _hhg_statistic_python(dx: np.ndarray, dy: np.ndarray) -> float:
    """Sum of chi-square statistics of Heller, Heller and Gorfine (2013).

    For every ordered pair ``(i, j)``, the other points ``k`` are
    classified by ``dx[i, k] <= dx[i, j]`` and ``dy[i, k] <= dy[i, j]``;
    the statistic adds the Pearson chi-square statistics of these 2 x 2
    tables.  For a fixed ``i`` the points are visited by increasing
    ``dx[i, .]`` and the counts are read from a Fenwick tree indexed by
    the rank of ``dy[i, .]``, so the cost is ``O(n^2 log n)``.  Compiled
    with numba by :func:`_hhg_statistic`.
    """
    n = dx.shape[0]
    m = n - 1
    total = 0.0
    tree = np.zeros(m + 1, dtype=np.int64)
    others = np.empty(m, dtype=np.int64)
    for i in range(n):
        pos = 0
        for k in range(n):
            if k != i:
                others[pos] = k
                pos += 1
        a = dx[i][others]
        b = dy[i][others]
        order = np.argsort(a)
        a = a[order]
        b = b[order]
        # below[t]: points with dy <= b[t], the point itself included.
        b_sorted = np.sort(b)
        below = np.searchsorted(b_sorted, b, side="right")
        tree[:] = 0
        start = 0
        while start < m:
            stop = start + 1
            while stop < m and a[stop] == a[start]:
                stop += 1
            # Insert the whole group of equal dx, then read the counts.
            for t in range(start, stop):
                idx = below[t]
                while idx <= m:
                    tree[idx] += 1
                    idx += idx & (-idx)
            for t in range(start, stop):
                idx = below[t]
                count = 0
                while idx > 0:
                    count += tree[idx]
                    idx -= idx & (-idx)
                a11 = count - 1
                a12 = stop - 1 - a11
                a21 = below[t] - 1 - a11
                a22 = m - 1 - a11 - a12 - a21
                den = (a11 + a12) * (a21 + a22) * (a11 + a21) * (a12 + a22)
                if den > 0:
                    num = a12 * a21 - a11 * a22
                    total += (m - 1) * num * num / den
            start = stop
    return total


@functools.cache
def _hhg_statistic():
    """Return the compiled HHG statistic (numba is imported lazily)."""
    import numba

    return numba.njit(cache=True)(_hhg_statistic_python)


def hhg_test(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_permutations: int = 199,
    random_state: int | np.random.Generator | None = None,
) -> float:
    """Return the permutation p-value of the HHG test.

    Sum of chi-square statistics of Heller, Heller and Gorfine (2013)
    with Euclidean distances, as in ``hhg.test`` of the R package ``HHG``
    (statistic ``sum.chisq``).  Requires ``numba``.
    """
    rng = np.random.default_rng(random_state)
    statistic = _hhg_statistic()
    dx = _distances(x)
    dy = _distances(y)
    n = dx.shape[0]
    observed = statistic(dx, dy)
    exceed = 0
    for _ in range(n_permutations):
        perm = rng.permutation(n)
        permuted = np.ascontiguousarray(dy[np.ix_(perm, perm)])
        exceed += statistic(dx, permuted) >= observed
    return (1.0 + exceed) / (1.0 + n_permutations)

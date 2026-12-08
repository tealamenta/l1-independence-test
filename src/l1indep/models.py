"""Data-generating models used in the simulation study.

Unless stated otherwise, a function returns an array of shape ``(n, 2)``
whose two columns are the two univariate blocks (``dims = (1, 1)``).

* Models of Section 6 of the paper: IndNorm, ``Y = X * eps`` and the
  settings (ii)-(v).
* The six examples of Heller, Heller and Gorfine (2013) used in Table 1
  of the paper.  They are transcribed from ``hhg.example.datagen`` in the
  R package ``HHG`` written by the same authors, with the correction of
  Fan et al. (2017, footnote 1), which the paper follows: the latent
  variable ``x`` is drawn uniformly on ``[-1, 1]`` instead of being an
  even grid (``grid=True`` gives the original ``HHG`` design).
* Three models with more than two coordinates, which go beyond the
  paper (its simulations are all bivariate).

The two GEV models of Table 1 are left out: neither the paper nor Fan et
al. (2017) gives the parameters of the Weibull and Frechet variables.
The paper's "4 Clouds, dependent" row (power 1) has no published
definition: in the ``HHG`` package and in Fan et al. (2017) alike, the
four clouds are an example where X and Y are independent.  Adding the
same noise to both coordinates (``four_clouds(shared_noise=True)``)
reproduces that row for the four tests available here; this is a
conjecture, not the authors' definition.
"""

from __future__ import annotations

import numpy as np


def _rng(random_state: int | np.random.Generator | None):
    return np.random.default_rng(random_state)


def independent_normal(
    n: int,
    random_state: int | np.random.Generator | None = None,
    d: int = 2,
) -> np.ndarray:
    """Sample ``d`` independent standard normal coordinates.

    With ``d = 2`` this is the "IndNorm" model of Table 1.
    """
    return _rng(random_state).standard_normal((n, d))


def independent_uniform(
    n: int,
    random_state: int | np.random.Generator | None = None,
    d: int = 2,
) -> np.ndarray:
    """Sample ``d`` independent U(0, 1) coordinates.

    A null model with a bounded density that is bounded away from zero
    on its support, the favourable case for the asymptotic theory.
    """
    return _rng(random_state).uniform(size=(n, d))


def multiplicative_noise(
    n: int, random_state: int | np.random.Generator | None = None
) -> np.ndarray:
    """Sample ``Y = X * eps`` with X, eps iid N(0, 1) (Szekely et al., 2007).

    X and Y are uncorrelated but dependent.
    """
    z = _rng(random_state).standard_normal((n, 2))
    return np.column_stack([z[:, 0], z[:, 0] * z[:, 1]])


def _rejection(
    n: int,
    density,
    low: float,
    high: float,
    bound: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample ``n`` points from ``density`` on ``[low, high]^2``."""
    out = np.empty((0, 2))
    while out.shape[0] < n:
        size = 2 * (n - out.shape[0]) + 16
        cand = rng.uniform(low, high, size=(size, 2))
        keep = rng.uniform(0.0, bound, size=size) < density(cand)
        out = np.vstack([out, cand[keep]])
    return out[:n]


def sinusoidal(
    n: int,
    frequency: int,
    random_state: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Sample the sinusoidal dependence of setting (ii).

    Taken from Sejdinovic et al. (2013).

    Density ``(1 + sin(l x) sin(l y)) / (4 pi^2)`` on ``[-pi, pi]^2``.
    The marginals are uniform; the dependence becomes more local as the
    frequency ``l`` grows.
    """
    if frequency < 1:
        raise ValueError("frequency must be a positive integer.")

    def density(z: np.ndarray) -> np.ndarray:
        prod = np.sin(frequency * z[:, 0]) * np.sin(frequency * z[:, 1])
        return (1.0 + prod) / (4.0 * np.pi**2)

    return _rejection(
        n, density, -np.pi, np.pi, 2.0 / (4.0 * np.pi**2), _rng(random_state)
    )


def disk_mixture(
    n: int,
    theta: float,
    random_state: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Sample setting (iii), a disk-shaped departure from independence.

    Density ``(1 + theta (1 - 2 1{x^2 + y^2 <= 2/pi})) / 4``, defined
    on ``[-1, 1]^2`` for ``theta`` in ``[0, 1]``.  The disk of radius
    ``sqrt(2 / pi)`` has area 2, half of the square, so the density
    integrates to one and ``P(X^2 + Y^2 <= 2 / pi) = (1 - theta) / 2``;
    ``theta = 0`` gives independence (uniform law on the square).
    """
    if not 0.0 <= theta <= 1.0:
        raise ValueError("theta must lie in [0, 1].")

    def density(z: np.ndarray) -> np.ndarray:
        inside = (z[:, 0] ** 2 + z[:, 1] ** 2) <= 2.0 / np.pi
        return 0.25 * (1.0 + theta * (1.0 - 2.0 * inside))

    return _rejection(
        n, density, -1.0, 1.0, 0.25 * (1.0 + theta), _rng(random_state)
    )


def heteroscedastic(
    n: int,
    rho: float,
    random_state: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Sample setting (iv), a heteroscedastic dependence.

    ``X ~ U[-1, 1]``, ``Y = |X|^rho * eps`` with ``eps ~ N(0, 1)``;
    ``rho = 0`` gives independence.
    """
    if rho < 0:
        raise ValueError("rho must be non-negative.")
    rng = _rng(random_state)
    x = rng.uniform(-1.0, 1.0, size=n)
    eps = rng.standard_normal(n)
    return np.column_stack([x, np.abs(x) ** rho * eps])


def gaussian_correlation(
    n: int,
    rho: float,
    random_state: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Sample setting (v) of the paper: a bivariate normal pair.

    ``X ~ N(0, 1)`` and ``Y = rho * X + sqrt(1 - rho^2) * eps`` with
    ``eps ~ N(0, 1)``; ``rho = 0`` gives independence.
    """
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must lie in [0, 1).")
    z = _rng(random_state).standard_normal((n, 2))
    y = rho * z[:, 0] + np.sqrt(1.0 - rho**2) * z[:, 1]
    return np.column_stack([z[:, 0], y])


def _latent(n: int, rng: np.random.Generator, grid: bool) -> np.ndarray:
    """Latent variable of the Heller et al. examples on ``[-1, 1]``.

    Uniform draws by default, as in Fan et al. (2017); an even grid, as in
    the R package ``HHG``, when ``grid`` is true.
    """
    if grid:
        return np.linspace(-1.0, 1.0, n)
    return rng.uniform(-1.0, 1.0, size=n)


def four_clouds(
    n: int,
    random_state: int | np.random.Generator | None = None,
    *,
    shared_noise: bool = False,
) -> np.ndarray:
    """Sample the "4 independent clouds" example of Heller et al. (2013).

    Each coordinate is ``+/- 1`` (fair coin) plus ``N(0, 1/9)`` noise, the
    two coordinates being drawn independently: X and Y are independent.

    With ``shared_noise`` the same noise is added to both coordinates, so
    that X and Y are dependent inside each cloud (correlation 0.1).  This
    is not a published model: it is a conjecture that reproduces the
    "4 Clouds, No" row of Table 1 of the paper (see the notes).
    """
    rng = _rng(random_state)
    noise = rng.standard_normal((n, 2)) / 3.0
    centres = rng.choice([-1.0, 1.0], size=(n, 2))
    if shared_noise:
        noise[:, 1] = noise[:, 0]
    return centres + noise


def two_parabolas(
    n: int,
    random_state: int | np.random.Generator | None = None,
    *,
    grid: bool = False,
) -> np.ndarray:
    """Sample the "2 Parabolas" example of Heller et al. (2013).

    ``x`` is uniform on ``[-1, 1]`` (an even grid if ``grid``) and
    ``Y = (x^2 + U / 2) * S`` with ``U ~ U(0, 1)`` and ``S = +/- 1``.
    """
    rng = _rng(random_state)
    x = _latent(n, rng, grid)
    u = rng.uniform(size=n)
    sign = rng.choice([-1.0, 1.0], size=n)
    return np.column_stack([x, (x**2 + u / 2.0) * sign])


def w_shape(
    n: int,
    random_state: int | np.random.Generator | None = None,
    *,
    grid: bool = False,
) -> np.ndarray:
    """Sample the "W" example of Heller et al. (2013).

    With ``x`` uniform on ``[-1, 1]`` (an even grid if ``grid``),
    ``X = x + U_1 / 3`` and
    ``Y = 4 ((x^2 - 1/2)^2 + U_2 / 500)``, ``U_1, U_2`` iid ``U(0, 1)``.
    """
    rng = _rng(random_state)
    x = _latent(n, rng, grid)
    u1 = rng.uniform(size=n)
    u2 = rng.uniform(size=n)
    return np.column_stack(
        [x + u1 / 3.0, 4.0 * ((x**2 - 0.5) ** 2 + u2 / 500.0)]
    )


def parabola(
    n: int,
    random_state: int | np.random.Generator | None = None,
    *,
    grid: bool = False,
) -> np.ndarray:
    """Sample the "Parabola" example of Heller et al. (2013).

    ``x`` is uniform on ``[-1, 1]`` (an even grid if ``grid``) and
    ``Y = (x^2 + U) / 2`` with
    ``U ~ U(0, 1)``.
    """
    rng = _rng(random_state)
    x = _latent(n, rng, grid)
    return np.column_stack([x, (x**2 + rng.uniform(size=n)) / 2.0])


def diamond(
    n: int, random_state: int | np.random.Generator | None = None
) -> np.ndarray:
    """Sample the "Diamond" example of Heller et al. (2013).

    Uniform law on the square ``[-1, 1]^2`` rotated by 45 degrees.
    """
    rng = _rng(random_state)
    z = rng.uniform(-1.0, 1.0, size=(n, 2))
    theta = -np.pi / 4.0
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    return z @ rotation


def circle(
    n: int,
    random_state: int | np.random.Generator | None = None,
    *,
    grid: bool = False,
) -> np.ndarray:
    """Sample the "Circle" example of Heller et al. (2013).

    With ``x`` uniform on ``[-1, 1]`` (an even grid if ``grid``),
    ``X = sin(pi x) + Z_1 / 8``
    and ``Y = cos(pi x) + Z_2 / 8``, ``Z_1, Z_2`` iid ``N(0, 1)``.
    """
    rng = _rng(random_state)
    x = _latent(n, rng, grid)
    noise = rng.standard_normal((n, 2)) / 8.0
    return np.column_stack([np.sin(np.pi * x), np.cos(np.pi * x)]) + noise


def independent_version(
    sampler,
    n: int,
    random_state: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Sample X and Y independently, with the marginals of ``sampler``.

    This gives the "Indep = Yes" rows of Table 1.  X is taken from one
    sample of ``sampler`` and Y from a second, independent one; the Y
    values are then shuffled (needed when a model builds X on a fixed
    grid, harmless otherwise).  Fan et al. (2017), whom the paper follows,
    only say that the independent data keep the same marginals.

    Parameters
    ----------
    sampler : callable
        Function ``sampler(n, rng)`` returning an array of shape (n, 2).
    n : int
        Sample size.
    random_state : int or numpy Generator, optional
        Seed or generator.
    """
    rng = _rng(random_state)
    first = sampler(n, rng)
    second = sampler(n, rng)
    return np.column_stack([first[:, 0], rng.permutation(second[:, 1])])


def pairwise_independent_triple(
    n: int, random_state: int | np.random.Generator | None = None
) -> np.ndarray:
    """Sample three variables, pairwise independent but not mutually.

    ``X_1, X_2`` are iid ``N(0, 1)`` and ``X_3 = |Z| sign(X_1 X_2)`` with
    ``Z ~ N(0, 1)``.  Every pair is independent, every coordinate is
    ``N(0, 1)``, but ``X_1 X_2 X_3 > 0`` almost surely.  Returns an array
    of shape ``(n, 3)``, to be used with ``dims = (1, 1, 1)``.
    """
    z = _rng(random_state).standard_normal((n, 3))
    third = np.abs(z[:, 2]) * np.sign(z[:, 0] * z[:, 1])
    return np.column_stack([z[:, 0], z[:, 1], third])


def radial_noise(
    n: int, random_state: int | np.random.Generator | None = None
) -> np.ndarray:
    """Sample a vector X in the plane and a noise whose scale is ``|X|``.

    ``X = (X_1, X_2)`` is standard normal and ``Y = eps * |X| / sqrt(2)``
    with ``eps ~ N(0, 1)``: Y is uncorrelated with X but depends on its
    norm.  Returns an array of shape ``(n, 3)``, to be used with
    ``dims = (2, 1)``.
    """
    z = _rng(random_state).standard_normal((n, 3))
    radius = np.sqrt((z[:, 0] ** 2 + z[:, 1] ** 2) / 2.0)
    return np.column_stack([z[:, 0], z[:, 1], z[:, 2] * radius])


def radial_noise_vector(
    n: int,
    random_state: int | np.random.Generator | None = None,
    d: int = 2,
) -> np.ndarray:
    """Sample two vectors of dimension ``d``, the second scaled by ``|X|``.

    ``X`` is standard normal in dimension ``d`` and
    ``Y = eps * |X| / sqrt(d)`` with ``eps`` standard normal in dimension
    ``d``: Y is uncorrelated with X but depends on its norm.  Returns an
    array of shape ``(n, 2 d)``, to be used with ``dims = (d, d)``.
    """
    z = _rng(random_state).standard_normal((n, 2 * d))
    radius = np.sqrt((z[:, :d] ** 2).sum(axis=1) / d)
    return np.column_stack([z[:, :d], z[:, d:] * radius[:, None]])

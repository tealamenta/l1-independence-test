"""Asymptotic variance constant of the L1 statistic.

Implements sigma^2 of Theorem 3.1 in Berrahou, Bouzebda and Douge (2025),
"A nonparametric distribution-free test of independence among continuous
random vectors based on L1-norm", Bernoulli 31(2), 1325-1350
(https://doi.org/10.3150/24-BEJ1772, arXiv:2105.02164v3), for the product
uniform kernel ``K(u) = 1{|u| <= 1/2}`` used in their Section 6.

With ``K_tilde = prod_l ||K_l||_2^2`` and
``rho(t) = prod_l rho_l(t_l)``, the paper writes

    sigma^2 = K_tilde * int phi(rho(t)) dt,
    phi(r) = (2 / pi) * (r * arcsin(r) + sqrt(1 - r^2) - 1).

For the uniform kernel, ``||K||_2^2 = 1`` and, coordinate by coordinate,
``rho(t) = 1 - |t|`` on ``[-1, 1]`` (zero outside), so that

    sigma^2 = 2^d * int_{[0, 1]^d} phi(v_1 * ... * v_d) dv.

The product ``W = V_1 ... V_d`` of independent U(0, 1) variables has
density ``(-log w)^(d-1) / (d-1)!`` on ``(0, 1)``, which reduces the
d-dimensional integral to a one-dimensional one (computed with
``scipy.integrate.quad``).  Since ``phi(0) = 0``, integrating over the
support of ``rho`` is the same as integrating over the unit ball of the
sup-norm, which is the ball used here.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate


def phi(r: float | np.ndarray) -> float | np.ndarray:
    """Return ``Cov(|sqrt(1 - r^2) Z1 + r Z2|, |Z2|)`` for Z1, Z2 iid N(0, 1).

    Closed form from Remark 3.1 of the paper:
    ``(2 / pi) * (r * arcsin(r) + sqrt(1 - r^2) - 1)``.

    Parameters
    ----------
    r : float or ndarray
        Correlation, in ``[-1, 1]``.

    Returns
    -------
    float or ndarray
        The covariance, with ``phi(0) = 0`` and ``phi(1) = 1 - 2 / pi``.
    """
    r = np.clip(r, -1.0, 1.0)
    return (2.0 / np.pi) * (r * np.arcsin(r) + np.sqrt(1.0 - r * r) - 1.0)


def sigma_squared_uniform(d: int) -> float:
    """Return sigma^2 of Theorem 3.1 for the product uniform kernel.

    Parameters
    ----------
    d : int
        Total dimension ``d = d_1 + ... + d_p`` of the joint vector.

    Returns
    -------
    float
        ``2^d * E[phi(V_1 ... V_d)]`` with ``V_j`` iid U(0, 1).

    Raises
    ------
    ValueError
        If ``d`` is not a positive integer.
    """
    if not isinstance(d, (int, np.integer)) or d < 1:
        raise ValueError(f"d must be a positive integer, got {d!r}.")
    norm = math.factorial(d - 1)

    def integrand(w: float) -> float:
        return float(phi(w)) * (-math.log(w)) ** (d - 1) / norm

    value, _ = integrate.quad(integrand, 0.0, 1.0, limit=200)
    return float(2.0**d * value)

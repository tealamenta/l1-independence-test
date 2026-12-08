"""Monte Carlo study of the L1 test: level, power and bandwidth effect.

Writes one CSV file per experiment in ``results/``:

* ``size.csv``         empirical level under independence (IndNorm);
* ``table1.csv``       level and power on the models of Table 1 of the
                       paper (all rows but the two GEV models);
* ``bandwidth.csv``    sensitivity of the asymptotic test to the constant
                       ``c`` of the bandwidth rule;
* ``power.csv``        power curves for settings (ii)-(iv), n = 200;
* ``convergence.csv``  mean and standard deviation of ``T_n`` under
                       independence as ``n`` grows (check of Theorem 3.1);
* ``vectors.csv``      three coordinates, ``dims = (2, 1)`` and
                       ``(1, 1, 1)`` (beyond the paper);
* ``l1_histogram.csv`` the earlier partition-based L1 test of Gretton and
                       Gyorfi (2010) on the same models (beyond the paper);
* ``l1_histogram_bins.csv``  the same test with 2, 3, 6 and 8 bins per
                       coordinate instead of 4.

The protocol follows Section 6 of the paper: Table 1 at n = 50, level
5 %, 1000 replications and 199 permutations for the tests calibrated by
permutation (the paper uses 200).  The only exceptions, for computing
time, are the ``vectors`` experiment and the HHG test, which is run for
Table 1 only.  The methods named ``LOO`` use the leave-one-out bandwidth
of the 2021 preprint, which is not in the published paper.

Usage::

    python scripts/run_simulations.py            # full study
    python scripts/run_simulations.py --quick    # small smoke run
"""

from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from l1indep import (
    l1_components,
    l1_independence_test,
    models,
    rule_bandwidths,
    select_bandwidths_combinatorial,
    select_bandwidths_loo,
)
from l1indep.competitors import (
    dcov_test,
    hhg_test,
    hsic_test,
    l1_partition_test,
)

ALPHA = 0.05
Z_ALPHA = stats.norm.ppf(1.0 - ALPHA)

#: name -> (block dimensions, sampler(n, parameter, rng)).
GENERATORS = {
    "IndNorm": ((1, 1), lambda n, a, rng: models.independent_normal(n, rng)),
    "IndUnif": ((1, 1), lambda n, a, rng: models.independent_uniform(n, rng)),
    "Y=X*eps": ((1, 1), lambda n, a, rng: models.multiplicative_noise(n, rng)),
    "4 Clouds": ((1, 1), lambda n, a, rng: models.four_clouds(n, rng)),
    "4 Clouds (shared noise)": (
        (1, 1),
        lambda n, a, rng: models.four_clouds(n, rng, shared_noise=True),
    ),
    "W": ((1, 1), lambda n, a, rng: models.w_shape(n, rng)),
    "Parabola": ((1, 1), lambda n, a, rng: models.parabola(n, rng)),
    "2 Parabolas": ((1, 1), lambda n, a, rng: models.two_parabolas(n, rng)),
    "Circle": ((1, 1), lambda n, a, rng: models.circle(n, rng)),
    "Diamond": ((1, 1), lambda n, a, rng: models.diamond(n, rng)),
    "sinusoidal": (
        (1, 1),
        lambda n, a, rng: models.sinusoidal(n, int(a), rng),
    ),
    "disk": ((1, 1), lambda n, a, rng: models.disk_mixture(n, a, rng)),
    "heteroscedastic": (
        (1, 1),
        lambda n, a, rng: models.heteroscedastic(n, a, rng),
    ),
    "gaussian": (
        (1, 1),
        lambda n, a, rng: models.gaussian_correlation(n, a, rng),
    ),
    "IndNorm (2,1)": (
        (2, 1),
        lambda n, a, rng: models.independent_normal(n, rng, d=3),
    ),
    "radial (2,1)": ((2, 1), lambda n, a, rng: models.radial_noise(n, rng)),
    "IndNorm (2,2)": (
        (2, 2),
        lambda n, a, rng: models.independent_normal(n, rng, d=4),
    ),
    "radial (2,2)": (
        (2, 2),
        lambda n, a, rng: models.radial_noise_vector(n, rng, d=2),
    ),
    "IndNorm (3,3)": (
        (3, 3),
        lambda n, a, rng: models.independent_normal(n, rng, d=6),
    ),
    "radial (3,3)": (
        (3, 3),
        lambda n, a, rng: models.radial_noise_vector(n, rng, d=3),
    ),
    "IndNorm (1,1,1)": (
        (1, 1, 1),
        lambda n, a, rng: models.independent_normal(n, rng, d=3),
    ),
    "triple (1,1,1)": (
        (1, 1, 1),
        lambda n, a, rng: models.pairwise_independent_triple(n, rng),
    ),
}

#: Rows of Table 1 of the paper that are reproduced: (model, n).
TABLE1 = [
    ("4 Clouds", 50),
    ("W", 50),
    ("Parabola", 50),
    ("2 Parabolas", 50),
    ("Circle", 50),
    ("Y=X*eps", 50),
    ("Diamond", 50),
]


def sample(task: dict, rng: np.random.Generator) -> np.ndarray:
    """Draw one sample for ``task``."""
    _, generator = GENERATORS[task["model"]]
    prefixes = ("table1", "l1_histogram", "combinatorial")
    in_table1 = task["experiment"].startswith(prefixes) and (
        task["model"] in dict(TABLE1)
    )
    if in_table1 and task["indep"] == "Yes":
        return models.independent_version(
            lambda n, r: generator(n, task["param"], r), task["n"], rng
        )
    return generator(task["n"], task["param"], rng)


def decide(method: str, x: np.ndarray, dims, rng, n_perm: int) -> tuple:
    """Apply ``method`` to ``x``.

    Returns ``(reject, statistic, fallback)``: the decision, the value of
    ``T_n`` for the asymptotic L1 tests (``nan`` otherwise) and whether
    the leave-one-out search failed and the default bandwidth was used.
    """
    first = dims[0]
    if method.startswith("L1-asymptotic-c"):
        c = float(method.removeprefix("L1-asymptotic-c"))
        t = l1_components(x, dims, rule_bandwidths(x, c)).statistic
        return t > Z_ALPHA, t, False
    if method == "L1-asymptotic":
        t = l1_components(x, dims).statistic
        return t > Z_ALPHA, t, False
    if method == "L1-asymptotic-DL":
        h = select_bandwidths_combinatorial(x).bandwidths
        t = l1_components(x, dims, h).statistic
        return t > Z_ALPHA, t, False
    if method in ("L1-asymptotic-LOO", "L1-asymptotic-LOOk"):
        fallback = False
        try:
            h = select_bandwidths_loo(
                x, dims, per_coordinate=method.endswith("k")
            ).bandwidths
        except ValueError:
            h, fallback = rule_bandwidths(x), True
        t = l1_components(x, dims, h).statistic
        return t > Z_ALPHA, t, fallback
    if method.startswith("L1-mc-"):
        # "L1-mc-asymptotic-c3.0" or "L1-mc-permutation-c2.0": V_n by
        # Monte Carlo, for samples whose joint grid would be too large.
        kind, _, c = method.removeprefix("L1-mc-").partition("-c")
        result = l1_independence_test(
            x,
            dims,
            alpha=ALPHA,
            method=kind,
            bandwidths=rule_bandwidths(x, float(c)),
            n_permutations=n_perm,
            random_state=rng,
            integration="monte_carlo",
            n_draws=200,
        )
        return result.reject, result.statistic, False
    if method.startswith("L1-permutation"):
        suffix = method.removeprefix("L1-permutation")
        c = float(suffix.removeprefix("-c")) if suffix else 1.0
        result = l1_independence_test(
            x,
            dims,
            alpha=ALPHA,
            method="permutation",
            bandwidths=rule_bandwidths(x, c),
            n_permutations=n_perm,
            random_state=rng,
        )
        return result.reject, math.nan, False
    if method.startswith("L1-hist-") and len(dims) == 2:
        # "L1-hist-asymptotic" (4 bins) or "L1-hist-permutation-k6".
        name, _, bins = method.removeprefix("L1-hist-").partition("-k")
        p = l1_partition_test(
            x[:, :first],
            x[:, first:],
            n_bins=int(bins) if bins else 4,
            method=name,
            n_permutations=n_perm,
            random_state=rng,
        )
        return p <= ALPHA, math.nan, False
    tests = {"dCov": dcov_test, "HSIC": hsic_test, "HHG": hhg_test}
    if method in tests and len(dims) == 2:
        p = tests[method](
            x[:, :first],
            x[:, first:],
            n_permutations=n_perm,
            random_state=rng,
        )
        return p <= ALPHA, math.nan, False
    raise ValueError(f"Unknown method {method!r} for dims {dims}.")


def run_cell(task: dict) -> dict:
    """Estimate one rejection rate (one model, parameter, n and method)."""
    rng = np.random.default_rng(task["seed"])
    dims, _ = GENERATORS[task["model"]]
    start = time.perf_counter()
    out = [
        decide(task["method"], sample(task, rng), dims, rng, task["n_perm"])
        for _ in range(task["reps"])
    ]
    reject, statistic, fallback = (
        np.array(col) for col in zip(*out, strict=True)
    )
    rate = float(np.mean(reject))
    row = {
        "experiment": task["experiment"],
        "model": task["model"],
        "indep": task["indep"],
        "param": task["param"],
        "n": task["n"],
        "method": task["method"],
        "reps": task["reps"],
        "n_permutations": task["n_perm"],
        "rejection_rate": rate,
        "mc_se": math.sqrt(rate * (1.0 - rate) / task["reps"]),
    }
    if not np.all(np.isnan(statistic)):
        row["mean_statistic"] = float(np.mean(statistic))
        row["sd_statistic"] = float(np.std(statistic, ddof=1))
    if "LOO" in task["method"]:
        row["fallbacks"] = int(np.sum(fallback))
    row["seconds"] = round(time.perf_counter() - start, 1)
    return row


def build_tasks(scale: float, n_perm: int) -> list[dict]:
    """Return the list of Monte Carlo cells of the study."""

    def reps(base: int) -> int:
        return max(20, int(base * scale))

    tasks = []

    def add(experiment, model, indep, param, n, method, base, perm=n_perm):
        tasks.append(
            {
                "experiment": experiment,
                "model": model,
                "indep": indep,
                "param": float(param),
                "n": n,
                "method": method,
                "reps": reps(base),
                "n_perm": perm,
            }
        )

    l1_methods = [
        "L1-asymptotic",
        "L1-asymptotic-LOO",
        "L1-asymptotic-LOOk",
        "L1-permutation",
    ]
    for n in (50, 100, 200):
        for method in l1_methods + ["dCov", "HSIC"]:
            add("size", "IndNorm", "Yes", 0, n, method, 1000)

    for method in l1_methods + ["dCov", "HSIC", "HHG"]:
        add("table1", "IndNorm", "Yes", 0, 50, method, 1000)
        for model, n in TABLE1:
            for indep in ("Yes", "No"):
                add("table1", model, indep, 0, n, method, 1000)

    for c in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5):
        method = f"L1-asymptotic-c{c}"
        add("bandwidth", "IndNorm", "Yes", 0, 100, method, 1000)
        add("bandwidth", "Y=X*eps", "No", 0, 50, method, 1000)

    curves = {
        "sinusoidal": (1, 2, 3, 4),
        "disk": (0.0, 0.25, 0.5, 0.75, 1.0),
        "heteroscedastic": (0.0, 0.25, 0.5, 1.0, 2.0),
    }
    for model, params in curves.items():
        for a in params:
            null = model != "sinusoidal" and a == 0
            for method in [
                "L1-asymptotic",
                "L1-asymptotic-LOO",
                "dCov",
                "HSIC",
            ]:
                add(
                    "power",
                    model,
                    "Yes" if null else "No",
                    a,
                    200,
                    method,
                    1000,
                )

    for model in ("IndNorm", "IndUnif"):
        for n in (50, 100, 200, 400, 800):
            for c in (1.0, 1.5, 2.0):
                method = f"L1-asymptotic-c{c}"
                add("convergence", model, "Yes", 0, n, method, 1000)

    # Three coordinates: the grid has (2n)^3 cells, hence fewer
    # replications; the permutation test is run at n = 50 with 99
    # permutations.
    vectors = {
        "IndNorm (2,1)": ("Yes", ["dCov", "HSIC"]),
        "radial (2,1)": ("No", ["dCov", "HSIC"]),
        "IndNorm (1,1,1)": ("Yes", []),
        "triple (1,1,1)": ("No", []),
    }
    for model, (indep, others) in vectors.items():
        for method in ["L1-asymptotic-c1.0", "L1-asymptotic-c2.0"]:
            add("vectors", model, indep, 0, 100, method, 300)
        for method in others:
            add("vectors", model, indep, 0, 100, method, 300)
            add("vectors", model, indep, 0, 50, method, 300)
        add("vectors", model, indep, 0, 50, "L1-permutation-c2.0", 100, 99)

    # Earlier L1 test of Gretton and Gyorfi (2010), on a partition.  These
    # cells come last so that the seeds of the cells above do not change.
    hist = ["L1-hist-asymptotic", "L1-hist-permutation"]
    for method in hist:
        for n in (50, 100, 200):
            add("l1_histogram", "IndNorm", "Yes", 0, n, method, 1000)
        for model, n in TABLE1:
            for indep in ("Yes", "No"):
                add("l1_histogram", model, indep, 0, n, method, 1000)
        for model, params in curves.items():
            for a in params:
                null = model != "sinusoidal" and a == 0
                indep = "Yes" if null else "No"
                add("l1_histogram", model, indep, a, 200, method, 1000)

    # Same test with other numbers of bins per coordinate (4 above), so
    # that it is compared at its best setting.
    for bins in (2, 3, 6, 8):
        for method in hist:
            name = f"{method}-k{bins}"
            add("l1_histogram_bins", "IndNorm", "Yes", 0, 50, name, 1000)
            for model, n in TABLE1:
                add("l1_histogram_bins", model, "No", 0, n, name, 1000)
            for a in curves["sinusoidal"]:
                add(
                    "l1_histogram_bins", "sinusoidal", "No", a, 200, name, 1000
                )

    # Setting (v) of the paper: Gaussian correlation, n = 100.  Appended
    # last, again to keep the seeds of the cells above.
    for rho in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        for method in ["L1-asymptotic", "L1-permutation", "dCov", "HSIC"]:
            add("power_gaussian", "gaussian", "No", rho, 100, method, 1000)

    # Conjecture for the "4 Clouds, No" row of Table 1: the same noise on
    # both coordinates.
    for method in ["L1-asymptotic", "L1-permutation", "dCov", "HSIC", "HHG"]:
        model = "4 Clouds (shared noise)"
        add("four_clouds", model, "No", 0, 50, method, 1000)

    # Bandwidth chosen by the combinatorial method of Section 5.
    method = "L1-asymptotic-DL"
    for n in (50, 100):
        add("combinatorial", "IndNorm", "Yes", 0, n, method, 1000)
    for model, n in TABLE1:
        for indep in ("Yes", "No"):
            add("combinatorial", model, indep, 0, n, method, 1000)
    add("combinatorial", "4 Clouds (shared noise)", "No", 0, 50, method, 1000)
    for rho in (0.2, 0.4, 0.6):
        add("combinatorial", "gaussian", "No", rho, 100, method, 1000)

    # Four and six coordinates, out of reach of the exact grid: V_n is
    # integrated by Monte Carlo.
    high = {
        "IndNorm (2,2)": "Yes",
        "radial (2,2)": "No",
        "IndNorm (3,3)": "Yes",
        "radial (3,3)": "No",
    }
    for model, indep in high.items():
        for method in ["L1-mc-asymptotic-c3.0", "dCov", "HSIC"]:
            add("dimension", model, indep, 0, 100, method, 200, 99)
        for c in (2.0, 3.0):
            method = f"L1-mc-permutation-c{c}"
            add("dimension", model, indep, 0, 100, method, 200, 99)

    seeds = np.random.SeedSequence(20261204).spawn(len(tasks))
    for task, seed in zip(tasks, seeds, strict=True):
        task["seed"] = int(seed.generate_state(1)[0])
    return tasks


def main() -> None:
    """Run the study and write the CSV files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--quick", action="store_true", help="run with 5 % of the replications"
    )
    parser.add_argument("--n-permutations", type=int, default=199)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="EXPERIMENT",
        help="run only these experiments (e.g. --only table1 size)",
    )
    args = parser.parse_args()

    scale = 0.05 if args.quick else 1.0
    tasks = build_tasks(scale, args.n_permutations)
    if args.only:
        tasks = [t for t in tasks if t["experiment"] in args.only]
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_cell, tasks))
    table = pd.DataFrame(rows)
    for name, part in table.groupby("experiment", sort=False):
        part = part.dropna(axis=1, how="all")
        part.to_csv(args.out / f"{name}.csv", index=False)
    print(table.to_string(index=False))
    print(f"Total time: {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()

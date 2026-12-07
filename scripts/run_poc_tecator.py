"""Proof of concept on real data: the L1 test as a model-validation tool.

Data: Tecator (meat samples; water, fat and protein contents and a
near-infrared absorbance spectrum), see ``data/README.md``.  The 215 rows
hold 178 distinct samples; repeated rows are removed (``load_tecator``).

A regression model is adequate when its residuals are independent of the
covariates.  For a least-squares linear model, the Pearson correlation
between the residuals and the covariates is zero by construction, so a
general test of independence is needed.  The script compares the L1 test
(asymptotic rule of Theorem 3.2 and permutation calibration) with Pearson,
Spearman, distance covariance, HSIC, HHG and the earlier partition-based
L1 test of Gretton and Gyorfi (2010).

Writes six CSV files in ``results/``:

* ``poc_models.csv``       p-values of every test on the full sample, for
                           the raw variables and for several models;
* ``poc_subsampling.csv``  rejection frequency on random subsamples of
                           size n (the model is refitted on each one);
* ``poc_controls.csv``     negative controls at n = 178: residuals
                           shuffled, and a well-specified model simulated
                           on the real covariate;
* ``poc_vectors.csv``      residuals against two principal components of
                           the spectrum at once, ``dims = (2, 1)``;
* ``poc_histogram_bins.csv``  the 2010 L1 test with 2 to 8 bins per
                           coordinate, to compare it at its best;
* ``poc_duplicates.csv``   the same models on the 215 rows, repeated
                           samples included.

Usage::

    python scripts/run_poc_tecator.py            # full study
    python scripts/run_poc_tecator.py --quick    # small smoke run
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from l1indep import l1_independence_test, rule_bandwidths
from l1indep.competitors import (
    dcov_test,
    hhg_test,
    hsic_test,
    l1_partition_test,
)

ALPHA = 0.05
#: Rows of the data set, and rows left once repeated samples are removed.
N_ALL, N_UNIQUE = 215, 178
DATA = Path(__file__).resolve().parents[1] / "data"


def load_tecator(deduplicate: bool = True) -> dict[str, np.ndarray]:
    """Return the three contents and the spectra.

    Of the 215 rows, 37 repeat the (water, fat, protein) triple of an
    earlier row, 22 of them with the same spectrum: the same meat sample
    appears several times.  Repeated observations are not independent
    draws, and a test that compares local densities reacts to them, so by
    default only the first row of each triple is kept (178 rows).
    """
    contents = pd.read_csv(DATA / "tecator_endpoints.csv")
    spectra = pd.read_csv(DATA / "tecator_absorbance.csv").to_numpy()
    keep = np.ones(len(contents), dtype=bool)
    if deduplicate:
        keep = ~contents.duplicated().to_numpy()
    return {
        "water": contents["water"].to_numpy()[keep],
        "fat": contents["fat"].to_numpy()[keep],
        "protein": contents["protein"].to_numpy()[keep],
        "spectra": spectra[keep],
    }


def residuals(y: np.ndarray, *regressors: np.ndarray) -> np.ndarray:
    """Least-squares residuals of ``y`` on an intercept and regressors."""
    design = np.column_stack([np.ones(len(y)), *regressors])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ coef


def principal_components(spectra: np.ndarray, k: int) -> np.ndarray:
    """Scores of the first ``k`` principal components of the spectra."""
    centred = spectra - spectra.mean(axis=0)
    u, s, _ = np.linalg.svd(centred, full_matrices=False)
    return u[:, :k] * s[:k]


# Every case maps a (sub)sample of the data to the pair (x, y) whose
# independence is tested.  Models are fitted inside the function, so they
# are refitted on every subsample.


def raw_fat_protein(d):
    """Raw variables: fat and protein contents."""
    return d["fat"], d["protein"]


def linear_protein_fat(d):
    """Residuals of ``protein ~ fat`` against fat."""
    return d["fat"], residuals(d["protein"], d["fat"])


def quadratic_protein_fat(d):
    """Residuals of ``protein ~ fat + fat^2`` against fat."""
    return d["fat"], residuals(d["protein"], d["fat"], d["fat"] ** 2)


def lean_water_fat(d):
    """Water content of the fat-free part against fat.

    Model "the fat-free part of the meat has a constant water content":
    ``water / (100 - fat)`` should then not depend on fat.
    """
    return d["fat"], d["water"] / (100.0 - d["fat"])


def pcr5_fat(d):
    """Residuals of ``fat ~ 5 spectral components`` against fitted values."""
    scores = principal_components(d["spectra"], 5)
    res = residuals(d["fat"], *scores.T)
    return d["fat"] - res, res


def pcr20_fat(d):
    """Residuals of ``fat ~ 20 spectral components`` against fitted values."""
    scores = principal_components(d["spectra"], 20)
    res = residuals(d["fat"], *scores.T)
    return d["fat"] - res, res


def pcr5_fat_two_components(d):
    """Residuals of ``fat ~ 5 components`` against the first two (2-D)."""
    scores = principal_components(d["spectra"], 5)
    return scores[:, :2], residuals(d["fat"], *scores.T)


CASES = {
    "brut : gras / protéines": raw_fat_protein,
    "M1 : protéines ~ gras": linear_protein_fat,
    "M2 : protéines ~ gras + gras²": quadratic_protein_fat,
    "M3 : eau / (100 - gras) constant": lean_water_fat,
    "M4 : gras ~ 5 composantes du spectre": pcr5_fat,
    "M5 : gras ~ 20 composantes du spectre": pcr20_fat,
    "V1 : gras ~ 5 composantes, contre (CP1, CP2)": pcr5_fat_two_components,
}


def battery(x, y, rng, n_perm: int, rng_hist=None) -> dict[str, float]:
    """Return the p-value of every test for the pair ``(x, y)``.

    The bandwidth constant of the L1 test is ``c = 1`` for two
    coordinates and ``c = 2`` for three (see the study of the README: with
    three coordinates and ``c = 1`` the asymptotic rule never rejects).
    The partition-based L1 test of 2010 uses 4 bins per coordinate; its
    permutations draw from the separate generator ``rng_hist``, so that
    the random numbers used by the other tests do not depend on it.
    """
    x = np.asarray(x, dtype=float).reshape(len(x), -1)
    y = np.asarray(y, dtype=float).reshape(len(y), -1)
    z = np.column_stack([x, y])
    dims = (x.shape[1], y.shape[1])
    h = rule_bandwidths(z, 1.0 if z.shape[1] == 2 else 2.0)
    perm = {"n_permutations": n_perm, "random_state": rng}
    tests = {}
    if dims == (1, 1):
        tests["Pearson"] = lambda: stats.pearsonr(x[:, 0], y[:, 0]).pvalue
        tests["Spearman"] = lambda: stats.spearmanr(x[:, 0], y[:, 0]).pvalue
    tests["dCov"] = lambda: dcov_test(x, y, **perm)
    tests["HSIC"] = lambda: hsic_test(x, y, **perm)
    tests["HHG"] = lambda: hhg_test(x, y, **perm)
    tests["L1-asymptotique"] = lambda: l1_independence_test(
        z, dims, bandwidths=h
    )
    tests["L1-permutation"] = lambda: (
        l1_independence_test(
            z, dims, method="permutation", bandwidths=h, **perm
        ).p_value
    )
    tests["L1-histogramme"] = lambda: l1_partition_test(x, y)
    tests["L1-histogramme-permutation"] = lambda: l1_partition_test(
        x,
        y,
        method="permutation",
        n_permutations=n_perm,
        random_state=rng if rng_hist is None else rng_hist,
    )
    out = {}
    for name, run in tests.items():
        start = time.perf_counter()
        value = run()
        out[f"seconds {name}"] = time.perf_counter() - start
        if name == "L1-asymptotique":
            out["T_n"], value = value.statistic, value.p_value
        out[name] = float(value)
    return out


HIST_BINS = (2, 3, 4, 6, 8)


def battery_histogram(x, y, rng, n_perm: int) -> dict[str, float]:
    """Return the p-values of the 2010 L1 test for several partitions."""
    out = {}
    for bins in HIST_BINS:
        out[f"L1-histogramme k={bins}"] = l1_partition_test(x, y, n_bins=bins)
        out[f"L1-histogramme-permutation k={bins}"] = l1_partition_test(
            x,
            y,
            n_bins=bins,
            method="permutation",
            n_permutations=n_perm,
            random_state=rng,
        )
    return out


TESTS = [
    "Pearson",
    "Spearman",
    "dCov",
    "HSIC",
    "HHG",
    "L1-histogramme",
    "L1-histogramme-permutation",
    "L1-asymptotique",
    "L1-permutation",
]


def subset(data: dict, index: np.ndarray) -> dict:
    """Restrict every array of ``data`` to the rows ``index``."""
    return {key: value[index] for key, value in data.items()}


def run_task(task: dict) -> list[dict]:
    """Run one block of replications and return one row per test."""
    rng = np.random.default_rng(task["seed"])
    rng_hist = np.random.default_rng([task["seed"], 1])
    data = load_tecator(deduplicate=task["kind"] != "with-duplicates")
    n_all = len(data["fat"])
    case = CASES[task["case"]]
    pvalues = []
    for _ in range(task["reps"]):
        if task["kind"] in ("full", "with-duplicates"):
            x, y = case(data)
        elif task["kind"] == "subsample":
            index = rng.choice(n_all, size=task["n"], replace=False)
            x, y = case(subset(data, index))
        elif task["kind"] == "shuffled":
            index = rng.choice(n_all, size=task["n"], replace=False)
            x, y = case(subset(data, index))
            y = rng.permutation(y)
        elif task["kind"] == "well-specified":
            # Real covariate, simulated response from the fitted linear
            # model with Gaussian noise: the linear model is then correct.
            fat, protein = data["fat"], data["protein"]
            res = residuals(protein, fat)
            simulated = (protein - res) + res.std(ddof=2) * (
                rng.standard_normal(n_all)
            )
            x, y = fat, residuals(simulated, fat)
        else:
            raise ValueError(task["kind"])
        if task["experiment"] == "poc_histogram_bins":
            pvalues.append(battery_histogram(x, y, rng, task["n_perm"]))
        else:
            pvalues.append(battery(x, y, rng, task["n_perm"], rng_hist))
    table = pd.DataFrame(pvalues)
    rows = []
    for test in [*TESTS, *sorted(set(table) - set(TESTS))]:
        if test not in table or test.startswith(("seconds", "T_n")):
            continue
        p = table[test].to_numpy()
        row = {
            "experiment": task["experiment"],
            "case": task["case"],
            "kind": task["kind"],
            "n": task["n"],
            "test": test,
            "reps": task["reps"],
            "n_permutations": task["n_perm"],
            "rejection_rate": float(np.mean(p <= ALPHA)),
            "median_p_value": float(np.median(p)),
        }
        if task["reps"] == 1:
            row["p_value"] = float(p[0])
            if test == "L1-asymptotique":
                row["statistic"] = float(table["T_n"][0])
        seconds = f"seconds {test}"
        if seconds in table:
            row["seconds_per_test"] = float(table[seconds].median())
        rows.append(row)
    return rows


def build_tasks(scale: float, n_perm: int) -> list[dict]:
    """Return the list of tasks of the study."""

    def reps(base: int) -> int:
        return max(4, int(base * scale))

    def single(kind: str) -> bool:
        return kind in ("full", "with-duplicates")

    tasks = []

    def add(experiment, case, kind, n, base, perm=n_perm):
        tasks.append(
            {
                "experiment": experiment,
                "case": case,
                "kind": kind,
                "n": n,
                "reps": 1 if single(kind) else reps(base),
                "n_perm": perm,
            }
        )

    two_dim = [name for name in CASES if not name.startswith("V1")]
    for case in two_dim:
        add("poc_models", case, "full", N_UNIQUE, 1, max(n_perm, 999))

    for case in ("M1 : protéines ~ gras", "M3 : eau / (100 - gras) constant"):
        for n in (40, 60, 80, 100, 150):
            add("poc_subsampling", case, "subsample", n, 200)

    control = "M1 : protéines ~ gras"
    add("poc_controls", control, "shuffled", N_UNIQUE, 200)
    add("poc_controls", control, "well-specified", N_UNIQUE, 200)

    vector = "V1 : gras ~ 5 composantes, contre (CP1, CP2)"
    add("poc_vectors", vector, "subsample", 100, 40, 99)
    add("poc_vectors", vector, "shuffled", 100, 40, 99)

    # The 2010 test with other partitions (these tasks come last, so the
    # seeds of the tasks above do not change).
    for case in ("M1 : protéines ~ gras", "M3 : eau / (100 - gras) constant"):
        add("poc_histogram_bins", case, "full", N_UNIQUE, 1, max(n_perm, 999))
        for n in (100, 150):
            add("poc_histogram_bins", case, "subsample", n, 200)

    # The same models on the 215 rows, repeated samples included.
    for case in two_dim:
        kind = "with-duplicates"
        add("poc_duplicates", case, kind, N_ALL, 1, max(n_perm, 999))

    seeds = np.random.SeedSequence(20261207).spawn(len(tasks))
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
        help="run only these experiments (e.g. --only poc_models)",
    )
    args = parser.parse_args()

    tasks = build_tasks(0.05 if args.quick else 1.0, args.n_permutations)
    if args.only:
        tasks = [t for t in tasks if t["experiment"] in args.only]
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        blocks = list(pool.map(run_task, tasks))
    table = pd.DataFrame([row for block in blocks for row in block])
    for name, part in table.groupby("experiment", sort=False):
        part = part.dropna(axis=1, how="all")
        part.to_csv(args.out / f"{name}.csv", index=False)
    print(table.to_string(index=False))
    print(f"Total time: {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()

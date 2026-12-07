"""Second proof of concept on real data: Engel's food expenditure data.

Data: income and food expenditure of Belgian working-class households in
1857 (Engel), see ``data/README.md``.  The file has 235 rows; 3 repeat an
earlier row and are removed, which leaves 232 households.

The question is the same as for Tecator: a regression model is adequate
when its residuals are independent of the covariate.  The models are the
textbook ones for these data:

* E1  ``expenditure ~ income`` (levels);
* E2  ``log expenditure ~ log income`` (constant elasticity);
* E3  ``log expenditure ~ log income + (log income)^2``;
* E4  ``expenditure / income ~ log income`` (Working-Leser budget share).

Writes three CSV files in ``results/``:

* ``engel_models.csv``       p-values of every test on the 232 households;
* ``engel_subsampling.csv``  rejection frequency on random subsamples (the
                             model is refitted on each one);
* ``engel_controls.csv``     negative control: residuals of E1 shuffled.

Usage::

    python scripts/run_poc_engel.py            # full study
    python scripts/run_poc_engel.py --quick    # small smoke run
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from run_poc_tecator import ALPHA, DATA, TESTS, battery, residuals, subset


def load_engel(deduplicate: bool = True) -> dict[str, np.ndarray]:
    """Return income and food expenditure (repeated rows removed)."""
    table = pd.read_csv(DATA / "engel.csv")
    if deduplicate:
        table = table.drop_duplicates()
    return {
        "income": table["income"].to_numpy(),
        "foodexp": table["foodexp"].to_numpy(),
    }


def levels(d):
    """Residuals of ``expenditure ~ income`` against income."""
    return d["income"], residuals(d["foodexp"], d["income"])


def log_log(d):
    """Residuals of ``log expenditure ~ log income`` against log income."""
    x = np.log(d["income"])
    return x, residuals(np.log(d["foodexp"]), x)


def log_log_quadratic(d):
    """Residuals of the log-log model with a squared term."""
    x = np.log(d["income"])
    return x, residuals(np.log(d["foodexp"]), x, x**2)


def budget_share(d):
    """Residuals of ``expenditure / income ~ log income``."""
    x = np.log(d["income"])
    return x, residuals(d["foodexp"] / d["income"], x)


CASES = {
    "E1 : dépense ~ revenu": levels,
    "E2 : log dépense ~ log revenu": log_log,
    "E3 : log dépense ~ log revenu + (log revenu)²": log_log_quadratic,
    "E4 : part de l'alimentation ~ log revenu": budget_share,
}


def run_task(task: dict) -> list[dict]:
    """Run one block of replications and return one row per test."""
    rng = np.random.default_rng(task["seed"])
    rng_hist = np.random.default_rng([task["seed"], 1])
    data = load_engel()
    n_all = len(data["income"])
    case = CASES[task["case"]]
    pvalues = []
    for _ in range(task["reps"]):
        if task["kind"] == "full":
            x, y = case(data)
        else:
            index = rng.choice(n_all, size=task["n"], replace=False)
            x, y = case(subset(data, index))
            if task["kind"] == "shuffled":
                y = rng.permutation(y)
        pvalues.append(battery(x, y, rng, task["n_perm"], rng_hist))
    table = pd.DataFrame(pvalues)
    rows = []
    for test in TESTS:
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
        rows.append(row)
    return rows


def build_tasks(scale: float, n_perm: int) -> list[dict]:
    """Return the list of tasks of the study."""
    n_all = len(load_engel()["income"])
    reps = max(4, int(200 * scale))
    tasks = []

    def add(experiment, case, kind, n, perm=n_perm):
        tasks.append(
            {
                "experiment": experiment,
                "case": case,
                "kind": kind,
                "n": n,
                "reps": 1 if kind == "full" else reps,
                "n_perm": perm,
            }
        )

    for case in CASES:
        add("engel_models", case, "full", n_all, max(n_perm, 999))
    for case in list(CASES)[:2] + list(CASES)[3:]:
        for n in (40, 60, 80, 100, 150):
            add("engel_subsampling", case, "subsample", n)
    add("engel_controls", "E1 : dépense ~ revenu", "shuffled", n_all)

    seeds = np.random.SeedSequence(20261208).spawn(len(tasks))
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
    args = parser.parse_args()

    tasks = build_tasks(0.05 if args.quick else 1.0, args.n_permutations)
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

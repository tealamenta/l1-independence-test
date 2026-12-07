import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_poc_engel as engel  # noqa: E402
from run_poc_tecator import battery  # noqa: E402


def test_engel_file_and_repeated_rows():
    raw = engel.load_engel(deduplicate=False)
    data = engel.load_engel()
    assert len(raw["income"]) == 235
    assert len(data["income"]) == 232
    pairs = np.column_stack([data["income"], data["foodexp"]])
    assert len(np.unique(pairs, axis=0)) == 232
    assert np.all(data["foodexp"] < data["income"])


def test_cases_return_uncorrelated_residuals():
    data = engel.load_engel()
    for case in engel.CASES.values():
        x, y = case(data)
        assert len(x) == len(y) == 232
        assert abs(np.corrcoef(x, y)[0, 1]) < 1e-8


def test_levels_model_is_rejected_and_budget_share_is_not():
    data = engel.load_engel()
    x, y = engel.CASES["E1 : dépense ~ revenu"](data)
    out = battery(x, y, np.random.default_rng(0), n_perm=99)
    assert out["L1-asymptotique"] < 0.01
    x, y = engel.CASES["E4 : part de l'alimentation ~ log revenu"](data)
    out = battery(x, y, np.random.default_rng(0), n_perm=99)
    assert out["T_n"] < 1.645
    assert out["L1-permutation"] > 0.05

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_poc_tecator as poc  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return poc.load_tecator()


def test_repeated_samples_are_removed_by_default(data):
    raw = poc.load_tecator(deduplicate=False)
    assert raw["spectra"].shape == (poc.N_ALL, 100)
    triples = np.column_stack([raw[k] for k in ("water", "fat", "protein")])
    assert len(np.unique(triples, axis=0)) == poc.N_UNIQUE
    kept = np.column_stack([data[k] for k in ("water", "fat", "protein")])
    assert len(kept) == len(np.unique(kept, axis=0)) == poc.N_UNIQUE


def test_tecator_files(data):
    assert data["spectra"].shape == (178, 100)
    for name in ("water", "fat", "protein"):
        assert data[name].shape == (178,)
        assert np.all(np.isfinite(data[name]))
    total = data["water"] + data["fat"] + data["protein"]
    assert np.all((total > 90.0) & (total < 102.0))
    assert np.corrcoef(data["water"], data["fat"])[0, 1] < -0.98


def test_residuals_are_uncorrelated_with_the_regressors(data):
    res = poc.residuals(data["protein"], data["fat"], data["fat"] ** 2)
    assert abs(res.mean()) < 1e-9
    assert abs(np.corrcoef(res, data["fat"])[0, 1]) < 1e-9


def test_principal_components_are_uncorrelated(data):
    scores = poc.principal_components(data["spectra"], 3)
    assert scores.shape == (178, 3)
    corr = np.corrcoef(scores.T)
    assert np.allclose(corr, np.eye(3), atol=1e-8)


def test_cases_return_pairs_of_the_right_shape(data):
    for name, case in poc.CASES.items():
        x, y = case(data)
        assert len(x) == len(y) == 178
        assert np.ndim(x) == (2 if name.startswith("V1") else 1)


def test_battery_rejects_the_spectral_model_and_accepts_the_lean_one(data):
    x, y = poc.CASES["M4 : gras ~ 5 composantes du spectre"](data)
    out = poc.battery(x, y, np.random.default_rng(0), n_perm=99)
    assert out["Pearson"] > 0.99
    assert out["L1-asymptotique"] < 0.01
    assert out["L1-permutation"] <= 0.05
    x, y = poc.CASES["M3 : eau / (100 - gras) constant"](data)
    out = poc.battery(x, y, np.random.default_rng(0), n_perm=99)
    assert out["T_n"] < 1.645
    assert out["L1-permutation"] > 0.05

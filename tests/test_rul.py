import io
import json
import zipfile

import numpy as np
import pytest

from rul.data import RUL_CAP, _extract, load
from rul.evaluate import run_subset
from rul.features import Normalizer, feature_names, last_cycle_mask, unit_windows, window_features
from rul.metrics import conformal_quantile, coverage, cqr, domain_auc, phm_score, policy, psi, rmse, split_conformal


def test_load_and_labels(cmapss):
    train, test, rul = load("FD001", cmapss)
    assert list(train.columns[:5]) == ["unit", "cycle", "op1", "op2", "op3"] and len(rul) == test["unit"].nunique() == 20
    last = train.groupby("unit").tail(1)
    assert (last["rul_true"] == 0).all() and train["rul"].max() == RUL_CAP and (train["rul"] <= train["rul_true"]).all()
    with pytest.raises(ValueError):
        load("FD009", cmapss)


def test_regime_normalisation_removes_operating_condition_jumps(cmapss):
    train, _, _ = load("FD002", cmapss)
    norm = Normalizer(6).fit(train)
    z = norm.transform(train)
    assert not {"s1", "s5", "s6", "s10", "s16", "s18", "s19"} & set(norm.sensors) and "s2" in norm.sensors
    r = norm.regimes(train)
    for k in range(6):  # each regime is centred, so regime offsets are gone
        assert abs(z.loc[r == k, "s2"].mean()) < 1e-6
    raw_spread = train.groupby(r)["s2"].mean().std()
    assert raw_spread > 50 and z.groupby(r)["s2"].mean().std() < 1e-6


def test_windows_and_features(cmapss):
    train, _, _ = load("FD001", cmapss)
    norm = Normalizer(1).fit(train)
    z = norm.transform(train)
    win, units, cycles = unit_windows(z, norm.sensors, 30)
    assert win.shape == (len(z), 30, len(norm.sensors))
    first = z.groupby("unit").head(1).index[0]
    assert np.allclose(win[first], win[first][0])  # padded with the engine's first reading
    X = window_features(win, cycles)
    assert X.shape[1] == len(feature_names(norm.sensors))
    m = last_cycle_mask(units)
    assert m.sum() == train["unit"].nunique() and m[-1]


def test_metrics():
    assert rmse([1, 2], [1, 4]) == pytest.approx(np.sqrt(2))
    assert phm_score([10], [0]) == pytest.approx(np.e - 1) and phm_score([0], [13]) == pytest.approx(np.e - 1)
    assert phm_score([20], [10]) > phm_score([0], [10])  # late is worse than early by the same amount
    rng = np.random.default_rng(0)
    cover = []
    for _ in range(300):  # split conformal coverage holds on average
        cal, new = rng.normal(size=200), rng.normal(size=50)
        q = split_conformal(np.zeros(200), cal, 0.1)
        cover.append(coverage(-q, q, new))
    assert np.mean(cover) >= 0.89
    assert conformal_quantile([1, 2], 0.1) == float("inf")
    assert cqr([0, 0], [1, 1], [2, -1], 0.5) == pytest.approx(1.0)
    p = policy([10, 50, 25, 40], [5, 60, 40, 20], horizon=30)
    assert (p["due"], p["pulled"], p["missed_failures"], p["early_pulls"]) == (2, 2, 1, 1)
    a = rng.normal(size=3000)
    assert psi(a, rng.normal(size=3000)) < 0.05 < psi(a, rng.normal(1.0, 1, 3000))
    X = rng.normal(size=(800, 3))
    assert domain_auc(X, rng.normal(size=(800, 3))) < 0.6 < 0.95 < domain_auc(X, rng.normal(2, 1, (800, 3)))


def test_extract_handles_nested_zip(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("CMAPSSData/train_FD001.txt", "1 1 0 0 100 " + " ".join(["1"] * 21))
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("6. Turbofan/CMAPSSData.zip", inner.getvalue())
    assert _extract(outer.getvalue(), tmp_path) and (tmp_path / "train_FD001.txt").exists()


def test_run_subset_end_to_end(cmapss):
    r = run_subset("FD004", cmapss, models=("linear", "gbm", "cnn"), epochs=2, log=lambda *_: None)
    assert set(r["models"]) == {"linear", "gbm", "cnn"} and r["test_engines"] == 20
    assert r["models"]["gbm"]["rmse"] < 40  # synthetic wear is easy to read once regimes are normalised
    assert 0 <= r["cqr"]["coverage"] <= 1 and set(r["policy"]) == {"point estimate", "conformal lower bound", "cqr lower bound"}
    assert len(r["engines"]["pred"]) == 20


def test_cli_all_with_drift_and_report(cmapss, monkeypatch):
    from rul.cli import main

    monkeypatch.chdir(cmapss.parent.parent)
    main(["all", "--subsets", "FD001,FD003", "--models", "linear,gbm", "--epochs", "1"])
    root = cmapss.parent.parent
    drift = json.loads((root / "results/drift.json").read_text())
    rows = {r["target"]: r for r in drift["rows"]}
    assert rows["FD002"]["domain_auc"] > rows["FD001"]["domain_auc"]  # unseen regimes are obvious drift
    assert rows["FD002"]["rmse"] > rows["FD001"]["rmse"]
    assert (root / "docs/predictions.png").exists() and (root / "docs/drift.png").exists()
    assert "Maintenance rule" in (root / "results/summary.md").read_text()

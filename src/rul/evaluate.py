"""Train, calibrate and test on one C-MAPSS subset; and the cross-subset drift experiment."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .data import RUL_CAP, load
from .features import REGIMES, Normalizer, last_cycle_mask, unit_windows, window_features
from .metrics import coverage, cqr, domain_auc, phm_score, policy, psi, rmse, split_conformal
from .models import CNN, gbm, linear

WINDOW = 30


def split_units(units: np.ndarray, seed: int, val: float = 0.1, cal: float = 0.2) -> tuple[set, set, set]:
    """Whole engines go to fit / validation / calibration, so no engine is seen twice."""
    u = np.unique(units)
    rng = np.random.default_rng(seed)
    rng.shuffle(u)
    n_cal, n_val = max(2, round(cal * len(u))), max(1, round(val * len(u)))
    return set(u[n_cal + n_val :]), set(u[n_cal : n_cal + n_val]), set(u[:n_cal])


def prepare(subset: str, root: Path, seed: int = 0):
    train, test, test_rul = load(subset, root)
    norm = Normalizer(REGIMES[subset]).fit(train)
    ztr, zte = norm.transform(train), norm.transform(test)
    win, units, cycles = unit_windows(ztr, norm.sensors, WINDOW)
    y = ztr["rul"].to_numpy(dtype=float)
    twin, tunits, tcycles = unit_windows(zte, norm.sensors, WINDOW)
    last = last_cycle_mask(tunits)
    return {
        "norm": norm, "win": win, "units": units, "X": window_features(win, cycles), "y": y,
        "test_win": twin[last], "test_X": window_features(twin, tcycles)[last], "test_units": tunits[last],
        "test_rul": test_rul, "test_all_X": window_features(twin, tcycles),
    }  # fmt: skip


def run_subset(subset: str, root: Path = Path("data/raw"), models=("linear", "gbm", "cnn"), alpha: float = 0.1,
               horizon: float = 30, epochs: int = 25, seed: int = 0, log=print) -> dict:  # fmt: skip
    t0 = time.time()
    d = prepare(subset, root, seed)
    fit_u, val_u, cal_u = split_units(d["units"], seed)
    m_fit = np.isin(d["units"], list(fit_u))
    m_val = np.isin(d["units"], list(val_u))
    m_cal = np.isin(d["units"], list(cal_u))
    y_test_capped = np.minimum(d["test_rul"], RUL_CAP)
    log(f"{subset}: {len(d['norm'].sensors)} informative sensors, {m_fit.sum()} training windows from {len(fit_u)} engines, "
        f"{len(cal_u)} calibration engines, {len(d['test_rul'])} test engines")  # fmt: skip

    out = {"subset": subset, "sensors": d["norm"].sensors, "alpha": alpha, "horizon": horizon, "models": {},
           "test_engines": len(d["test_rul"]), "calibration_engines": len(cal_u)}  # fmt: skip
    preds = {}
    for name in models:
        t1 = time.time()
        if name == "cnn":
            m = CNN(epochs=epochs, seed=seed, log=log).fit(d["win"][m_fit], d["y"][m_fit], val=(d["win"][m_val], d["y"][m_val]))
            p_cal, p_test = m.predict(d["win"][m_cal]), m.predict(d["test_win"])
        else:
            m = (linear() if name == "linear" else gbm(seed=seed)).fit(d["X"][m_fit | m_val], d["y"][m_fit | m_val])
            p_cal, p_test = m.predict(d["X"][m_cal]), m.predict(d["test_X"])
        p_test = np.clip(p_test, 0, RUL_CAP)
        q = split_conformal(p_cal, d["y"][m_cal], alpha)
        lo, hi = np.maximum(p_test - q, 0), p_test + q
        preds[name] = (p_test, lo, hi)
        out["models"][name] = {
            "rmse": round(rmse(p_test, y_test_capped), 2), "phm_score": round(phm_score(p_test, y_test_capped), 1),
            "interval_halfwidth": round(q, 2), "coverage": round(coverage(lo, hi, y_test_capped), 3),
            "seconds": round(time.time() - t1, 1),
        }  # fmt: skip
        log(f"  {name:<7} RMSE {out['models'][name]['rmse']:6.2f}  PHM score {out['models'][name]['phm_score']:8.1f}  "
            f"{int((1 - alpha) * 100)}% interval ±{q:.1f}, test coverage {out['models'][name]['coverage']:.1%}")  # fmt: skip

    # adaptive intervals: conformalised quantile regression with gradient-boosted quantiles
    Xfit, yfit = d["X"][m_fit | m_val], d["y"][m_fit | m_val]
    qlo = gbm(quantile=alpha / 2, seed=seed).fit(Xfit, yfit)
    qhi = gbm(quantile=1 - alpha / 2, seed=seed).fit(Xfit, yfit)
    corr = cqr(qlo.predict(d["X"][m_cal]), qhi.predict(d["X"][m_cal]), d["y"][m_cal], alpha)
    lo = np.maximum(qlo.predict(d["test_X"]) - corr, 0)
    hi = qhi.predict(d["test_X"]) + corr
    out["cqr"] = {"coverage": round(coverage(lo, hi, y_test_capped), 3), "mean_width": round(float(np.mean(hi - lo)), 1),
                  "correction": round(corr, 2)}  # fmt: skip
    log(
        f"  cqr     adaptive {int((1 - alpha) * 100)}% intervals: test coverage {out['cqr']['coverage']:.1%}, mean width {out['cqr']['mean_width']}"
    )

    best = min(out["models"], key=lambda k: out["models"][k]["rmse"])
    p, plo, _ = preds[best]
    true = d["test_rul"]  # maintenance is judged on the real remaining life, not the capped label
    out["best_model"] = best
    out["policy"] = {
        "point estimate": policy(p, true, horizon),
        "conformal lower bound": policy(plo, true, horizon),
        "cqr lower bound": policy(lo, true, horizon),
    }
    out["engines"] = {"true": true.tolist(), "pred": np.round(p, 2).tolist(), "lo": np.round(plo, 2).tolist(),
                      "hi": np.round(preds[best][2], 2).tolist(), "cqr_lo": np.round(lo, 2).tolist(), "cqr_hi": np.round(hi, 2).tolist()}  # fmt: skip
    out["seconds"] = round(time.time() - t0, 1)
    return out


def drift(
    root: Path = Path("data/raw"), source: str = "FD001", targets=("FD001", "FD003", "FD002"), alpha: float = 0.1, seed: int = 0, log=print
) -> dict:
    """Train on `source`, then serve each target's test engines with the source's normaliser,
    model and calibration. The drift signals are computed from inputs only, as they would be
    in production, and set beside what actually happened to error and interval coverage."""
    src = prepare(source, root, seed)
    fit_u, val_u, cal_u = split_units(src["units"], seed)
    m_fit = np.isin(src["units"], list(fit_u | val_u))
    m_cal = np.isin(src["units"], list(cal_u))
    model = gbm(seed=seed).fit(src["X"][m_fit], src["y"][m_fit])
    q = split_conformal(model.predict(src["X"][m_cal]), src["y"][m_cal], alpha)
    rows = []
    for tgt in targets:
        train, test, test_rul = load(tgt, root)
        zte = src["norm"].transform(test)
        win, units, cycles = unit_windows(zte, src["norm"].sensors, WINDOW)
        X_all = window_features(win, cycles)
        last = last_cycle_mask(units)
        p = np.clip(model.predict(X_all[last]), 0, RUL_CAP)
        y = np.minimum(test_rul, RUL_CAP)
        sensor_cols = range(len(src["norm"].sensors))  # the "last value" block: raw normalised readings
        psis = [psi(src["X"][:, j], X_all[:, j]) for j in sensor_cols]
        row = {
            "target": tgt, "same_as_training": tgt == source,
            "domain_auc": round(domain_auc(src["X"], X_all, seed), 3),
            "mean_psi": round(float(np.mean(psis)), 3), "max_psi": round(float(np.max(psis)), 3),
            "rmse": round(rmse(p, y), 2), "coverage": round(coverage(np.maximum(p - q, 0), p + q, y), 3),
        }  # fmt: skip
        rows.append(row)
        log(f"  {source} -> {tgt}: domain AUC {row['domain_auc']:.3f}, mean PSI {row['mean_psi']:.3f} | RMSE {row['rmse']:.2f}, "
            f"{int((1 - alpha) * 100)}% interval coverage {row['coverage']:.1%}")  # fmt: skip
    return {"source": source, "alpha": alpha, "interval_halfwidth": round(q, 2), "rows": rows}

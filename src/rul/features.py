"""Operating-condition normalisation, sensor selection and sliding-window features.

FD002 and FD004 mix six flight regimes (altitude, Mach number, throttle). Sensor readings jump
between regimes far more than they drift with wear, so each reading is standardised with the
mean and spread of its own regime, found by clustering the three operating settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import SENSORS, SETTINGS

REGIMES = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}


@dataclass
class Normalizer:
    n_regimes: int = 1
    min_rel_std: float = 1e-4  # sensors whose within-regime spread is below this fraction of their level carry no signal
    sensors: list[str] = field(default_factory=list)
    km: object = None
    stats: dict = field(default_factory=dict)

    def regimes(self, df: pd.DataFrame) -> np.ndarray:
        if self.n_regimes == 1:
            return np.zeros(len(df), dtype=int)
        return self.km.predict(df[SETTINGS].to_numpy())

    def fit(self, df: pd.DataFrame) -> Normalizer:
        if self.n_regimes > 1:
            from sklearn.cluster import KMeans

            self.km = KMeans(self.n_regimes, n_init=10, random_state=0).fit(df[SETTINGS].to_numpy())
        r = self.regimes(df)
        for k in range(self.n_regimes):
            part = df.loc[r == k, SENSORS]
            self.stats[k] = (part.mean().to_numpy(), part.std(ddof=0).to_numpy())
        # keep sensors that actually vary within regimes (several are constant in C-MAPSS)
        spread = np.mean([s for _, s in self.stats.values()], axis=0)
        level = np.mean([np.abs(m) for m, _ in self.stats.values()], axis=0) + 1e-9
        self.sensors = [s for s, sd, lv in zip(SENSORS, spread, level) if sd > self.min_rel_std * lv + 1e-8]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        r = self.regimes(df)
        out = df[["unit", "cycle"]].copy()
        vals = df[SENSORS].to_numpy(dtype=float)
        z = np.zeros_like(vals)
        for k, (m, s) in self.stats.items():
            mask = r == k
            z[mask] = (vals[mask] - m) / np.where(s > 1e-9, s, 1.0)
        for i, name in enumerate(SENSORS):
            if name in self.sensors:
                out[name] = z[:, i]
        for c in ("rul", "rul_true"):
            if c in df:
                out[c] = df[c].to_numpy()
        return out


def unit_windows(z: pd.DataFrame, sensors: list[str], window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every row: the `window` most recent cycles of that engine (padded with its first reading).
    Returns windows (n, window, sensors), unit ids and cycle numbers, in row order."""
    out, units, cycles = [], [], []
    for u, g in z.groupby("unit", sort=False):
        x = g[sensors].to_numpy(dtype=np.float32)
        pad = np.repeat(x[:1], window - 1, axis=0)
        xp = np.concatenate([pad, x])
        idx = np.arange(len(x))[:, None] + np.arange(window)[None, :]
        out.append(xp[idx])
        units.append(np.full(len(x), u))
        cycles.append(g["cycle"].to_numpy())
    return np.concatenate(out), np.concatenate(units), np.concatenate(cycles)


def window_features(win: np.ndarray, cycles: np.ndarray) -> np.ndarray:
    """Per sensor: last value, window mean, window std and least-squares slope; plus engine age."""
    w = win.shape[1]
    t = np.arange(w, dtype=np.float32) - (w - 1) / 2
    slope = np.einsum("nws,w->ns", win - win.mean(axis=1, keepdims=True), t) / (t**2).sum()
    return np.concatenate([win[:, -1, :], win.mean(axis=1), win.std(axis=1), slope, np.log1p(cycles)[:, None]], axis=1).astype(np.float32)


def feature_names(sensors: list[str]) -> list[str]:
    return [f"{s}_{k}" for k in ("last", "mean", "std", "slope") for s in sensors] + ["log_cycle"]


def last_cycle_mask(units: np.ndarray) -> np.ndarray:
    """True for the final row of each engine (rows are grouped by engine, cycles ascending)."""
    return np.r_[units[1:] != units[:-1], True]

"""NASA C-MAPSS turbofan run-to-failure data.

Four subsets of simulated engines (Saxena et al., PHM 2008). Each engine starts with unknown
wear and runs until failure in the training files; test files stop at some point before
failure, and RUL_FD00x.txt gives the true remaining useful life at that last cycle.

| subset | train engines | test engines | operating conditions | fault modes |
|--------|---------------|--------------|----------------------|-------------|
| FD001  | 100           | 100          | 1                    | 1 (HPC)     |
| FD002  | 260           | 259          | 6                    | 1 (HPC)     |
| FD003  | 100           | 100          | 1                    | 2 (HPC, fan)|
| FD004  | 248           | 249          | 6                    | 2 (HPC, fan)|

Columns: unit, cycle, three operating settings, 21 sensor readings.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SETTINGS = [f"op{i}" for i in range(1, 4)]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]
URLS = (
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
)
RUL_CAP = 125  # standard piecewise-linear target: early life is treated as "healthy", RUL capped


def _extract(blob: bytes, out: Path) -> bool:
    """Write every train/test/RUL text file found in the archive (or in a zip inside it)."""
    found = False
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            base = Path(name).name
            if base.lower().endswith(".zip"):
                found |= _extract(z.read(name), out)
            elif base.startswith(("train_FD", "test_FD", "RUL_FD")) and base.endswith(".txt"):
                (out / base).write_bytes(z.read(name))
                found = True
    return found


def download(out: Path = Path("data/raw"), urls=URLS, log=print) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    if all((out / f"{k}_{s}.txt").exists() for s in SUBSETS for k in ("train", "test", "RUL")):
        log(f"data already in {out}")
        return out
    for url in urls:
        try:
            log(f"downloading {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "turbofan-rul"})
            with urllib.request.urlopen(req, timeout=120) as r:
                blob = r.read()
            if _extract(blob, out):
                log(f"extracted to {out}")
                return out
        except Exception as e:  # try the next mirror
            log(f"  failed: {type(e).__name__}: {e}")
    raise SystemExit(
        "Could not download C-MAPSS. Download CMAPSSData.zip in a browser from "
        "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data and run `rul download --zip <path>`."
    )


def read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.iloc[:, : len(COLUMNS)]
    df.columns = COLUMNS
    df[["unit", "cycle"]] = df[["unit", "cycle"]].astype(int)
    return df


def add_train_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    last = df.groupby("unit")["cycle"].transform("max")
    df = df.copy()
    df["rul"] = np.minimum(last - df["cycle"], cap)
    df["rul_true"] = last - df["cycle"]
    return df


def load(subset: str, root: Path = Path("data/raw")) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """train (with capped and true RUL per row), test, and the true RUL at each test engine's last cycle."""
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}")
    train = add_train_rul(read(root / f"train_{subset}.txt"))
    test = read(root / f"test_{subset}.txt")
    rul = pd.read_csv(root / f"RUL_{subset}.txt", sep=r"\s+", header=None, engine="python").iloc[:, 0].to_numpy(dtype=float)
    if len(rul) != test["unit"].nunique():
        raise ValueError(f"{subset}: {len(rul)} RUL values for {test['unit'].nunique()} test engines")
    return train, test, rul

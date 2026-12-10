import numpy as np
import pytest

CONSTANT = {1, 5, 6, 10, 16, 18, 19}  # as in C-MAPSS: these sensors carry no signal
CENTRES = np.array([[0, 0, 100], [10, 0.25, 100], [20, 0.7, 100], [25, 0.62, 60], [35, 0.84, 100], [42, 0.84, 100]], float)


def _engine(rng, life, regimes, fault2=False):
    t = np.arange(1, life + 1)
    wear = np.exp((t - life) / (life / 4))  # slow early, fast near failure
    reg = rng.integers(0, regimes, life) if regimes > 1 else np.zeros(life, int)
    ops = CENTRES[reg] + rng.normal(0, 0.002, (life, 3))
    rows = []
    for s in range(1, 22):
        if s in CONSTANT:
            col = np.full(life, 100.0 + s)
        else:
            sign = 1 if s % 2 else -1
            gain = 2.0 if (fault2 and s % 3 == 0) else 1.0
            col = 500 + 10 * s + 60 * reg + sign * gain * 8 * wear + rng.normal(0, 0.4, life)
        rows.append(col)
    return t, ops, np.stack(rows, 1)


def write_subset(root, name, regimes, fault2, n_train, n_test, rng):
    lines_tr, lines_te, ruls = [], [], []
    for u in range(1, n_train + 1):
        t, ops, s = _engine(rng, int(rng.integers(130, 260)), regimes, fault2 and u % 2 == 0)
        lines_tr += [" ".join(map(str, [u, c, *o, *v])) + " " for c, o, v in zip(t, ops, s)]
    for u in range(1, n_test + 1):
        life = int(rng.integers(130, 260))
        t, ops, s = _engine(rng, life, regimes, fault2 and u % 2 == 0)
        cut = int(rng.integers(40, life - 5))
        lines_te += [" ".join(map(str, [u, c, *o, *v])) for c, o, v in zip(t[:cut], ops[:cut], s[:cut])]
        ruls.append(life - cut)
    (root / f"train_{name}.txt").write_text("\n".join(lines_tr) + "\n")
    (root / f"test_{name}.txt").write_text("\n".join(lines_te) + "\n")
    (root / f"RUL_{name}.txt").write_text("\n".join(map(str, ruls)) + "\n")


@pytest.fixture
def cmapss(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "data" / "raw"
    root.mkdir(parents=True)
    for name, regimes, fault2 in (("FD001", 1, False), ("FD002", 6, False), ("FD003", 1, True), ("FD004", 6, True)):
        write_subset(root, name, regimes, fault2, n_train=30, n_test=20, rng=rng)
    return root

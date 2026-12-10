"""RUL models: a linear baseline, gradient-boosted trees (with quantile versions for intervals)
and a small 1-D convolutional network on the raw sensor windows."""

from __future__ import annotations

import numpy as np


def linear():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def gbm(loss: str = "squared_error", quantile: float | None = None, seed: int = 0):
    from sklearn.ensemble import HistGradientBoostingRegressor

    kw = {"loss": loss, "max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 40,
          "l2_regularization": 1.0, "early_stopping": True, "validation_fraction": 0.1, "random_state": seed}  # fmt: skip
    if quantile is not None:
        kw.update(loss="quantile", quantile=quantile)
    return HistGradientBoostingRegressor(**kw)


class CNN:
    """1-D convolutions over time (Li et al., 2018 style), trained with MSE on capped RUL.

    Kept small on purpose so all four subsets train in minutes on a laptop CPU or Apple GPU."""

    def __init__(self, epochs: int = 25, batch: int = 256, lr: float = 1e-3, seed: int = 0, device: str | None = None, log=None):
        self.epochs, self.batch, self.lr, self.seed, self.device, self.log = epochs, batch, lr, seed, device, log
        self.net = None

    def _device(self):
        import torch

        if self.device:
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def fit(self, win: np.ndarray, y: np.ndarray, val: tuple[np.ndarray, np.ndarray] | None = None) -> CNN:
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        n_sensors = win.shape[2]
        self.net = nn.Sequential(
            nn.Conv1d(n_sensors, 32, 7, padding=3), nn.ReLU(),
            nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 1),
        )  # fmt: skip
        dev = self._device()
        self.net.to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        X = torch.tensor(win.transpose(0, 2, 1), dtype=torch.float32)
        Y = torch.tensor(y, dtype=torch.float32)[:, None] / 100.0
        best, best_state = np.inf, None
        for ep in range(self.epochs):
            self.net.train()
            order = rng.permutation(len(X))
            for b in range(0, len(order), self.batch):
                idx = order[b : b + self.batch]
                xb, yb = X[idx].to(dev), Y[idx].to(dev)
                loss = nn.functional.mse_loss(self.net(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            if val is not None:
                rmse = float(np.sqrt(np.mean((self.predict(val[0]) - val[1]) ** 2)))
                if rmse < best:
                    best, best_state = rmse, {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                if self.log and (ep + 1) % 5 == 0:
                    self.log(f"    cnn epoch {ep + 1}/{self.epochs}: validation RMSE {rmse:.2f}")
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, win: np.ndarray) -> np.ndarray:
        import torch

        self.net.eval()
        dev = next(self.net.parameters()).device
        out = []
        with torch.inference_mode():
            for b in range(0, len(win), 2048):
                xb = torch.tensor(win[b : b + 2048].transpose(0, 2, 1), dtype=torch.float32, device=dev)
                out.append(self.net(xb).float().cpu().numpy()[:, 0] * 100.0)
        return np.concatenate(out) if out else np.zeros(0)

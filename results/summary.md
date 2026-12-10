## Test RMSE / PHM08 score (lower is better)

| Subset | linear | gbm | cnn |
|---|---|---|---|
| FD001 | 15.89 / 409 | **12.58** / 258 | 17.02 / 704 |
| FD002 | 16.13 / 1059 | **13.56** / 875 | 18.77 / 1975 |
| FD003 | 17.09 / 833 | **13.05** / 328 | 25.36 / 13660 |
| FD004 | 18.98 / 1742 | **14.11** / 918 | 20.24 / 2006 |

## 90% prediction intervals on the test engines

| Subset | Best model | Split conformal: ± cycles, coverage | Adaptive (CQR): mean width, coverage |
|---|---|---|---|
| FD001 | gbm | ±19.9, 90.0% | 45.5, 87.0% |
| FD002 | gbm | ±23.6, 89.2% | 43.9, 90.3% |
| FD003 | gbm | ±22.3, 89.0% | 43.5, 88.0% |
| FD004 | gbm | ±24.5, 91.5% | 52.4, 85.1% |

## Maintenance rule: pull an engine when its estimate is ≤ 30 cycles

| Subset | Engines due | Rule on | Missed failures | Early pulls | Mean life left when pulled |
|---|---|---|---|---|---|
| FD001 | 25 | point estimate | 4 | 0 | 16.2 |
| FD001 | 25 | conformal lower bound | 0 | 5 | 22.3 |
| FD001 | 25 | cqr lower bound | 0 | 2 | 19.1 |
| FD002 | 61 | point estimate | 2 | 2 | 13.4 |
| FD002 | 61 | conformal lower bound | 0 | 29 | 22.6 |
| FD002 | 61 | cqr lower bound | 0 | 10 | 16.8 |
| FD003 | 20 | point estimate | 1 | 2 | 17.5 |
| FD003 | 20 | conformal lower bound | 0 | 10 | 26.4 |
| FD003 | 20 | cqr lower bound | 0 | 2 | 18.0 |
| FD004 | 53 | point estimate | 6 | 3 | 14.7 |
| FD004 | 53 | conformal lower bound | 0 | 28 | 24.6 |
| FD004 | 53 | cqr lower bound | 1 | 16 | 20.9 |

## Drift: a model trained on FD001, served on other subsets

| Served on | Domain-classifier AUC | Mean PSI | RMSE | Interval coverage |
|---|---|---|---|---|
| FD001 (same as training) | 0.928 | 0.269 | 12.58 | 90.0% |
| FD003 | 0.973 | 0.770 | 20.03 | 62.0% |
| FD002 | 1.000 | 3.185 | 34.15 | 34.0% |

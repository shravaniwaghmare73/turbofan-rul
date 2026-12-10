# turbofan-rul

How many flights does this engine have left, how sure are we, and when should it come off the wing?

This project predicts the **remaining useful life (RUL)** of turbofan engines from NASA's C-MAPSS run-to-failure simulations. It wraps the prediction in what a maintenance decision actually needs:
- prediction intervals with a coverage guarantee;
- a maintenance rule judged on missed failures against early removals;
- a drift monitor that notices when the incoming data no longer looks like the training data, which is exactly when those guarantees stop holding.

## Data

[C-MAPSS](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) (Saxena, Goebel, Simon and Eklund, PHM 2008) is the standard prognostics benchmark. Each engine starts with unknown manufacturing wear and degrades until failure. The training files run to failure; the test files stop at an unknown point, and the true remaining life at that point is given separately.

| Subset | Train / test engines | Operating conditions | Fault modes |
|---|---|---|---|
| FD001 | 100 / 100 | 1 | HPC degradation |
| FD002 | 260 / 259 | 6 | HPC degradation |
| FD003 | 100 / 100 | 1 | HPC + fan degradation |
| FD004 | 249 / 248 | 6 | HPC + fan degradation |

## Method

**Normalising by operating regime.** In FD002 and FD004, sensor readings jump with the flight regime (altitude, Mach number, throttle) far more than they drift with wear. The three operating settings are clustered into regimes, and each reading is standardised with its own regime's statistics. Sensors with no variation within a regime are dropped. The target is the usual piecewise-linear RUL, capped at 125 cycles, since early-life wear is invisible in the sensors.

**Models**, compared on every subset:
- `linear`: ridge regression on window features.
- `gbm`: gradient-boosted trees on the same features. For each of the informative sensors, a 30-cycle window gives the last value, mean, standard deviation and least-squares slope; engine age is added.
- `cnn`: a 1-D convolutional network on the raw 30-cycle sensor windows.

Engines are split whole into fit, validation and **calibration** sets, so no engine appears in two of them.

**Prediction intervals.** Two kinds are built from the calibration engines, and their coverage is checked on the official test engines:
- **Split conformal**: a fixed ± band from calibration residuals. It covers the truth with probability at least 90% when new engines resemble the calibration ones.
- **Conformalised quantile regression** (CQR; Romano et al., 2019): gradient-boosted 5% and 95% quantiles, corrected on the calibration engines, giving intervals whose width adapts to each engine.

**Maintenance rule.** Pull an engine when its estimate falls to 30 cycles or fewer. The rule is applied three ways: to the point prediction, to the conformal lower bound, and to the CQR lower bound. Each is scored against the true remaining life on two counts: **missed failures** (engines that were due but left flying) and **early pulls** (engines removed with more than 30 cycles left).

**Drift.** A model trained on FD001 is served on:
- FD001's own test engines (no drift);
- FD003 (same conditions, plus a new fault mode);
- FD002 (six operating regimes it has never seen).

Two monitors that need no labels are compared with what actually happened to error and interval coverage:
- a domain classifier's AUC at telling new sensor data from training data (0.5 = indistinguishable);
- the population stability index (PSI) of each sensor.

**Metrics.** RMSE against the true RUL capped at 125, the usual convention. The PHM08 score is asymmetric and penalises late predictions (the engine fails before it is pulled) more than early ones.

## Results

Run on a MacBook, all four subsets in about 3 minutes. The tables are from `results/summary.md`.

**Accuracy** on the official test engines (RMSE in cycles / PHM08 score; lower is better):

| Subset | linear | gbm | cnn |
|---|---|---|---|
| FD001 | 15.89 / 409 | **12.58 / 258** | 17.02 / 704 |
| FD002 | 16.13 / 1,059 | **13.56 / 875** | 18.77 / 1,975 |
| FD003 | 17.09 / 833 | **13.05 / 328** | 25.36 / 13,660 |
| FD004 | 18.98 / 1,742 | **14.11 / 918** | 20.24 / 2,006 |

![predictions](docs/predictions.png)

**90% prediction intervals** for the best model (`gbm`), checked on the test engines:

| Subset | Split conformal: half-width, coverage | Adaptive (CQR): mean width, coverage |
|---|---|---|
| FD001 | ±19.9 cycles, 90.0% | 45.5 cycles, 87.0% |
| FD002 | ±23.6, 89.2% | 43.9, 90.3% |
| FD003 | ±22.3, 89.0% | 43.5, 88.0% |
| FD004 | ±24.5, 91.5% | 52.4, 85.1% |

**Maintenance rule**: pull an engine when its estimate is 30 cycles or fewer, judged against its true remaining life.

| Subset (engines due) | Rule applied to | Missed failures | Early pulls | Mean life left when pulled |
|---|---|---|---|---|
| FD001 (25 due) | point estimate | 4 | 0 | 16.2 |
| | conformal lower bound | **0** | 5 | 22.3 |
| | CQR lower bound | **0** | **2** | 19.1 |
| FD002 (61 due) | point estimate | 2 | 2 | 13.4 |
| | conformal lower bound | **0** | 29 | 22.6 |
| | CQR lower bound | **0** | **10** | 16.8 |
| FD003 (20 due) | point estimate | 1 | 2 | 17.5 |
| | conformal lower bound | **0** | 10 | 26.4 |
| | CQR lower bound | **0** | **2** | 18.0 |
| FD004 (53 due) | point estimate | 6 | 3 | 14.7 |
| | conformal lower bound | **0** | 28 | 24.6 |
| | CQR lower bound | 1 | **16** | 20.9 |

**Drift**: a `gbm` model trained, normalised and calibrated on FD001, then served on other subsets.

| Served on | Domain-classifier AUC | Mean PSI | RMSE | 90% interval coverage |
|---|---|---|---|---|
| FD001 test engines (no drift) | 0.928 | 0.27 | 12.58 | 90.0% |
| FD003 (new fault mode) | 0.973 | 0.77 | 20.03 | **62.0%** |
| FD002 (six unseen regimes) | 1.000 | 3.19 | 34.15 | **34.0%** |

![drift](docs/drift.png)

What the run shows:
- **Gradient-boosted trees on window features win on every subset** (RMSE 12.6–14.1). Regime normalisation keeps FD002 and FD004, with their six operating conditions, almost as accurate as the single-condition subsets.
- **The small CNN underperforms**, by a wide margin on FD003. Its validation error rose after the first epochs on FD001 and FD003, a sign of overfitting with this little data and no tuning. It is kept as an honest baseline rather than tuned until it wins.
- **Split-conformal intervals held their promise.** Coverage was 89.0–91.5% against a 90% target, on test engines the model never saw. The adaptive CQR intervals came out a little under target on FD001 and FD004 (87%, 85%). Calibration uses every cycle of the held-out engines, while the test set has one cut-off point per engine, so the two are only approximately exchangeable.
- **Intervals change the maintenance decision.** Acting on the point estimate misses 1–6 failing engines per subset. Acting on the lower end of the interval misses none (one on FD004 with CQR). The fixed-width conformal band pays for that with many early pulls (29 on FD002). The adaptive CQR band, narrower on healthy engines, catches the same failures with far fewer early pulls: 10 instead of 29 on FD002, 2 instead of 10 on FD003.
- **Interval coverage breaks under drift, and input-only monitors see it.** On a new fault mode (FD003) coverage falls to 62%, and on unseen operating regimes (FD002) to 34%, with error up 1.6 and 2.7 times. Mean PSI rises with the damage: 0.27, then 0.77, then 3.19. The domain classifier separates even FD001's own test engines from its training engines (AUC 0.93). That is because test trajectories stop early and so contain fewer end-of-life cycles. Its reference data should be chosen to match what is served, which is why PSI is the clearer signal here.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q          # offline: synthetic C-MAPSS-like engines, the whole pipeline end to end
rul all                      # download, train/calibrate/test on FD001-FD004, drift experiment, report
```

Or step by step: `rul download`, `rul eval`, `rul drift`, `rul report`. The whole run takes a few minutes on a laptop.

If the NASA download is blocked on your network, download `CMAPSSData.zip` from the [NASA data portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) in a browser and run `rul download --zip path/to/CMAPSSData.zip`.

## Layout

```
src/rul/
  data.py       download (two mirrors, nested archives), parsing, RUL labels
  features.py   regime clustering and normalisation, sensor selection, sliding windows and features
  models.py     ridge, gradient-boosted trees (and quantile versions), 1-D CNN
  metrics.py    RMSE, PHM08 score, split conformal and CQR, maintenance rule, PSI, domain-classifier AUC
  evaluate.py   per-subset train / calibrate / test, and the drift experiment
  report.py     tables and charts
  cli.py        rul command
```

## Limitations

- **The data is simulated.** C-MAPSS engines degrade smoothly and sensor noise is well behaved, so real fleets would need re-validation.
- **The coverage guarantee is marginal.** It holds on average over engines, not for each individual engine.
- **The guarantee needs the test engines to resemble the calibration engines.** The drift experiment shows what happens when they don't.
- **The maintenance horizon (30 cycles) is illustrative.** A real one comes from lead times and the cost of a failure.

## Licence

MIT. C-MAPSS is a NASA dataset, downloaded at run time.

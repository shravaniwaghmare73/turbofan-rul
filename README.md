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
| FD004 | 248 / 249 | 6 | HPC + fan degradation |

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

<!-- results go here after the run -->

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

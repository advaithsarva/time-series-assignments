# time-series-assignments

Code for my Applied Time Series Analysis assignments and case study. Each script
makes the figures and printed numbers used in the written answers.

The PBL (next-day PM2.5 forecasting, LSTM vs baselines) is its own repo:
[air-quality-multivariate-forecasting](https://github.com/advaithsarva/air-quality-multivariate-forecasting)

## What's here

| Folder | Script | Question |
|---|---|---|
| `assignment1/` | `generate_stationarity_demo.py` | Q1: ADF and KPSS before and after differencing, ACF/PACF |
| | `generate_walkforward_diagram.py` | Q3: walk-forward (expanding window) validation |
| | `generate_sarima_demo.py` | Q4: two SARIMA models compared on AIC/BIC |
| `assignment2/` | `generate_lstm_figures.py` | Q1: LSTM loss curve and forecast vs actual |
| | `generate_mfcc_demo.py` | Q2: MFCC + delta + delta-delta features (39-dim) |
| | `generate_garch_figure.py` | Q3: GARCH(1,1) simulation, volatility clustering |
| `case_study/` | `case_study_analysis.py` | Monthly retail sales: stationarity, SARIMA selection, residual checks, walk-forward error, 6-month forecast |

Assignment 1 Q2 and Assignment 2 Q3(b) are numerical and were solved by hand, so
there is no code for them.

Each folder has a `figures/` folder with the output already saved. The case study
also saves its numbers to `results.json`.

## Running

```bash
pip install -r requirements.txt
python assignment1/generate_sarima_demo.py
python case_study/case_study_analysis.py
```

All data is simulated with a fixed seed, so the numbers come out the same every
run. The one exception is `assignment2/generate_lstm_figures.py`, which uses the
real Beijing PM2.5 data from the PBL repo. Clone that repo next to this one, or
point `AQ_REPO` at it:

```bash
git clone https://github.com/advaithsarva/air-quality-multivariate-forecasting ../air-quality-multivariate-forecasting
python assignment2/generate_lstm_figures.py
```

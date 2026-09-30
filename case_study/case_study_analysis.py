# -*- coding: utf-8 -*-
"""Case study: forecasting monthly retail sales with classical methods.

no dataset came with the brief, so this makes a synthetic 60-month series
(fixed seed) with the properties the brief describes: mild upward trend,
yearly seasonality, ~3% missing, holiday and promo flags. then it runs the
7 tasks on it with statsmodels. all numbers in the report come from this
script's output (results.json).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from statsmodels.stats.diagnostic import het_arch

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chart_style
chart_style.apply_style()

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
RESULTS_PATH = os.path.join(HERE, "results.json")

rng = np.random.default_rng(42)
N = 60
dates = pd.date_range("2020-01-01", periods=N, freq="MS")

# ---- 1. Synthetic data generation (documented, not real retail data) ----
t = np.arange(N)
trend = 80 + 0.9 * t  # mild upward trend, lakhs INR
seasonal = 12 * np.sin(2 * np.pi * (t % 12) / 12 - np.pi / 2) + 6 * (
    (t % 12 >= 9).astype(float)  # Oct-Dec festive/holiday bump
)
noise = rng.normal(0, 4.5, N)
sales_true = trend + seasonal + noise

holiday_flag = ((t % 12 == 9) | (t % 12 == 10) | (t % 12 == 11)).astype(int)
promo_flag = rng.binomial(1, 0.25, N)
sales_true = sales_true + promo_flag * rng.normal(5, 1.5, N)

df = pd.DataFrame({"date": dates, "sales": sales_true,
                    "holiday": holiday_flag, "promo": promo_flag})

# ~3% missing (2 of 60), reporting delays -> not missing-at-random near
# year boundaries specifically; pick 2 arbitrary non-adjacent months
missing_idx = rng.choice(np.arange(5, N - 5), size=2, replace=False)
df.loc[missing_idx, "sales"] = np.nan
n_missing = df["sales"].isna().sum()

# ---- Task 1: Data preparation ----
# Seasonal linear interpolation: fill using the mean of the same
# calendar month in adjacent years, falling back to linear interpolation
# where that's unavailable. Justified over a plain mean-fill because the
# series has both trend and strong seasonality; a flat mean-fill would
# distort exactly the pattern the model needs to learn.
df["month"] = df["date"].dt.month
month_means = df.groupby("month")["sales"].transform("mean")
df["sales_imputed"] = df["sales"].fillna(month_means)
df["sales_imputed"] = df["sales_imputed"].interpolate()

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(df["date"], df["sales_imputed"], marker="o", ms=3, lw=1.2, color=chart_style.BLUE)
ax.scatter(df.loc[missing_idx, "date"], df.loc[missing_idx, "sales_imputed"],
           color=chart_style.ORANGE, zorder=5, label="imputed", s=30)
ax.set_xlabel("Month")
ax.set_ylabel("Monthly sales (₹ lakhs)")
ax.set_title("Monthly retail sales, Jan 2020–Dec 2024")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "01_raw_series.png"), dpi=150)
plt.close(fig)

series = df.set_index("date")["sales_imputed"]
series.index.freq = "MS"

# ---- Task 2: Stationarity assessment ----
adf_raw = adfuller(series, autolag="AIC")
kpss_raw = kpss(series, regression="c", nlags="auto")

series_d1 = series.diff().dropna()
adf_d1 = adfuller(series_d1, autolag="AIC")
kpss_d1 = kpss(series_d1, regression="c", nlags="auto")

series_d1_s12 = series_d1.diff(12).dropna()
adf_d1_s12 = adfuller(series_d1_s12, autolag="AIC")

# ---- Task 3: ACF/PACF ----
acf_vals = acf(series_d1, nlags=24, fft=True)
pacf_vals = pacf(series_d1, nlags=24, method="ywm")

fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
axes[0].stem(range(len(acf_vals)), acf_vals)
axes[0].axhline(0, color="black", lw=0.8)
axes[0].set_title("ACF (first-differenced)")
axes[0].set_xlabel("Lag (months)")
axes[0].set_ylabel("Correlation")
axes[1].stem(range(len(pacf_vals)), pacf_vals)
axes[1].axhline(0, color="black", lw=0.8)
axes[1].set_title("PACF (first-differenced)")
axes[1].set_xlabel("Lag (months)")
axes[1].set_ylabel("Partial correlation")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "02_acf_pacf.png"), dpi=150)
plt.close(fig)

# ---- Task 4: Model identification & estimation ----
train = series.iloc[:-12]
test = series.iloc[-12:]

candidates = {}
arima_110 = ARIMA(train, order=(1, 1, 0)).fit()
candidates["ARIMA(1,1,0)"] = arima_110
sarima_110_110_12 = SARIMAX(train, order=(1, 1, 0), seasonal_order=(1, 1, 0, 12)).fit(disp=False)
candidates["SARIMA(1,1,0)(1,1,0)12"] = sarima_110_110_12
sarima_111_111_12 = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)).fit(disp=False)
candidates["SARIMA(1,1,1)(1,1,1)12"] = sarima_111_111_12

model_comparison = {
    name: {"aic": float(m.aic), "bic": float(m.bic)}
    for name, m in candidates.items()
}
best_name = min(model_comparison, key=lambda k: model_comparison[k]["bic"])
best_model = candidates[best_name]
ORDERS = {
    "ARIMA(1,1,0)": ((1, 1, 0), (0, 0, 0, 0)),
    "SARIMA(1,1,0)(1,1,0)12": ((1, 1, 0), (1, 1, 0, 12)),
    "SARIMA(1,1,1)(1,1,1)12": ((1, 1, 1), (1, 1, 1, 12)),
}
best_order, best_seasonal = ORDERS[best_name]

# ---- Task 5: Residual diagnostics on the best model ----
# The first d + D*s residuals are start-up values of the differencing
# (e.g. 69 and -42 lakhs), not model errors, so diagnostics skip them.
burn_in = best_order[1] + best_seasonal[1] * best_seasonal[3]
resid = best_model.resid.iloc[burn_in:].dropna()
lb = acorr_ljungbox(resid, lags=[12], return_df=True)
jb_stat, jb_p, skew, kurt = jarque_bera(resid)
try:
    arch_stat, arch_p, _, _ = het_arch(resid, nlags=6)
except Exception:
    arch_stat, arch_p = float("nan"), float("nan")

fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
axes[0].plot(resid.index, resid.values, color=chart_style.BLUE, lw=1)
axes[0].axhline(0, color="#999", lw=0.8)
axes[0].set_title(f"Residuals ({best_name})")
import matplotlib.dates as mdates
axes[0].xaxis.set_major_locator(mdates.YearLocator())
axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Residual (₹ lakhs)")
axes[1].hist(resid.values, bins=12, color=chart_style.BLUE, edgecolor="white")
axes[1].set_title("Residual distribution")
axes[1].set_xlabel("Residual (₹ lakhs)")
axes[1].set_ylabel("Count")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "03_residual_diagnostics.png"), dpi=150)
plt.close(fig)

# ---- Task 6: Walk-forward validation (last 12 months) + 6-month forecast ----
# Rolling-origin: refit on an expanding window ending at each point in the
# last 12 months, forecast 1 step ahead only -- never touches future data.
wf_actuals, wf_preds, wf_naive = [], [], []
for i in range(12):
    origin_end = len(series) - 12 + i
    train_wf = series.iloc[:origin_end]
    m = SARIMAX(train_wf, order=best_order, seasonal_order=best_seasonal).fit(disp=False)
    pred = m.forecast(steps=1)
    wf_actuals.append(series.iloc[origin_end])
    wf_preds.append(float(pred.iloc[0]))
    wf_naive.append(float(series.iloc[origin_end - 12]))  # seasonal naive: same month last year

wf_actuals = np.array(wf_actuals)
wf_preds = np.array(wf_preds)
mae = float(np.mean(np.abs(wf_actuals - wf_preds)))
rmse = float(np.sqrt(np.mean((wf_actuals - wf_preds) ** 2)))
mape = float(np.mean(np.abs((wf_actuals - wf_preds) / wf_actuals)) * 100)
naive_mae = float(np.mean(np.abs(wf_actuals - np.array(wf_naive))))

# Final 6-month-ahead forecast, refit on the FULL series (all 60 months),
# using the same order selected above.
final_model = SARIMAX(series, order=best_order, seasonal_order=best_seasonal).fit(disp=False)
fc = final_model.get_forecast(steps=6)
fc_mean = fc.predicted_mean
fc_ci = fc.conf_int(alpha=0.05)
future_dates = pd.date_range(series.index[-1] + pd.DateOffset(months=1), periods=6, freq="MS")

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(series.index, series.values, label="observed", color=chart_style.BLUE, lw=1.2)
test_idx = series.index[-12:]
ax.plot(test_idx, wf_preds, label="walk-forward 1-step forecasts", color=chart_style.GREEN, lw=1.2, ls="--")
ax.plot(future_dates, fc_mean.values, label="6-month forecast", color=chart_style.ORANGE, lw=1.6, marker="o", ms=3)
ax.fill_between(future_dates, fc_ci.iloc[:, 0], fc_ci.iloc[:, 1], color=chart_style.ORANGE, alpha=0.18, label="95% CI")
ax.set_xlabel("Month")
ax.set_ylabel("Monthly sales (₹ lakhs)")
ax.set_title("6-month-ahead forecast with 95% confidence interval")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "04_forecast.png"), dpi=150)
plt.close(fig)

results = {
    "n_observations": N,
    "n_missing": int(n_missing),
    "missing_pct": round(100 * n_missing / N, 2),
    "adf_raw": {"stat": float(adf_raw[0]), "pvalue": float(adf_raw[1])},
    "kpss_raw": {"stat": float(kpss_raw[0]), "pvalue": float(kpss_raw[1])},
    "adf_diff1": {"stat": float(adf_d1[0]), "pvalue": float(adf_d1[1])},
    "kpss_diff1": {"stat": float(kpss_d1[0]), "pvalue": float(kpss_d1[1])},
    "adf_diff1_seasonal12": {"stat": float(adf_d1_s12[0]), "pvalue": float(adf_d1_s12[1])},
    "model_comparison": model_comparison,
    "best_model": best_name,
    "ljung_box_lag12": {"stat": float(lb["lb_stat"].iloc[0]), "pvalue": float(lb["lb_pvalue"].iloc[0])},
    "jarque_bera": {"stat": float(jb_stat), "pvalue": float(jb_p)},
    "arch_test": {"stat": float(arch_stat), "pvalue": float(arch_p)},
    "walk_forward": {"model": best_name, "mae": round(mae, 3), "rmse": round(rmse, 3),
                     "mape_pct": round(mape, 3), "seasonal_naive_mae": round(naive_mae, 3)},
    "forecast_6month": [
        {"month": str(d.date()), "point": round(float(v), 2),
         "ci_low": round(float(lo), 2), "ci_high": round(float(hi), 2)}
        for d, v, lo, hi in zip(future_dates, fc_mean.values, fc_ci.iloc[:, 0], fc_ci.iloc[:, 1])
    ],
}

with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(f"missing months: {n_missing} of {N} ({100 * n_missing / N:.2f}%), filled with same-month mean")
print(f"ADF raw: stat={adf_raw[0]:.3f} p={adf_raw[1]:.3f} | KPSS raw: stat={kpss_raw[0]:.3f} p={kpss_raw[1]:.2f}")
print(f"ADF d=1: stat={adf_d1[0]:.3f} p={adf_d1[1]:.1e} | KPSS d=1: stat={kpss_d1[0]:.3f} p={kpss_d1[1]:.2f}")
for name, v in model_comparison.items():
    print(f"{name:24s} AIC={v['aic']:7.2f}  BIC={v['bic']:7.2f}")
print(f"best by BIC: {best_name}")
print(f"residuals after {burn_in}-month start-up: n={len(resid)}")
print(f"Ljung-Box(12) p={lb['lb_pvalue'].iloc[0]:.3f} | Jarque-Bera p={jb_p:.1e} | ARCH-LM(6) p={arch_p:.3f}")
print(f"walk-forward (12 x 1-step): MAE={mae:.2f} RMSE={rmse:.2f} MAPE={mape:.2f}% | seasonal-naive MAE={naive_mae:.2f}")
for d, v, lo, hi in zip(future_dates, fc_mean.values, fc_ci.iloc[:, 0], fc_ci.iloc[:, 1]):
    print(f"  {d:%Y-%m}: {v:6.2f}  [{lo:6.2f}, {hi:6.2f}]")


def demo():
    # quick sanity check on the saved results
    assert os.path.exists(RESULTS_PATH)
    assert results["walk_forward"]["mae"] >= 0
    assert results["walk_forward"]["rmse"] >= 0
    assert len(results["forecast_6month"]) == 6
    assert results["best_model"] in model_comparison
    print("demo() OK")


if __name__ == "__main__":
    demo()

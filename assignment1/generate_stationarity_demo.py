# A1 Q1 - ADF/KPSS on a simulated random walk with drift, before and after differencing
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chart_style
chart_style.apply_style()

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

rng = np.random.default_rng(42)
N = 240  # 20 years of monthly data
drift = 0.6
noise = rng.normal(0, 3, N)
series = np.cumsum(drift + noise) + 100  # random walk with drift -> unit root

diffed = np.diff(series)

adf_raw = adfuller(series, autolag="AIC")
adf_diff = adfuller(diffed, autolag="AIC")
kpss_raw = kpss(series, regression="c", nlags="auto")
kpss_diff = kpss(diffed, regression="c", nlags="auto")

print(f"ADF on raw series:        stat={adf_raw[0]:.3f}, p={adf_raw[1]:.4f}")
print(f"ADF on differenced series: stat={adf_diff[0]:.3f}, p={adf_diff[1]:.4f}")
print(f"KPSS on raw series:        stat={kpss_raw[0]:.3f}, p={kpss_raw[1]:.4f}")
print(f"KPSS on differenced series: stat={kpss_diff[0]:.3f}, p={kpss_diff[1]:.4f}")

fig, ax = plt.subplots(figsize=(6.5, 3))
ax.plot(series, color=chart_style.BLUE, linewidth=1.8)
trend = drift * np.arange(N) + series[0]
ax.plot(trend, color=chart_style.MUTED, linestyle=":", linewidth=1.2, label="Drift trend")
ax.set_title("Simulated monthly series: rising level (random walk with drift)")
ax.set_xlabel("Month")
ax.set_ylabel("Value")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_q1_series.png"), dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(8, 3))
plot_acf(series, ax=axes[0], lags=24, title="ACF (raw series)")
plot_pacf(series, ax=axes[1], lags=24, method="ywm", title="PACF (raw series)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_q1_acf_pacf.png"), dpi=150)
plt.close()

print("wrote fig_q1_series.png and fig_q1_acf_pacf.png")

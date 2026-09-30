# A1 Q4 - fit both SARIMA models and compare AIC/BIC
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chart_style
chart_style.apply_style()

warnings.filterwarnings("ignore")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

rng = np.random.default_rng(7)
N = 180  # 15 years monthly
t = np.arange(N)
trend = 0.4 * t
seasonal = 8 * np.sin(2 * np.pi * t / 12)
noise = rng.normal(0, 2, N)
series = 100 + trend + seasonal + np.cumsum(noise * 0.3)

model_full = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                     enforce_stationarity=False, enforce_invertibility=False)
fit_full = model_full.fit(disp=False)

model_simple = SARIMAX(series, order=(1, 1, 0), seasonal_order=(1, 1, 0, 12),
                       enforce_stationarity=False, enforce_invertibility=False)
fit_simple = model_simple.fit(disp=False)

print(f"SARIMA(1,1,1)(1,1,1)_12: AIC={fit_full.aic:.2f}, BIC={fit_full.bic:.2f}, "
      f"loglik={fit_full.llf:.2f}, params={fit_full.params.shape[0]}")
print(f"SARIMA(1,1,0)(1,1,0)_12: AIC={fit_simple.aic:.2f}, BIC={fit_simple.bic:.2f}, "
      f"loglik={fit_simple.llf:.2f}, params={fit_simple.params.shape[0]}")

fig, ax = plt.subplots(figsize=(6.5, 3))
ax.plot(series, color=chart_style.BLUE, linewidth=1.6, label="Simulated series")
ax.set_title("Simulated monthly series with trend + yearly seasonality")
ax.set_xlabel("Month")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_q4_sarima_series.png"), dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(6.5, 3))
models = ["SARIMA(1,1,1)\n(1,1,1)_12", "SARIMA(1,1,0)\n(1,1,0)_12"]
aics = [fit_full.aic, fit_simple.aic]
bics = [fit_full.bic, fit_simple.bic]
bars0 = axes[0].bar(models, aics, color=[chart_style.BLUE, chart_style.ORANGE])
axes[0].set_title("AIC (lower is better)")
chart_style.annotate_bars(axes[0], bars0, fmt="{:.1f}")
bars1 = axes[1].bar(models, bics, color=[chart_style.BLUE, chart_style.ORANGE])
axes[1].set_title("BIC (lower is better)")
chart_style.annotate_bars(axes[1], bars1, fmt="{:.1f}")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_q4_aic_bic.png"), dpi=150)
plt.close()

print("wrote fig_q4_sarima_series.png and fig_q4_aic_bic.png")

# A2 Q3 - simulate GARCH(1,1) with the params from the question
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chart_style
chart_style.apply_style()

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

rng = np.random.default_rng(42)
OMEGA, ALPHA, BETA = 0.02, 0.10, 0.85
N = 500

sigma2 = np.empty(N)
eps = np.empty(N)
sigma2[0] = OMEGA / (1 - ALPHA - BETA)  # unconditional variance
eps[0] = rng.normal(0, np.sqrt(sigma2[0]))
for t in range(1, N):
    sigma2[t] = OMEGA + ALPHA * eps[t - 1] ** 2 + BETA * sigma2[t - 1]
    eps[t] = rng.normal(0, np.sqrt(sigma2[t]))

price = 100 * np.exp(np.cumsum(eps) / 100)

fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True)
axes[0].plot(price, color=chart_style.BLUE, linewidth=1.6)
axes[0].set_ylabel("Simulated price")
axes[0].set_title("GARCH(1,1) simulation (omega=0.02, alpha=0.10, beta=0.85)")
axes[1].plot(eps, color=chart_style.RED, linewidth=0.9)
axes[1].axhline(0, color=chart_style.MUTED, linewidth=0.8)
axes[1].fill_between(range(N), eps, 0, color=chart_style.RED, alpha=0.15)
axes[1].set_ylabel("Log return")
axes[1].set_xlabel("Day")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_garch_simulation.png"), dpi=150)
plt.close()
print("wrote fig_garch_simulation.png")
print(f"realised volatility clustering check: return std in first half={eps[:N//2].std():.3f}, second half={eps[N//2:].std():.3f}")

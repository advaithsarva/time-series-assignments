# A2 Q1 - loss curve + forecast plot for the LSTM from the PBL repo (last fold)
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chart_style
chart_style.apply_style()

# needs the PBL repo cloned next to this one (or set AQ_REPO)
REPO = os.environ.get("AQ_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "air-quality-multivariate-forecasting"))
sys.path.insert(0, REPO)
os.chdir(REPO)

from pipeline import build_dataset
from model import make_folds, make_windows, LSTMForecaster, TEST_DAYS, SEED

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

LOOKBACK, HIDDEN, LR, EPOCHS = 14, 32, 1e-3, 40


def main():
    feats, feature_cols = build_dataset()
    X = feats[feature_cols].values.astype(np.float32)
    y = feats["target_next"].values.astype(np.float32)
    folds = make_folds(len(feats))
    test_start, test_end = folds[-1]  # most recent fold

    X_train, y_train = X[:test_start], y[:test_start]
    X_test, y_test = X[test_start:test_end], y[test_start:test_end]

    torch.manual_seed(SEED)
    x_scaler = StandardScaler().fit(X_train)
    Xtr = x_scaler.transform(X_train)
    Xte = x_scaler.transform(X_test)
    y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
    ytr_s = y_scaler.transform(y_train.reshape(-1, 1)).ravel()

    Xtr_w, ytr_w = make_windows(Xtr, ytr_s, LOOKBACK)
    Xte_full = np.concatenate([Xtr[-LOOKBACK:], Xte])
    yte_full = np.concatenate([y_train[-LOOKBACK:], y_test])
    Xte_w, yte_w = make_windows(Xte_full, yte_full, LOOKBACK)
    Xte_w, yte_w = Xte_w[-len(y_test):], yte_w[-len(y_test):]

    model = LSTMForecaster(X_train.shape[1], HIDDEN)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    Xtr_t = torch.tensor(Xtr_w, dtype=torch.float32)
    ytr_t = torch.tensor(ytr_w, dtype=torch.float32)

    loss_history = []
    for _ in range(EPOCHS):
        model.train()
        opt.zero_grad()
        pred = model(Xtr_t)
        loss = loss_fn(pred, ytr_t)
        loss.backward()
        opt.step()
        loss_history.append(loss.item())

    model.eval()
    with torch.no_grad():
        pred_s = model(torch.tensor(Xte_w, dtype=torch.float32)).numpy()
    pred = y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()

    # loss curve
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(range(1, EPOCHS + 1), loss_history, color=chart_style.BLUE, linewidth=2)
    ax.fill_between(range(1, EPOCHS + 1), loss_history, color=chart_style.BLUE, alpha=0.08)
    ax.scatter([EPOCHS], [loss_history[-1]], color=chart_style.BLUE, zorder=5, s=30)
    ax.annotate(f"{loss_history[-1]:.3f}", (EPOCHS, loss_history[-1]),
                textcoords="offset points", xytext=(-8, 10), ha="right", fontsize=9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training MSE loss (scaled target)")
    ax.set_title("LSTM training loss — most recent walk-forward fold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_lstm_loss_curve.png"), dpi=150)
    plt.close()

    # forecast vs actual
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    x = range(len(yte_w))
    ax.plot(x, yte_w, label="Actual PM2.5", color=chart_style.INK, linewidth=2)
    ax.plot(x, pred, label="LSTM forecast", color=chart_style.ORANGE, linewidth=2, linestyle="--")
    ax.fill_between(x, yte_w, pred, color=chart_style.ORANGE, alpha=0.15, label="Forecast error")
    ax.set_xlabel("Held-out day (most recent fold)")
    ax.set_ylabel("Daily mean PM2.5")
    ax.set_title("Next-day PM2.5 forecast vs. actual, held-out fold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_lstm_forecast_vs_actual.png"), dpi=150)
    plt.close()

    final_mae = float(np.mean(np.abs(yte_w - pred)))
    print(f"final training loss: {loss_history[-1]:.4f}")
    print(f"held-out fold MAE (this illustrative run): {final_mae:.3f}")
    print("wrote fig_lstm_loss_curve.png and fig_lstm_forecast_vs_actual.png")


if __name__ == "__main__":
    main()

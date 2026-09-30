# A1 Q3 - walk forward validation diagram
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chart_style
chart_style.apply_style()

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

N_ROWS = 200
N_FOLDS = 4
TEST_SIZE = 20


def make_folds(n_rows, n_folds, test_size):
    folds = []
    last_test_end = n_rows
    for i in range(n_folds):
        test_end = last_test_end - i * test_size
        test_start = test_end - test_size
        if test_start <= 40:
            break
        folds.append((test_start, test_end))
    return list(reversed(folds))


folds = make_folds(N_ROWS, N_FOLDS, TEST_SIZE)

fig, ax = plt.subplots(figsize=(7, 2.8))
for i, (test_start, test_end) in enumerate(folds):
    ax.barh(i, test_start, left=0, color=chart_style.BLUE,
            label="Train (expanding)" if i == 0 else None)
    ax.barh(i, test_end - test_start, left=test_start, color=chart_style.ORANGE,
            label=f"Test ({TEST_SIZE} days)" if i == 0 else None)
    ax.annotate(f"{test_start} rows", (test_start / 2, i), ha="center", va="center",
                fontsize=8, color="white")
ax.set_yticks(range(len(folds)))
ax.set_yticklabels([f"Fold {i+1}" for i in range(len(folds))])
ax.set_xlabel("Time (row index)")
ax.set_title("Walk-forward (expanding-window) validation: train always precedes test")
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_q3_walkforward.png"), dpi=150)
plt.close()
print("wrote fig_q3_walkforward.png")

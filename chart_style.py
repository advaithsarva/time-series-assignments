# shared plot style so all the figures look the same
import matplotlib.pyplot as plt
from cycler import cycler

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
               "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = CATEGORICAL
GRIDLINE = "#e1e0d9"
MUTED = "#898781"
INK = "#0b0b0b"


def apply_style():
    plt.rcParams.update({
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "axes.prop_cycle": cycler(color=CATEGORICAL),
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.grid": True,
        "grid.color": GRIDLINE,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.frameon": False,
    })


def annotate_bars(ax, bars, fmt="{:.2f}", color=None):
    # value label on top of each bar
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, 3),
                    ha="center", va="bottom", fontsize=8.5, color=color or INK)

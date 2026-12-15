"""Draw the figures and tables from results/results.json."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "results.json").read_text())
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, REF, LIGHTBLUE = "#191919", "#666666", "#e6e6e6", "#9a9a9a", "#8dbcf0"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
})
D, N = R["dim"], R["examples"]
SEEN = np.arange(N)
XLABEL = "examples seen before the prediction"


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def line(ax, y, label, color, ls="-", lw=2):
    ax.plot(SEEN, y, color=color, ls=ls, lw=lw, marker="o", ms=4, mec="white", label=label)


def fig_clean():
    c = R["clean"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    line(ax, c["3 nearest neighbours"], "3 nearest neighbours", REF)
    line(ax, c["1 gradient step"], "1 gradient step", YELLOW)
    line(ax, c["5 gradient steps"], "5 gradient steps", AQUA)
    line(ax, c["least squares"], "least squares", ORANGE)
    line(ax, c["transformer"], "transformer", BLUE, lw=2.6)
    ax.axvline(D, color=INK, lw=1, ls=":")
    ax.text(D + 0.1, 0.93, f"{D} examples = {D} unknowns", fontsize=8.5)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel("squared error ÷ error of answering zero")
    ax.set_title("Learning a linear function from the prompt")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig1_in_context_learning.png")


def fig_noisy():
    c = R["noisy"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    line(ax, c["least squares"], "least squares", ORANGE)
    line(ax, c["transformer trained without noise"], "transformer trained without noise", LIGHTBLUE, ls="--")
    line(ax, c["ridge (Bayes-optimal)"], "ridge regression (the best possible)", INK, ls=":")
    line(ax, c["transformer"], "transformer trained with noise", BLUE, lw=2.6)
    ax.axhline(c["noise_floor"], color=MUTED, lw=1)
    ax.text(0.1, c["noise_floor"] + 0.02, "noise in the labels: no learner can go below", fontsize=8.5, color=MUTED)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel("squared error ÷ error of answering zero")
    ax.set_title(f"Noisy labels (standard deviation {R['noise']})")
    ax.set_ylim(0, 2.0)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig2_noisy_labels.png")

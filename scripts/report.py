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


def fig_shift():
    rows = R["shift"]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.2, [r["transformer"] for r in rows], 0.38, color=BLUE, label="transformer")
    ax.barh(y - 0.2, [r["3 nearest neighbours"] for r in rows], 0.38, color=REF, label="3 nearest neighbours")
    for yi, r in zip(y, rows):
        ax.text(r["transformer"], yi + 0.2, f" {r['transformer']:.3f}", va="center", fontsize=8)
        ax.text(r["3 nearest neighbours"], yi - 0.2, f" {r['3 nearest neighbours']:.2f}", va="center", fontsize=8)
    ax.set_yticks(y, [r["shift"] for r in rows])
    ax.set_xlabel(f"error after {N - 1} examples ÷ error of answering zero (least squares: 0 in every row)")
    ax.set_title("Prompts unlike the training prompts")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save(fig, "fig3_distribution_shift.png")


def fig_depth():
    d = R["depth"]
    colors = {"1 layer": YELLOW, "2 layers": AQUA, "4 layers": BLUE}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    for label, v in d.items():
        line(axes[0], v["error"], label, colors[label])
    line(axes[0], R["clean"]["least squares"], "least squares", ORANGE, ls=":")
    line(axes[0], R["clean"]["1 gradient step"], "1 gradient step", REF, ls=":")
    axes[0].set_title("Error by depth")
    axes[0].set_ylabel("squared error ÷ error of answering zero")
    axes[0].legend(loc="upper right", fontsize=8.5)
    labels = list(d)
    x = np.arange(len(labels))
    tail = slice(N - 4, N)
    for i, (other, color) in enumerate((("1 gradient step", REF), ("5 gradient steps", AQUA), ("least squares", ORANGE))):
        vals = [float(np.mean(d[l]["distance"][other][tail])) for l in labels]
        axes[1].bar(x + (i - 1) * 0.27, vals, 0.25, color=color, label=f"distance to {other}")
        for xi, v in zip(x + (i - 1) * 0.27, vals):
            axes[1].text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x, labels)
    axes[1].set_title(f"Whose predictions does the model match? (last 4 positions)")
    axes[1].set_ylabel("mean squared difference in predictions ÷ dimension")
    axes[1].grid(axis="x", visible=False)
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[0].set_xlabel(XLABEL)
    save(fig, "fig4_depth.png")


def fig_diversity():
    rows = R["diversity"]
    x = [str(r["tasks"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    for ax, key, title in ((axes[0], "new_tasks", "Functions never seen in training"), (axes[1], "training_tasks", "Functions from the training pool")):
        ax.plot(x, [r[key]["memoriser"] for r in rows], color=ORANGE, lw=2, marker="o", ms=5, mec="white", label="ideal memoriser of the pool")
        ax.plot(x, [r[key]["ridge"] for r in rows], color=INK, lw=2, ls=":", marker="o", ms=5, mec="white", label="ridge regression")
        ax.plot(x, [r[key]["transformer"] for r in rows], color=BLUE, lw=2.6, marker="o", ms=5, mec="white", label="transformer")
        ax.set_title(title)
        ax.set_xlabel("number of different functions in the training pool")
    axes[0].set_ylabel(f"error after {N - 4} to {N - 1} examples ÷ error of zero")
    axes[0].set_ylim(bottom=0)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig5_task_diversity.png")


def fig_probe():
    r2 = np.array(R["probe"])
    fig, ax = plt.subplots(figsize=(8, 4.3))
    shades = [REF, YELLOW, AQUA, LIGHTBLUE, BLUE, INK]
    for layer, row in enumerate(r2):
        ax.plot(SEEN, row, color=shades[layer % len(shades)], lw=2, marker="o", ms=4, mec="white", label="embedding" if layer == 0 else f"after layer {layer}")
    ax.plot(SEEN, R["probe_ceiling"], color=ORANGE, lw=2, ls=":", label="what least squares knows")
    ax.set_xlabel(XLABEL)
    ax.set_ylabel("share of the hidden weights a linear probe recovers")
    ax.set_title("Reading the hidden function out of the activations")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig6_probe.png")


def fig_training():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    for name, label, color in (("main", "4 layers", BLUE), ("depth2", "2 layers", AQUA), ("depth1", "1 layer", YELLOW)):
        log = np.array(R["models"][name]["log"])
        axes[0].plot(log[:, 0], log[:, 1], color=color, lw=2, label=label)
    axes[0].axhline(sum(range(1, D + 1)) / N, color=ORANGE, lw=1, ls=":")
    axes[0].text(0, sum(range(1, D + 1)) / N - 0.16, "least squares", fontsize=8.5, color=ORANGE)
    axes[0].set_title("Training loss by depth")
    for name, label, color in (("plain", "full-size prompts from the start", REF), ("curriculum", "curriculum (small problems first)", BLUE)):
        log = np.array(R["models"][name]["log"])
        axes[1].plot(log[:, 0], log[:, 1], color=color, lw=2, label=label)
    axes[1].set_title("Training loss with and without a curriculum")
    for ax in axes:
        ax.set_xlabel("training steps")
        ax.set_ylim(0, D + 0.5)
        ax.legend(loc="upper right")
    axes[0].set_ylabel("squared error, averaged over positions")
    save(fig, "fig7_training.png")


def tables():
    f = lambda v: f"{v:.3f}"
    marks = [0, 1, 2, 3, 4, 5, 6, 8, 11]
    out = ["# Result tables", "", f"Generated by `scripts/report.py`. Dimension {D}, prompts of {N} examples, {R['prompts']:,} test prompts per number. "
           "Errors are squared errors divided by the error of always answering zero.", "", "## Noise-free regression", "", "| Learner | " + " | ".join(f"{k} seen" for k in marks) + " |", "|---|" + "---:|" * len(marks)]
    out += [f"| {k} | " + " | ".join(f(v[i]) for i in marks) + " |" for k, v in R["clean"].items()]
    out += ["", f"The step size for one gradient step ({R['gd1_step']:.2f}) was chosen to minimise its error.", "", f"## Noisy labels (standard deviation {R['noise']}; floor {R['noisy']['noise_floor']:.3f})", "",
            "| Learner | " + " | ".join(f"{k} seen" for k in marks) + " |", "|---|" + "---:|" * len(marks)]
    out += [f"| {k} | " + " | ".join(f(v[i]) for i in marks) + " |" for k, v in R["noisy"].items() if k != "noise_floor"]
    out += ["", "Mean squared difference between the transformer's predictions and:", "", "| | " + " | ".join(f"{k} seen" for k in marks) + " |", "|---|" + "---:|" * len(marks)]
    out += [f"| {k} | " + " | ".join(f(v[i]) for i in marks) + " |" for k, v in R["noisy_agreement"].items()]
    out += ["", f"## Shifted prompts (error after {N - 1} examples)", "", "| Shift | Transformer | Least squares | 3 nearest neighbours |", "|---|---:|---:|---:|"]
    out += [f"| {r['shift']} | {r['transformer']:.4f} | {r['least squares']:.4f} | {r['3 nearest neighbours']:.3f} |" for r in R["shift"]]
    out += ["", "## Depth", "", "| Model | Parameters | " + " | ".join(f"{k} seen" for k in marks) + " |", "|---|---:|" + "---:|" * len(marks)]
    names = {"1 layer": "depth1", "2 layers": "depth2", "4 layers": "main"}
    out += [f"| {k} | {R['models'][names[k]]['parameters']:,} | " + " | ".join(f(v["error"][i]) for i in marks) + " |" for k, v in R["depth"].items()]
    out += ["", f"Mean squared difference from other learners' predictions, positions {N - 4} to {N - 1}:", "", "| Model | 1 gradient step | 5 gradient steps | Least squares |", "|---|---:|---:|---:|"]
    out += [f"| {k} | " + " | ".join(f(float(np.mean(v["distance"][o][N - 4:]))) for o in ("1 gradient step", "5 gradient steps", "least squares")) + " |" for k, v in R["depth"].items()]
    out += ["", f"## Task diversity (noisy labels; error at positions {N - 4} to {N - 1})", "",
            "| Functions in pool | New: transformer | New: ridge | New: memoriser | Pool: transformer | Pool: ridge | Pool: memoriser | Distance to ridge | Distance to memoriser |", "|---:|" + "---:|" * 8]
    out += [f"| {r['tasks']:,} | " + " | ".join(f(r[a][b]) for a in ("new_tasks", "training_tasks") for b in ("transformer", "ridge", "memoriser"))
            + f" | {f(r['distance_on_new_tasks']['ridge'])} | {f(r['distance_on_new_tasks']['memoriser'])} |" for r in R["diversity"]]
    out += ["", "## Linear probe for the hidden weights (share of variance recovered)", "", "| Layer | " + " | ".join(f"{k} seen" for k in marks) + " |", "|---|" + "---:|" * len(marks)]
    out += [f"| {'embedding' if i == 0 else f'after layer {i}'} | " + " | ".join(f"{row[k]:.2f}" for k in marks) + " |" for i, row in enumerate(R["probe"])]
    out += [f"| what least squares knows | " + " | ".join(f"{R['probe_ceiling'][k]:.2f}" for k in marks) + " |"]
    out += ["", "The same probe read at the label token that follows each input (which has seen one more example):", "", "| Layer | " + " | ".join(f"{k + 1} seen" for k in marks) + " |", "|---|" + "---:|" * len(marks)]
    out += [f"| {'embedding' if i == 0 else f'after layer {i}'} | " + " | ".join(f"{row[k]:.2f}" for k in marks) + " |" for i, row in enumerate(R["probe_labels"])]
    out += ["", "## Other measurements on the main model", "", "| Measurement | Value |", "|---|---:|"]
    out += [f"| Share of attention from inputs to label tokens, layer {i + 1} | {v:.2f} |" for i, v in enumerate(R["attention_to_labels"])]
    out += [f"| Variance of the last prediction across orderings of the examples | {R['order']['variance_across_orders']:.5f} |", f"| Error of the last prediction | {R['order']['error']:.5f} |"]
    out += [f"| Error with one label replaced by 10: {k} | {v[1]:.3f} (clean {v[0]:.4f}) |" for k, v in R["outlier"].items()]
    out += ["", "## Models", "", "| Name | Layers | Width | Parameters | Steps | Final training loss | Training time, s |", "|---|---:|---:|---:|---:|---:|---:|"]
    out += [f"| {k} | {m['layers']} | {m['width']} | {m['parameters']:,} | {m['steps']:,} | {m['log'][-1][1]:.3f} | {m['train_seconds']:.0f} |" for k, m in R["models"].items()]
    out += ["", "## Curriculum", "", "| Training | " + " | ".join(f"{k} seen" for k in marks) + " |", "|---|" + "---:|" * len(marks)]
    out += [f"| {k} | " + " | ".join(f(R["models"][k]["error"][i]) for i in marks) + " |" for k in ("plain", "curriculum")]
    (ROOT / "results" / "tables.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    fig_clean(); fig_noisy(); fig_shift(); fig_depth(); fig_diversity(); fig_probe(); fig_training(); tables()
    print("wrote 7 figures and tables.md")

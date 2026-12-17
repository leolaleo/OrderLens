"""Static figures for the notebook and repository."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from src.config import REPORTS

INK = "#141518"
TEXT = "#faf8f5"
ORANGE = "#ffa45c"
BLUE = "#7dced4"
GREY = "#a8abb5"


def canvas(title, subtitle, panels=1):
    fig, axes = plt.subplots(1, panels, figsize=(11, 4.65), squeeze=False)
    fig.patch.set_facecolor(INK)
    fig.text(0.055, 0.90, title, fontsize=16, color=TEXT, weight="bold")
    fig.text(0.055, 0.829, subtitle, fontsize=10, color=GREY)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.735, bottom=0.16, wspace=0.24)
    for ax in axes[0]:
        ax.set_facecolor(INK)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=GREY, labelsize=9, length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#303238", linewidth=0.75)
        ax.yaxis.label.set_color(GREY)
        ax.xaxis.label.set_color(GREY)
    return fig, axes[0]


def export(fig, name):
    folder = REPORTS / "figures"
    folder.mkdir(exist_ok=True, parents=True)
    fig.savefig(folder / f"{name}.png", dpi=155)
    plt.close(fig)


def figures(folds, weeks, queue, result):
    r = result["rolling"]
    subtitle = f"Reviewing the top 10% each week   /   {r['wins']} of 5 windows won   /   Mean recall {r['recall']:.1%} vs {r['rule']:.1%}   /   {result['source']}"
    fig, (ax,) = canvas("Which ranking caught more late deliveries?", subtitle)
    x = np.arange(len(folds))
    for shift, name, label, color in [
        (-0.18, "recall", "Selected model", ORANGE),
        (0.18, "rule", "Shortest promise", BLUE),
    ]:
        bars = ax.bar(x + shift, folds[name], 0.335, label=label, color=color)
        ax.bar_label(
            bars, labels=[f"{v:.1%}" for v in folds[name]], color=TEXT, padding=4, fontsize=9
        )
    ax.set_xticks(x, pd.to_datetime(folds.start).dt.strftime("%d %b %Y"))
    ax.set_xlabel("Window start", labelpad=8)
    ax.set_ylim(0, folds[["recall", "rule"]].max().max() * 1.35)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(frameon=False, labelcolor=TEXT, ncols=2, loc="upper left", fontsize=9)
    export(fig, "rolling")
    fig, (a, b) = canvas(
        "Delivery promises and review outcomes",
        "Latest 20% by approval time   /   Weekly medians and delays found at the same capacity",
        2,
    )
    labels = weeks.week.dt.strftime("%d %b")
    x = np.arange(len(weeks))
    a.plot(x, weeks.promise_days, marker="o", ms=4, color=ORANGE)
    a.set_title("Median promised days", color=TEXT, fontsize=10, loc="left")
    gap = weeks.gap
    b.bar(x, gap, color=np.where(gap >= 0, ORANGE, BLUE))
    b.axhline(0, color=GREY, linewidth=0.8)
    b.set_title("Late orders found by model minus rule", color=TEXT, fontsize=10, loc="left")
    for ax in [a, b]:
        ax.set_xticks(x[::3], labels[::3])
    export(fig, "drift")
    fig, (a, b) = canvas(
        "Ranking and calibration",
        result["selected"] + "   /   Latest 20% of eligible approvals",
        2,
    )
    for score, label, color in [
        (queue.score, "Model", ORANGE),
        (-queue.promised_lead_days, "Rule", BLUE),
    ]:
        p, r, _ = precision_recall_curve(queue.is_late, score)
        a.step(r, p, where="post", label=label, color=color, lw=1.5)
    a.axhline(queue.is_late.mean(), color=GREY, lw=1, ls=":")
    a.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.03))
    limit = 0.1
    for score, label, color in [
        (queue.score, "Raw", ORANGE),
        (queue.score_adjusted, "Isotonic", BLUE),
    ]:
        observed, predicted = calibration_curve(
            queue.is_late, score, n_bins=10, strategy="quantile"
        )
        b.plot(predicted, observed, marker="o", markersize=4, label=label, color=color)
        limit = max(limit, max(predicted), max(observed))
    b.plot([0, limit], [0, limit], color=GREY, ls=":", lw=1)
    b.set(xlabel="Mean predicted risk", ylabel="Observed late rate")
    for ax in [a, b]:
        ax.legend(frameon=False, labelcolor=TEXT, fontsize=9)
    export(fig, "performance")
    fig, (ax,) = canvas(
        "Does smoothing help?",
        "Each pair changes only the seller history feature   /   Recall at 10% weekly capacity",
    )
    names = list(result["selection"])
    x = np.arange(len(names))
    for dx, part, color, label in [
        (-0.18, "selection", GREY, "Early validation"),
        (0.18, "test", ORANGE, "Latest 20%"),
    ]:
        vals = [result[part][key]["model_recall"] for key in names]
        bars = ax.bar(x + dx, vals, 0.33, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in vals], color=TEXT, padding=4, fontsize=9)
    ax.set_xticks(x, names)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=9, ncols=2, loc="upper left")
    export(fig, "seller_history")

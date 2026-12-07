"""Report figures. Styled to match the web UI (paper background, one teal accent)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402

PAPER = "#faf7f2"
INK = "#24292b"
INK_2 = "#5b6366"
RULE = "#d9d3c7"
TEAL = "#008c7e"   # validated against PAPER (dataviz palette checks)
RUST = "#c0501f"

NAMES = {
    "logistic_regression": "Logistic regression",
    "svm_rbf": "SVM (RBF)",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "lightgbm": "LightGBM",
}

plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": RULE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": RULE, "grid.linewidth": 0.6, "grid.alpha": 0.6,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 12, "legend.frameon": False, "svg.fonttype": "none",
})


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


def roc(path, y, p):
    fpr, tpr, _ = roc_curve(y, p)
    auc = np.trapezoid(tpr, fpr)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls=(0, (4, 3)))
    ax.text(0.70, 0.52, "chance (0.50)", color=INK_2, fontsize=9, rotation=36, ha="left", va="top")
    ax.plot(fpr, tpr, color=TEAL, lw=2)
    ax.text(0.05, 0.92, f"Model, AUC {auc:.3f}", color=INK, fontsize=10)
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate", ylabel="True positive rate (recall)",
           title="ROC curve, held-out test set")
    _save(fig, path)


def pr(path, y, p):
    prec, rec, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    base = y.mean()
    ax.axhline(base, color=INK_2, lw=1, ls=(0, (4, 3)))
    ax.text(0.98, base + 0.015, f"no-skill ({base:.2f})", color=INK_2, fontsize=9, ha="right")
    ax.plot(rec, prec, color=TEAL, lw=2, drawstyle="steps-post")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Recall", ylabel="Precision",
           title="Precision-recall curve, test set")
    _save(fig, path)


def confusion(path, y, p, thr, title_note=""):
    cm = confusion_matrix(y, (p >= thr).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.grid(False)
    ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#eef3f1", TEAL]))
    labels = [["True negative", "False alarm"], ["Missed", "Caught"]]
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] > cm.max() * 0.55
            ax.text(j, i - 0.08, f"{cm[i, j]:,}", ha="center", va="center", fontsize=17,
                    fontweight="bold", color="white" if dark else INK)
            ax.text(j, i + 0.2, labels[i][j], ha="center", va="center", fontsize=9,
                    color="white" if dark else INK_2)
    ax.set_xticks([0, 1], ["No disease", "Disease"])
    ax.set_yticks([0, 1], ["No disease", "Disease"])
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"Confusion matrix, threshold {thr:.2f}{title_note}")
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, path)


def calibration(path, y, p):
    frac, mean = calibration_curve(y, p, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    lim = max(0.5, float(max(frac.max(), mean.max())) * 1.25)
    ax.plot([0, lim], [0, lim], color=INK_2, lw=1, ls=(0, (4, 3)))
    ax.text(lim * 0.7, lim * 0.62, "perfect calibration", color=INK_2, fontsize=9, rotation=40)
    ax.scatter(mean, frac, color=TEAL, s=44, edgecolors=PAPER, linewidths=1.5, zorder=3)
    ax.text(0.02 * lim, 0.93 * lim,
            f"Every test prediction lies between {p.min():.0%} and {p.max():.0%}\n(dataset base rate {y.mean():.0%})",
            fontsize=9, color=INK, va="top")
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted probability (bin mean)",
           ylabel="Observed rate of heart disease", title="Calibration, test set (quantile bins)")
    _save(fig, path)


def importance(path, imp):
    imp = imp[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    y = np.arange(len(imp))
    means = np.array([d["mean"] for d in imp])
    stds = np.array([d["std"] for d in imp])
    ax.axvline(0, color=INK_2, lw=1)
    ax.errorbar(means, y, xerr=stds, fmt="none", ecolor=RULE, elinewidth=3, capsize=0, zorder=1)
    ax.scatter(means, y, color=[TEAL if m > 0 else RUST for m in means], s=36, zorder=2,
               edgecolors=PAPER, linewidths=1.5)
    ax.set_yticks(y, [d["label"] for d in imp])
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Drop in test ROC-AUC when the input is shuffled (mean ± sd, 10 repeats)",
           title="Permutation importance of each input")
    _save(fig, path)


def comparison(path, results, chosen):
    names = list(results)
    means = np.array([results[n]["cv_roc_auc_mean"] for n in names])
    stds = np.array([results[n]["cv_roc_auc_std"] for n in names])
    order = np.argsort(means)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    y = np.arange(len(names))
    lo = min(0.45, float((means - stds).min()) - 0.01)
    ax.axvline(0.5, color=INK_2, lw=1, ls=(0, (4, 3)))
    for row, i in enumerate(order):
        c = TEAL if names[i] == chosen else INK_2
        ax.plot([means[i] - stds[i], means[i] + stds[i]], [row, row], color=RULE, lw=3, solid_capstyle="round")
        ax.scatter(means[i], row, color=c, s=44, zorder=3, edgecolors=PAPER, linewidths=1.5)
        ax.text(means[i] + stds[i] + 0.004, row, f"{means[i]:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [NAMES[names[i]] + ("  (chosen)" if names[i] == chosen else "") for i in order])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(lo, max(0.6, float((means + stds).max()) + 0.03))
    ax.set(xlabel="5-fold CV ROC-AUC on the training split (mean ± sd)", title="Model comparison")
    _save(fig, path)


def threshold_curve(path, curve, thr):
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.plot(curve["threshold"], curve["recall"], color=TEAL, lw=2)
    ax.plot(curve["threshold"], curve["precision"], color=RUST, lw=2)
    ax.axvline(thr, color=INK_2, lw=1, ls=(0, (4, 3)))
    x_end = curve["threshold"].iloc[-1]
    ax.text(thr, 1.02, f" chosen {thr:.3f}", color=INK_2, fontsize=9)
    ax.text(curve["threshold"].iloc[len(curve) // 5], 0.9, "recall", color=TEAL, fontsize=10)
    ax.text(x_end, 0.1, "precision", color=RUST, fontsize=10, ha="right")
    ax.set(ylim=(0, 1.08), xlabel="Decision threshold (calibrated probability)", ylabel="Score",
           title="Recall vs precision, out-of-fold training predictions")
    _save(fig, path)


def make_all_plots(out: Path, y, p, cm_thr, imp, results, chosen, thr_curve, thr):
    roc(out / "roc_curve.svg", y, p)
    pr(out / "pr_curve.svg", y, p)
    confusion(out / "confusion_matrix.svg", y, p, cm_thr, "" if cm_thr == thr else " (= base rate)")
    calibration(out / "calibration_curve.svg", y, p)
    importance(out / "feature_importance.svg", imp)
    comparison(out / "model_comparison.svg", results, chosen)
    threshold_curve(out / "threshold_curve.svg", thr_curve, thr)

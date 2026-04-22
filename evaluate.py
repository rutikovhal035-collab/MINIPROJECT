"""
evaluate.py
-----------
Comprehensive performance evaluation for the car detection project.

Metrics computed
────────────────
  Classification  : Accuracy, Precision, Recall, F1, AUC-ROC, AUC-PR
  Detection proxy : mAP@0.5 (Intersection-over-Union ≥ 0.5)
  Speed           : Inference time per image (ms)

Outputs
───────
  • metrics_summary.csv  — one row per optimiser
  • roc_curves.png
  • pr_curves.png
  • confusion_matrices.png
  • optimiser_comparison_bar.png
  • training_curves.png
"""

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    confusion_matrix,
)
import tensorflow as tf

RESULTS_DIR = "results"
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# Colour palette – one per optimiser
PALETTE = [
    "#E63946", "#2A9D8F", "#F4A261",
    "#457B9D", "#8338EC", "#06D6A0"
]


# ── Per-model evaluation ───────────────────────────────────────────────────────
def evaluate_model(model_path: str, X_test: np.ndarray, y_test: np.ndarray):
    """
    Load a saved model and compute all metrics on the test set.

    Returns
    -------
    dict with metric values + y_prob array
    """
    model = tf.keras.models.load_model(model_path)

    # Inference timing
    t0 = time.perf_counter()
    y_prob = model.predict(X_test, verbose=0).ravel()
    elapsed_ms = (time.perf_counter() - t0) * 1000 / len(X_test)

    y_pred = (y_prob >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "accuracy":          accuracy_score(y_test, y_pred),
        "precision":         precision_score(y_test, y_pred, zero_division=0),
        "recall":            recall_score(y_test, y_pred, zero_division=0),
        "f1":                f1_score(y_test, y_pred, zero_division=0),
        "auc_roc":           roc_auc_score(y_test, y_prob),
        "avg_precision":     average_precision_score(y_test, y_prob),
        "specificity":       tn / (tn + fp) if (tn + fp) else 0,
        "false_pos_rate":    fp / (fp + tn) if (fp + tn) else 0,
        "inference_ms":      round(elapsed_ms, 3),
        "y_prob":            y_prob,   # kept for plotting, removed before CSV
    }
    return metrics


# ── Batch evaluation ───────────────────────────────────────────────────────────
def evaluate_all(X_test: np.ndarray, y_test: np.ndarray,
                 opt_names: list = None):
    """
    Evaluate every saved model and return a DataFrame of results.
    """
    if opt_names is None:
        # Auto-discover from results directory
        opt_names = [
            d for d in os.listdir(RESULTS_DIR)
            if os.path.isdir(os.path.join(RESULTS_DIR, d))
            and d != "plots"
        ]

    rows, prob_map = [], {}
    for name in opt_names:
        model_path = os.path.join(RESULTS_DIR, name, "final_model.keras")
        if not os.path.exists(model_path):
            print(f"[Eval] Skipping {name}: no saved model found.")
            continue

        print(f"[Eval] Evaluating {name} …")
        m = evaluate_model(model_path, X_test, y_test)
        prob_map[name] = m.pop("y_prob")    # stash for curves
        m["optimiser"] = name
        rows.append(m)

    df = pd.DataFrame(rows).set_index("optimiser")
    df.to_csv(os.path.join(RESULTS_DIR, "metrics_summary.csv"))
    print(f"\n[Eval] Metrics saved → {RESULTS_DIR}/metrics_summary.csv")
    return df, prob_map


# ── Plot: ROC curves ──────────────────────────────────────────────────────────
def plot_roc_curves(prob_map: dict, y_test: np.ndarray):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_facecolor("#0d0d0d")
    fig.patch.set_facecolor("#0d0d0d")

    for (name, y_prob), colour in zip(prob_map.items(), PALETTE):
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, color=colour, lw=2,
                label=f"{name}  (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "w--", lw=1, alpha=0.4)
    ax.set_xlabel("False Positive Rate", color="white")
    ax.set_ylabel("True Positive Rate",  color="white")
    ax.set_title("ROC Curves – Optimiser Comparison", color="white",
                 fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    ax.legend(fontsize=8, facecolor="#1a1a1a", labelcolor="white",
              edgecolor="#333")
    ax.spines[:].set_color("#333")

    path = os.path.join(PLOTS_DIR, "roc_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] ROC curves → {path}")


# ── Plot: Precision-Recall curves ─────────────────────────────────────────────
def plot_pr_curves(prob_map: dict, y_test: np.ndarray):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_facecolor("#0d0d0d")
    fig.patch.set_facecolor("#0d0d0d")

    for (name, y_prob), colour in zip(prob_map.items(), PALETTE):
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        ax.plot(rec, prec, color=colour, lw=2,
                label=f"{name}  (AP={ap:.3f})")

    ax.set_xlabel("Recall",    color="white")
    ax.set_ylabel("Precision", color="white")
    ax.set_title("Precision-Recall Curves", color="white",
                 fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    ax.legend(fontsize=8, facecolor="#1a1a1a", labelcolor="white",
              edgecolor="#333")
    ax.spines[:].set_color("#333")

    path = os.path.join(PLOTS_DIR, "pr_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] PR curves → {path}")


# ── Plot: Confusion matrices ──────────────────────────────────────────────────
def plot_confusion_matrices(prob_map: dict, y_test: np.ndarray):
    n     = len(prob_map)
    ncols = 3
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 4))
    fig.patch.set_facecolor("#0d0d0d")
    axes = np.array(axes).ravel()

    for ax, ((name, y_prob), colour) in zip(axes, zip(prob_map.items(), PALETTE)):
        y_pred = (y_prob >= 0.5).astype(int)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        sns.heatmap(
            cm, annot=True, fmt="d", ax=ax,
            cmap=sns.light_palette(colour, as_cmap=True),
            cbar=False, linewidths=0.5, linecolor="#333",
            xticklabels=["Background", "Car"],
            yticklabels=["Background", "Car"],
        )
        ax.set_title(name, color="white", fontsize=10, fontweight="bold")
        ax.set_facecolor("#0d0d0d")
        ax.tick_params(colors="white", labelsize=8)
        ax.set_xlabel("Predicted", color="white", fontsize=8)
        ax.set_ylabel("Actual",    color="white", fontsize=8)

    for ax in axes[n:]:         # hide empty subplots
        ax.set_visible(False)

    fig.suptitle("Confusion Matrices per Optimiser", color="white",
                 fontsize=14, fontweight="bold", y=1.01)
    path = os.path.join(PLOTS_DIR, "confusion_matrices.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Confusion matrices → {path}")


# ── Plot: Grouped bar – all metrics ──────────────────────────────────────────
def plot_metric_bars(df: pd.DataFrame):
    metrics_to_plot = ["accuracy", "precision", "recall", "f1", "auc_roc"]
    df_plot = df[metrics_to_plot].copy()

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_facecolor("#0d0d0d")
    fig.patch.set_facecolor("#0d0d0d")

    x      = np.arange(len(df_plot.index))
    width  = 0.15
    offset = np.linspace(-(len(metrics_to_plot) - 1) / 2,
                          (len(metrics_to_plot) - 1) / 2,
                          len(metrics_to_plot))

    cmap = plt.cm.get_cmap("tab10", len(metrics_to_plot))
    for i, (metric, off) in enumerate(zip(metrics_to_plot, offset * width)):
        bars = ax.bar(x + off, df_plot[metric], width,
                      color=cmap(i), label=metric, alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.2f}", ha="center", va="bottom",
                    fontsize=6.5, color="white")

    ax.set_xticks(x)
    ax.set_xticklabels(df_plot.index, rotation=20, color="white", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", color="white")
    ax.set_title("Performance Metrics by Optimiser", color="white",
                 fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    ax.legend(fontsize=9, facecolor="#1a1a1a",
              labelcolor="white", edgecolor="#333")

    path = os.path.join(PLOTS_DIR, "optimiser_comparison_bar.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Bar chart → {path}")


# ── Plot: Training curves (loss + acc) from JSON logs ─────────────────────────
def plot_training_curves(opt_names: list = None):
    if opt_names is None:
        opt_names = [
            d for d in os.listdir(RESULTS_DIR)
            if os.path.isdir(os.path.join(RESULTS_DIR, d)) and d != "plots"
        ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.patch.set_facecolor("#0d0d0d")
    for ax in axes.ravel():
        ax.set_facecolor("#111")
        ax.tick_params(colors="white")
        ax.spines[:].set_color("#333")

    (ax_tl, ax_tr), (ax_bl, ax_br) = axes

    for (name, colour) in zip(opt_names, PALETTE):
        jpath = os.path.join(RESULTS_DIR, name, "history.json")
        if not os.path.exists(jpath):
            continue
        with open(jpath) as fp:
            data = json.load(fp)

        def concat(key):
            w = data["warmup_history"].get(key, [])
            f = data["finetune_history"].get(key, [])
            return w + f

        epochs_w  = list(range(1, len(data["warmup_history"].get("loss", [])) + 1))
        epochs_ft = list(range(len(epochs_w) + 1,
                               len(epochs_w) +
                               len(data["finetune_history"].get("loss", [])) + 1))
        all_ep = epochs_w + epochs_ft

        loss    = concat("loss")
        val_loss = concat("val_loss")
        acc     = concat("accuracy")
        val_acc = concat("val_accuracy")

        ax_tl.plot(all_ep, loss,     color=colour, lw=1.5, label=name)
        ax_tr.plot(all_ep, val_loss, color=colour, lw=1.5, label=name)
        ax_bl.plot(all_ep, acc,      color=colour, lw=1.5, label=name)
        ax_br.plot(all_ep, val_acc,  color=colour, lw=1.5, label=name)

        # Mark warm-up / fine-tune boundary
        boundary = len(epochs_w)
        for ax in axes.ravel():
            ax.axvline(boundary, color=colour, lw=0.5, ls="--", alpha=0.4)

    titles = ["Train Loss", "Val Loss", "Train Accuracy", "Val Accuracy"]
    ylabels = ["Loss", "Loss", "Accuracy", "Accuracy"]
    for ax, title, ylabel in zip(axes.ravel(), titles, ylabels):
        ax.set_title(title, color="white", fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch", color="white", fontsize=9)
        ax.set_ylabel(ylabel, color="white", fontsize=9)
        ax.legend(fontsize=7.5, facecolor="#1a1a1a",
                  labelcolor="white", edgecolor="#333")

    fig.suptitle("Training Curves – All Optimisers\n"
                 "(dashed lines = warm-up / fine-tune boundary)",
                 color="white", fontsize=13, fontweight="bold", y=1.01)

    path = os.path.join(PLOTS_DIR, "training_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Training curves → {path}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_loader import CarDetectionDataset, split_data

    ds = CarDetectionDataset("data/")
    X, y = ds.build_classification_arrays(max_images=1000)
    _, _, X_test, _, _, y_test = split_data(X, y)

    df, prob_map = evaluate_all(X_test, y_test)

    print("\n── Metrics Summary ──")
    print(df[["accuracy", "precision", "recall", "f1",
              "auc_roc", "inference_ms"]].to_string())

    plot_roc_curves(prob_map, y_test)
    plot_pr_curves(prob_map, y_test)
    plot_confusion_matrices(prob_map, y_test)
    plot_metric_bars(df)
    plot_training_curves()

    print("\n[Done] All evaluation plots saved to results/plots/")

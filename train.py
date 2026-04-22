"""
train.py
--------
Trains the ResNet-50 car detector with MULTIPLE optimisation algorithms
and records per-epoch metrics for comparative analysis.

Optimisers benchmarked
──────────────────────
  1. SGD   (with momentum)
  2. SGD + Nesterov momentum
  3. Adam
  4. RMSprop
  5. Adagrad
  6. AdamW  (Adam + weight decay)

Each optimiser runs for the same number of epochs on identical
train / validation splits so comparisons are fair.
"""

import os
import json
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks

from model import build_resnet50_model, unfreeze_top_layers

# ── Hyper-parameters ──────────────────────────────────────────────────────────
EPOCHS_WARMUP   = 10   # frozen base
EPOCHS_FINETUNE = 10   # unfrozen top layers
BATCH_SIZE      = 16
LR_WARMUP       = 1e-3
LR_FINETUNE     = 1e-5
RESULTS_DIR     = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Optimiser catalogue ───────────────────────────────────────────────────────
def get_optimisers(lr=LR_WARMUP):
    return {
        "SGD_momentum":  keras.optimizers.SGD(
                             learning_rate=lr, momentum=0.9, nesterov=False),
        "SGD_nesterov":  keras.optimizers.SGD(
                             learning_rate=lr, momentum=0.9, nesterov=True),
        "Adam":          keras.optimizers.Adam(learning_rate=lr),
        "RMSprop":       keras.optimizers.RMSprop(learning_rate=lr),
        "Adagrad":       keras.optimizers.Adagrad(learning_rate=lr),
        "AdamW":         keras.optimizers.AdamW(
                             learning_rate=lr, weight_decay=1e-4),
    }


# ── Loss & metrics ────────────────────────────────────────────────────────────
LOSS    = "binary_crossentropy"
METRICS = [
    "accuracy",
    keras.metrics.Precision(name="precision"),
    keras.metrics.Recall(name="recall"),
    keras.metrics.AUC(name="auc"),
]


# ── Callbacks ─────────────────────────────────────────────────────────────────
def make_callbacks(opt_name, phase):
    ckpt_dir = os.path.join(RESULTS_DIR, opt_name, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    return [
        callbacks.ModelCheckpoint(
            filepath=os.path.join(ckpt_dir, f"{phase}_best.keras"),
            monitor="val_auc",
            save_best_only=True,
            mode="max",
            verbose=0,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        callbacks.CSVLogger(
            os.path.join(RESULTS_DIR, opt_name, f"log_{phase}.csv")
        ),
    ]


# ── Single optimiser training run ─────────────────────────────────────────────
def train_one_optimiser(
    opt_name: str,
    optimiser,
    train_ds,
    val_ds,
    input_shape=(224, 224, 3),
) -> dict:
    """
    Full training pipeline (warm-up → fine-tune) for ONE optimiser.

    Returns
    -------
    dict with keys: opt_name, warmup_history, finetune_history, total_time_s
    """
    print(f"\n{'='*60}")
    print(f"  Optimiser : {opt_name}")
    print(f"{'='*60}")

    t_start = time.time()

    # ── Phase 1 : warm-up (frozen base) ──────────────────────────────────────
    model = build_resnet50_model(input_shape=input_shape, freeze_base=True)
    model.compile(optimizer=optimiser, loss=LOSS, metrics=METRICS)

    warmup_hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_WARMUP,
        callbacks=make_callbacks(opt_name, "warmup"),
        verbose=1,
    )

    # ── Phase 2 : fine-tune (top ResNet layers unlocked) ─────────────────────
    model = unfreeze_top_layers(model, n_layers=30)

    # Re-compile with a lower LR
    ft_optimiser = optimiser.__class__.from_config(optimiser.get_config())
    ft_optimiser.learning_rate.assign(LR_FINETUNE)

    model.compile(optimizer=ft_optimiser, loss=LOSS, metrics=METRICS)

    ft_hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINETUNE,
        callbacks=make_callbacks(opt_name, "finetune"),
        verbose=1,
    )

    elapsed = time.time() - t_start

    # ── Save final model ──────────────────────────────────────────────────────
    save_path = os.path.join(RESULTS_DIR, opt_name, "final_model.keras")
    model.save(save_path)
    print(f"[{opt_name}] Model saved → {save_path}")

    result = {
        "opt_name":         opt_name,
        "warmup_history":   {k: [float(v) for v in vs]
                             for k, vs in warmup_hist.history.items()},
        "finetune_history": {k: [float(v) for v in vs]
                             for k, vs in ft_hist.history.items()},
        "total_time_s":     round(elapsed, 2),
    }

    # Persist per-run JSON
    json_path = os.path.join(RESULTS_DIR, opt_name, "history.json")
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w") as fp:
        json.dump(result, fp, indent=2)

    return result


# ── Master comparison loop ────────────────────────────────────────────────────
def run_comparison(train_ds, val_ds, optimisers=None):
    """
    Train all optimisers sequentially and save the combined results.

    Parameters
    ----------
    train_ds, val_ds : tf.data.Dataset
    optimisers       : dict[name → keras.Optimizer]  (default: all 6)

    Returns
    -------
    list[dict]  — one dict per optimiser (see train_one_optimiser)
    """
    if optimisers is None:
        optimisers = get_optimisers(lr=LR_WARMUP)

    all_results = []
    for name, opt in optimisers.items():
        res = train_one_optimiser(name, opt, train_ds, val_ds)
        all_results.append(res)

    # Combined summary
    summary_path = os.path.join(RESULTS_DIR, "all_results.json")
    with open(summary_path, "w") as fp:
        json.dump(all_results, fp, indent=2)
    print(f"\n[Training] All results saved → {summary_path}")

    return all_results


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_loader import (
        CarDetectionDataset, split_data, BATCH_SIZE
    )

    # 1. Load data
    ds = CarDetectionDataset("data/")
    X, y = ds.build_classification_arrays(max_images=1000)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    train_dataset = ds.get_tf_dataset(X_train, y_train, augment=True)
    val_dataset   = ds.get_tf_dataset(X_val,   y_val,   augment=False)

    # 2. Run comparison
    results = run_comparison(train_dataset, val_dataset)

    print("\n── Final Summary ──")
    for r in results:
        last_val_acc = r["finetune_history"].get(
            "val_accuracy", r["warmup_history"]["val_accuracy"])[-1]
        print(f"  {r['opt_name']:20s}  val_acc={last_val_acc:.4f}"
              f"  time={r['total_time_s']}s")

"""
main.py
-------
One-stop entry point for the Car Object Detection mini-project.

Usage
─────
  python main.py --data_dir data/ --mode all
  python main.py --data_dir data/ --mode train
  python main.py --data_dir data/ --mode evaluate

Modes
─────
  all       → download (if needed) + train + evaluate
  train     → only training
  evaluate  → only evaluation (needs pre-trained models)
  demo      → run inference on a single image
"""

import argparse
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(
        description="Car Object Detection – ResNet-50 + Multi-Optimiser Benchmark"
    )
    p.add_argument("--data_dir",   default="data/",  help="Root of dataset folder")
    p.add_argument("--mode",       default="all",
                   choices=["all", "train", "evaluate", "demo"])
    p.add_argument("--max_images", type=int, default=1000,
                   help="Max training images (default 1000)")
    p.add_argument("--image_path", default=None,
                   help="Path to image for demo mode")
    p.add_argument("--optimisers", nargs="+", default=None,
                   help="Subset of optimisers to run, e.g. Adam AdamW")
    return p.parse_args()


# ── Mode: train ────────────────────────────────────────────────────────────────
def run_train(args):
    from data_loader import CarDetectionDataset, split_data
    from train import run_comparison, get_optimisers

    # 1. Load data
    print("\n[1/3] Loading data …")
    ds = CarDetectionDataset(args.data_dir)
    X, y = ds.build_classification_arrays(max_images=args.max_images)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    train_ds = ds.get_tf_dataset(X_train, y_train, augment=True)
    val_ds   = ds.get_tf_dataset(X_val,   y_val,   augment=False)

    # 2. Optimiser selection
    all_opts = get_optimisers()
    if args.optimisers:
        selected = {k: v for k, v in all_opts.items()
                    if k in args.optimisers}
        if not selected:
            print(f"[Error] None of {args.optimisers} matched. "
                  f"Available: {list(all_opts)}")
            sys.exit(1)
    else:
        selected = all_opts

    # 3. Train
    print(f"\n[2/3] Training with {len(selected)} optimiser(s) …")
    results = run_comparison(train_ds, val_ds, optimisers=selected)

    print("\n[3/3] Training complete.")
    for r in results:
        last_acc = (
            r["finetune_history"].get("val_accuracy",
            r["warmup_history"]["val_accuracy"])[-1]
        )
        print(f"  {r['opt_name']:20s}  val_acc={last_acc:.4f}"
              f"  time={r['total_time_s']}s")


# ── Mode: evaluate ─────────────────────────────────────────────────────────────
def run_evaluate(args):
    from data_loader import CarDetectionDataset, split_data
    from evaluate import (
        evaluate_all, plot_roc_curves, plot_pr_curves,
        plot_confusion_matrices, plot_metric_bars, plot_training_curves
    )

    print("\n[1/2] Loading test data …")
    ds = CarDetectionDataset(args.data_dir)
    X, y = ds.build_classification_arrays(max_images=args.max_images)
    _, _, X_test, _, _, y_test = split_data(X, y)

    print("\n[2/2] Evaluating models …")
    df, prob_map = evaluate_all(X_test, y_test)

    print("\n── Metrics Summary ──")
    cols = ["accuracy", "precision", "recall", "f1", "auc_roc", "inference_ms"]
    print(df[cols].to_string(float_format="{:.4f}".format))

    # Plots
    plot_roc_curves(prob_map, y_test)
    plot_pr_curves(prob_map, y_test)
    plot_confusion_matrices(prob_map, y_test)
    plot_metric_bars(df)
    plot_training_curves()

    print("\n[Done] Plots saved to results/plots/")


# ── Mode: demo ─────────────────────────────────────────────────────────────────
def run_demo(args):
    import numpy as np
    import cv2
    import tensorflow as tf

    if not args.image_path:
        print("[Error] --image_path required for demo mode.")
        sys.exit(1)

    # Pick the best model (by AUC if available)
    results_dir = "results"
    candidates  = [
        d for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d)) and d != "plots"
    ]
    if not candidates:
        print("[Error] No trained models found. Run --mode train first.")
        sys.exit(1)

    model_path = os.path.join(results_dir, candidates[0], "final_model.keras")
    print(f"[Demo] Using model: {model_path}")

    model = tf.keras.models.load_model(model_path)

    img = cv2.imread(args.image_path)
    if img is None:
        print(f"[Error] Cannot read image: {args.image_path}")
        sys.exit(1)

    img_rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_rsz  = cv2.resize(img_rgb, (224, 224))
    img_norm = img_rsz.astype(np.float32) / 255.0
    batch    = np.expand_dims(img_norm, 0)

    prob = float(model.predict(batch, verbose=0)[0][0])
    label = "CAR DETECTED" if prob >= 0.5 else "No car detected"
    print(f"\n  Prediction : {label}  (confidence={prob:.3f})")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    print("=" * 60)
    print("  Car Object Detection – ResNet-50 Multi-Optimiser Study")
    print("=" * 60)

    if args.mode in ("all", "train"):
        run_train(args)

    if args.mode in ("all", "evaluate"):
        run_evaluate(args)

    if args.mode == "demo":
        run_demo(args)


if __name__ == "__main__":
    main()

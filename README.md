# 🚗 Car Object Detection — Mini Project

**Course Mini Project** · ResNet-50 Transfer Learning · Multi-Optimiser Benchmark

---

## Overview

| Item | Detail |
|------|--------|
| **Task** | Binary classification: does an image contain a car? |
| **Dataset** | [Kaggle – Car Object Detection](https://www.kaggle.com/datasets/sshikamaru/car-object-detection) (1 000 training images) |
| **Base model** | ResNet-50 (ImageNet pre-trained) |
| **Framework** | TensorFlow 2 / Keras |
| **Optimisers compared** | SGD+momentum, SGD+Nesterov, Adam, RMSprop, Adagrad, AdamW |

---

## Project Structure

```
car_detection/
├── main.py                    # One-stop CLI entry point
├── data_loader.py             # Dataset loading & tf.data pipeline
├── model.py                   # ResNet-50 model builder
├── train.py                   # Multi-optimiser training loop
├── evaluate.py                # Metrics, plots, comparisons
├── Car_Object_Detection.ipynb # Interactive Jupyter notebook
├── requirements.txt
└── results/                   # Auto-created during training
    ├── <OptName>/
    │   ├── checkpoints/
    │   ├── history.json
    │   ├── log_warmup.csv
    │   ├── log_finetune.csv
    │   └── final_model.keras
    ├── all_results.json
    ├── metrics_summary.csv
    └── plots/
        ├── roc_curves.png
        ├── pr_curves.png
        ├── confusion_matrices.png
        ├── optimiser_comparison_bar.png
        └── training_curves.png
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
```bash
# Option A – Kaggle CLI (requires ~/.kaggle/kaggle.json)
kaggle datasets download -d sshikamaru/car-object-detection -p data/ --unzip

# Option B – Manual
# Download from https://www.kaggle.com/datasets/sshikamaru/car-object-detection
# and unzip into the data/ folder.
```

### 3. Run everything
```bash
python main.py --data_dir data/ --mode all
```

### 4. Train only specific optimisers
```bash
python main.py --mode train --optimisers Adam AdamW
```

### 5. Evaluate (after training)
```bash
python main.py --mode evaluate
```

### 6. Demo on a single image
```bash
python main.py --mode demo --image_path path/to/car.jpg
```

### 7. Interactive notebook
```bash
jupyter notebook Car_Object_Detection.ipynb
```

---

## Model Architecture

```
Input (224×224×3)
      │
ResNet-50 backbone  ← ImageNet weights (frozen during warm-up)
      │
GlobalAveragePooling2D
      │
Dropout(0.5) → Dense(256, ReLU) → BatchNorm → Dropout(0.5)
      │
Dense(1, Sigmoid)  → P(image contains a car)
```

**Training strategy:**

| Phase | Epochs | LR | Backbone |
|-------|--------|----|---------|
| Warm-up | 10 | 1e-3 | Frozen |
| Fine-tune | 10 | 1e-5 | Top 30 layers unlocked |

---

## Metrics Computed

| Metric | Description |
|--------|-------------|
| **Accuracy** | Fraction of correct predictions |
| **Precision** | TP / (TP + FP) |
| **Recall** | TP / (TP + FN) |
| **F1** | Harmonic mean of Precision & Recall |
| **AUC-ROC** | Area under the ROC curve |
| **Avg Precision** | Area under the PR curve |
| **Inference time** | ms per image on test hardware |

---

## Outputs

After a full run you will find:

- `results/metrics_summary.csv` — one row per optimiser with all metrics
- `results/plots/roc_curves.png` — ROC curves for all optimisers
- `results/plots/pr_curves.png` — Precision-Recall curves
- `results/plots/confusion_matrices.png` — confusion matrices
- `results/plots/optimiser_comparison_bar.png` — grouped bar chart
- `results/plots/training_curves.png` — loss & accuracy over epochs

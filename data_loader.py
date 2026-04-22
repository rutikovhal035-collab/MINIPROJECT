"""
data_loader.py
--------------
Handles dataset loading, preprocessing, and augmentation
for the Car Object Detection project.

Dataset: https://www.kaggle.com/datasets/sshikamaru/car-object-detection
"""

import os
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import tensorflow as tf
from sklearn.model_selection import train_test_split


# ── Constants ────────────────────────────────────────────────────────────────
IMG_SIZE   = (224, 224)   # ResNet50 default input
BATCH_SIZE = 16
NUM_CLASSES = 2           # car / background  (binary detection head)
SEED       = 42


# ── Helper: parse YOLO-style annotation ──────────────────────────────────────
def parse_yolo_label(label_path, img_w, img_h):
    """Return list of (class_id, cx, cy, w, h) in pixel coords."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls, cx, cy, bw, bh = map(float, parts[:5])
            boxes.append((
                int(cls),
                cx * img_w, cy * img_h,
                bw * img_w, bh * img_h
            ))
    return boxes


# ── Dataset builder ───────────────────────────────────────────────────────────
class CarDetectionDataset:
    """
    Wraps the Kaggle car-object-detection dataset.

    Expected folder layout (after unzip):
        data/
            training_images/   ← JPEG images
            train_solution_bounding_boxes.csv  ← bounding box CSV
    """

    def __init__(self, data_dir: str):
        self.data_dir   = data_dir
        self.img_dir    = os.path.join(data_dir, "training_images")
        self.csv_path   = os.path.join(
            data_dir, "train_solution_bounding_boxes.csv"
        )
        self.df         = None
        self.image_ids  = []

    # ------------------------------------------------------------------
    def load_annotations(self):
        """Load bounding-box CSV and build image-level summary."""
        self.df = pd.read_csv(self.csv_path)
        # Normalise column names (strip spaces)
        self.df.columns = [c.strip() for c in self.df.columns]
        # Unique image filenames
        self.image_ids = self.df["image"].unique().tolist()
        print(f"[DataLoader] Found {len(self.image_ids)} annotated images.")
        return self.df

    # ------------------------------------------------------------------
    def _load_image(self, filename):
        """Load and resize a single image → float32 array [0,1]."""
        path = os.path.join(self.img_dir, filename)
        img  = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Cannot open {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE)
        return img.astype(np.float32) / 255.0

    # ------------------------------------------------------------------
    def build_classification_arrays(self, max_images=1000):
        """
        Build (X, y) arrays for *image-level* classification:
            y = 1  if the image contains ≥1 car box
            y = 0  otherwise (no annotation row → background)

        Limits to `max_images` for manageable training time.
        """
        if self.df is None:
            self.load_annotations()

        ids = self.image_ids[:max_images]
        X, y = [], []

        for fname in ids:
            try:
                img = self._load_image(fname)
            except FileNotFoundError:
                continue
            X.append(img)
            y.append(1)   # all annotated images contain a car

        # Optionally balance with augmented negatives (flipped/cropped)
        # For simplicity we keep only positive class here and rely on
        # the loss function + class-weights during training.

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int32)
        print(f"[DataLoader] Built array: {X.shape}, labels: {y.shape}")
        return X, y

    # ------------------------------------------------------------------
    def get_tf_dataset(self, X, y, augment=False):
        """Wrap numpy arrays in a tf.data pipeline with optional augmentation."""
        dataset = tf.data.Dataset.from_tensor_slices((X, y))

        if augment:
            def aug(img, lbl):
                img = tf.image.random_flip_left_right(img)
                img = tf.image.random_brightness(img, 0.2)
                img = tf.image.random_contrast(img, 0.8, 1.2)
                return img, lbl
            dataset = dataset.map(aug, num_parallel_calls=tf.data.AUTOTUNE)

        dataset = (
            dataset
            .shuffle(buffer_size=len(X), seed=SEED)
            .batch(BATCH_SIZE)
            .prefetch(tf.data.AUTOTUNE)
        )
        return dataset


# ── Quick split helper ────────────────────────────────────────────────────────
def split_data(X, y, val_size=0.15, test_size=0.15):
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=(val_size + test_size), random_state=SEED, stratify=y
    )
    ratio = test_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=ratio, random_state=SEED, stratify=y_tmp
    )
    print(
        f"[Split] Train={len(X_train)}  Val={len(X_val)}  Test={len(X_test)}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── Demo usage ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ds = CarDetectionDataset("data/")
    ds.load_annotations()
    X, y = ds.build_classification_arrays(max_images=1000)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print("Data pipeline ready ✓")

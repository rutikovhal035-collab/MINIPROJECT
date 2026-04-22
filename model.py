"""
model.py
--------
ResNet-50 transfer-learning model for Car Object Detection.

NOTE: ResNet50 is built with input_tensor=x so its layers are inlined
      FLAT into the parent model. unfreeze_top_layers() works directly
      on model.layers — it never calls model.get_layer("resnet50").
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50

IMG_SIZE = (224, 224, 3)
DROPOUT  = 0.5

# Custom head layer names — NOT part of the ResNet backbone
_HEAD_LAYERS = {"input_image", "gap", "drop1", "fc1", "bn_head", "drop2", "output"}


def build_resnet50_model(
    input_shape=IMG_SIZE,
    num_classes: int = 1,
    freeze_base: bool = True,
    dropout: float = DROPOUT,
) -> Model:
    """
    Build ResNet-50 binary classifier for car detection.
    ResNet layers are inlined flat — no sub-layer named 'resnet50'.
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    # ResNet50 pre-processing (scales pixels to [-1, 1] range)
    x = tf.keras.applications.resnet50.preprocess_input(inputs)

    # Build ResNet50 with input_tensor so layers inline into this model
    base = ResNet50(
        weights="imagenet",
        include_top=False,
        input_tensor=x,
    )

    # Freeze or unfreeze entire backbone
    for layer in base.layers:
        layer.trainable = not freeze_base

    # Custom head on top of ResNet output
    x = base.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="drop1")(x)
    x = layers.Dense(256, activation="relu", name="fc1")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dropout(dropout, name="drop2")(x)

    if num_classes == 1:
        outputs = layers.Dense(1, activation="sigmoid", name="output")(x)
    else:
        outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = Model(inputs=inputs, outputs=outputs, name="CarDetector_ResNet50")
    return model


def unfreeze_top_layers(model: Model, n_layers: int = 30) -> Model:
    """
    Unfreeze the last n_layers of the ResNet backbone for fine-tuning.

    Works on a FLAT model (no sub-layer named 'resnet50') by filtering
    out the custom head layers and unfreezing the last n backbone layers.
    """
    backbone_layers = [
        layer for layer in model.layers
        if layer.name not in _HEAD_LAYERS
    ]

    for layer in backbone_layers[-n_layers:]:
        layer.trainable = True

    trainable_count = sum(1 for l in model.layers if l.trainable)
    print(
        f"[Model] Unfroze last {n_layers} backbone layers. "
        f"Total trainable layers now: {trainable_count}/{len(model.layers)}"
    )
    return model


if __name__ == "__main__":
    m = build_resnet50_model()
    m.summary(line_length=90)
    backbone = [l for l in m.layers if l.name not in _HEAD_LAYERS]
    print(f"\nBackbone layers : {len(backbone)}")
    print(f"Head layers     : {len(_HEAD_LAYERS)}")
    print(f"Total layers    : {len(m.layers)}")

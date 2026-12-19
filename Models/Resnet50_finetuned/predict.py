"""
predict.py  -  template for one model folder inside the repo.

Every teammate copies this file into models/<their_name>/ and fills in ONLY the
three places marked with  # TODO.  The GUI and the tests call just one function:

    predict(image_path) -> {"label": str, "confidence": float, "probs": {label: prob}}

Do not change the name or the return format of predict().
"""

import json
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# TODO 1: file names of YOUR model and class mapping (inside this folder)
# ---------------------------------------------------------------------------
MODEL_FILE = "best_finetuned.keras"      # e.g. best_finetuned.keras / model.pt
CLASS_FILE = "class_indices.json"        # {"class_name": index, ...}

# ---------------------------------------------------------------------------
# TODO 2: input size used in training
# ---------------------------------------------------------------------------
IMG_SIZE = (224, 224)                    # (width, height)

_model = None
_class_names = None


def _load_class_names():
    """Class names ordered by their index. Always map by NAME, never by a fixed number."""
    with open(os.path.join(HERE, CLASS_FILE), "r", encoding="utf-8") as f:
        indices = json.load(f)
    return [name for name, _ in sorted(indices.items(), key=lambda kv: kv[1])]


def _load_model():
    """Loads the model once and keeps it in memory."""
    global _model
    if _model is None:
        # Keras example. For PyTorch / YOLO replace these two lines with your loader.
        from tensorflow import keras
        _model = keras.models.load_model(os.path.join(HERE, MODEL_FILE))
    return _model


def _preprocess(image_path):
    """
    TODO 3: must be EXACTLY the same preprocessing used in training.
    Default below = ResNet50 preprocess_input at 224x224.
    Replace it with yours (/255, CLAHE, G-channel, ImageNet mean/std, ...).
    """
    from tensorflow.keras.applications.resnet50 import preprocess_input

    img = Image.open(image_path).convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype="float32")
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)       # shape (1, H, W, 3)


def _forward(batch):
    """Returns a probability vector. Keras version; change it for PyTorch."""
    model = _load_model()
    probs = model.predict(batch, verbose=0)[0]
    return np.asarray(probs, dtype="float64")


def predict(image_path):
    global _class_names
    if _class_names is None:
        _class_names = _load_class_names()

    probs = _forward(_preprocess(image_path))
    best = int(np.argmax(probs))
    return {
        "label": _class_names[best],
        "confidence": float(probs[best]),
        "probs": {name: float(p) for name, p in zip(_class_names, probs)},
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("usage: python predict.py <image_path>")
        raise SystemExit(1)
    result = predict(sys.argv[1])
    print(result["label"], round(result["confidence"], 4))

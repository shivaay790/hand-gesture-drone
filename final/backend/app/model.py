from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import os

# Force Keras 3 Torch backend to load .keras reliably regardless of external env
os.environ["KERAS_BACKEND"] = "torch"
from keras.models import load_model


GESTURE_LABELS = ["back", "down", "flip", "front", "left", "right", "up"]


class GestureClassifier:
    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self.model = load_model(self.model_path.as_posix())

    @staticmethod
    def _pack_features(handedness: int, landmarks: np.ndarray) -> np.ndarray:
        # handedness: scalar 0/1, landmarks: (21,2) normalized
        flat = landmarks.reshape(-1)  # 42
        features = np.concatenate(([handedness], flat), axis=0)
        return features.astype(np.float32)[np.newaxis, ...]  # (1, 43)

    def predict(self, handedness: int, landmarks: np.ndarray) -> Tuple[str, float, np.ndarray]:
        x = self._pack_features(handedness, landmarks)
        logits = self.model.predict(x, verbose=0)[0]
        probs = logits if logits.ndim == 1 else logits.squeeze()
        idx = int(np.argmax(probs))
        return GESTURE_LABELS[idx], float(probs[idx]), probs.tolist()



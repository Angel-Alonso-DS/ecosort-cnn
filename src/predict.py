# Motor único de inferencia y preprocesamiento para EcoSort-CNN.
# Define `preprocess_rgb()` como función única compartida por predict.py,
# evaluate.py y demo/app_opencv.py, garantizando paridad exacta con
# ImageDataGenerator(interpolation=INTERPOLATION, rescale=RESCALE).

import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

from config import (
    CLASS_NAMES_PATH,
    CONTAINER_PROFILES,
    DEFAULT_UNKNOWN_THRESHOLD,
    IMG_SIZE,
    INTERPOLATION,
    RESCALE,
)

_PIL_RESAMPLING = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
}


def preprocess_rgb(rgb_uint8: np.ndarray) -> np.ndarray:
    # Convierte arreglo RGB uint8 (H, W, 3) a tensor float32 (140, 140, 3) en [0, 1].

    if INTERPOLATION not in _PIL_RESAMPLING:
        raise ValueError(f"Interpolación no soportada: {INTERPOLATION}")
    img = Image.fromarray(rgb_uint8).resize(
        (IMG_SIZE[1], IMG_SIZE[0]), _PIL_RESAMPLING[INTERPOLATION]
    )
    return np.asarray(img, dtype=np.float32) * RESCALE


class EcoSortPredictor:
    def __init__(
        self,
        model_path: Path | str,
        class_names_path: Path | str = CLASS_NAMES_PATH,
        calibration_path: Path | str | None = None,
        profile: str = "cdmx_2026",
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modelo no encontrado: {self.model_path}")

        self.model = tf.keras.models.load_model(self.model_path)

        with open(class_names_path, "r", encoding="utf-8") as f:
            self.class_names: list[str] = json.load(f)

        self.tau = DEFAULT_UNKNOWN_THRESHOLD
        if calibration_path and Path(calibration_path).exists():
            with open(calibration_path, "r", encoding="utf-8") as f:
                cal = json.load(f)
                self.tau = float(cal.get("tau", DEFAULT_UNKNOWN_THRESHOLD))

        if profile not in CONTAINER_PROFILES:
            raise ValueError(
                f"Perfil inválido '{profile}'. Opciones: {list(CONTAINER_PROFILES.keys())}"
            )
        self.profile = profile
        self.profile_map = CONTAINER_PROFILES[profile]

    def preprocess_bgr(self, frame_bgr: np.ndarray) -> np.ndarray:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = preprocess_rgb(frame_rgb)
        return np.expand_dims(tensor, axis=0)

    def predict_probs_bgr(self, frame_bgr: np.ndarray) -> np.ndarray:
        tensor = self.preprocess_bgr(frame_bgr)
        return self.model(tensor, training=False).numpy()[0]

    def format_prediction(self, probs: np.ndarray) -> dict:
        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        raw_class = self.class_names[top_idx]

        is_unknown = confidence < self.tau
        if is_unknown:
            label = "desconocido"
            container = "Verificar manualmente (si es pila o electronico, llevar a acopio especial)"
        else:
            label = raw_class
            container = self.profile_map.get(raw_class, "Revisar disposicion")

        return {
            "label": label,
            "raw_top_class": raw_class,
            "confidence": round(confidence, 4),
            "tau": self.tau,
            "is_unknown": is_unknown,
            "profile": self.profile,
            "container_action": container,
            "probabilities": {
                cls: round(float(p), 4) for cls, p in zip(self.class_names, probs)
            },
        }

    def predict_bgr(self, frame_bgr: np.ndarray) -> dict:
        probs = self.predict_probs_bgr(frame_bgr)
        return self.format_prediction(probs)

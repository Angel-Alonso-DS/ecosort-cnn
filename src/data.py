# Generadores de datos con ImageDataGenerator para EcoSort-CNN.
# Utiliza exactamente la misma función de interpolación (INTERPOLATION) que
# evaluate.py y predict.py para eliminar train/serve skew.

import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_SEED,
    IMG_SIZE,
    INTERPOLATION,
    RESCALE,
    SPLIT_DIR,
)


def compute_balanced_class_weights(classes: np.ndarray) -> dict[int, float]:
    # Calcula pesos balanceados n_samples / (n_classes * n_samples_j) en NumPy."
    unique_classes, counts = np.unique(classes, return_counts=True)
    total_samples = len(classes)
    num_classes = len(unique_classes)
    weights = {}
    for cls_idx, count in zip(unique_classes, counts):
        weights[int(cls_idx)] = float(total_samples / (num_classes * count))
    return weights


def create_generators(batch_size: int = DEFAULT_BATCH_SIZE, seed: int = DEFAULT_SEED):
    train_dir = SPLIT_DIR / "train"
    val_dir = SPLIT_DIR / "val"
    test_dir = SPLIT_DIR / "test"

    if not train_dir.exists() or not val_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            f"No se encontraron las particiones en {SPLIT_DIR}. Ejecuta primero: python src/split_data.py"
        )

    train_datagen = ImageDataGenerator(
        rescale=RESCALE,
        rotation_range=20,
        width_shift_range=0.10,
        height_shift_range=0.10,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=(0.85, 1.15),
        fill_mode="nearest",
    )

    eval_datagen = ImageDataGenerator(rescale=RESCALE)

    train_gen = train_datagen.flow_from_directory(
        directory=str(train_dir),
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        interpolation=INTERPOLATION,
        shuffle=True,
        seed=seed,
    )

    val_gen = eval_datagen.flow_from_directory(
        directory=str(val_dir),
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        interpolation=INTERPOLATION,
        shuffle=False,
    )

    test_gen = eval_datagen.flow_from_directory(
        directory=str(test_dir),
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        interpolation=INTERPOLATION,
        shuffle=False,
    )

    class_weights = compute_balanced_class_weights(train_gen.classes)
    return train_gen, val_gen, test_gen, class_weights

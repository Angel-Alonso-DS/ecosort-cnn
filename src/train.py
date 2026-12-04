# Entrenamiento reproducible para EcoSort-CNN.
# Soporta ejecución multi-semilla (--seeds 42 123 777), callbacks estándar
# vistos en clase (EarlyStopping y ModelCheckpoint), uso de class_weight,
# exportación dinámica de class_names.json y gráficas de curvas en Agg.

import argparse
import json
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from config import CLASS_NAMES_PATH, MODELS_DIR, RESULTS_DIR, SEEDS
from data import create_generators
from models import get_model_builder


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def plot_training_curves(history_dict: dict, output_path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history_dict["accuracy"], label="Train Accuracy")
    axes[0].plot(history_dict["val_accuracy"], label="Val Accuracy")
    axes[0].set_title(f"{title} - Accuracy")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history_dict["loss"], label="Train Loss")
    axes[1].plot(history_dict["val_loss"], label="Val Loss")
    axes[1].set_title(f"{title} - Loss")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def train_single_seed(model_name: str, epochs: int, batch_size: int, seed: int) -> dict:
    print("==========================================")
    print(f"Entrenando modelo='{model_name}' | seed={seed} | epochs={epochs}")
    print("==========================================")

    set_global_seed(seed)
    train_gen, val_gen, _, class_weights = create_generators(
        batch_size=batch_size, seed=seed
    )

    # Guardar mapeo dinámico índice -> nombre de clase
    idx_to_class = {v: k for k, v in train_gen.class_indices.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2, ensure_ascii=False)

    builder = get_model_builder(model_name)
    model = builder()

    checkpoint_path = MODELS_DIR / f"modelo_{model_name}_seed{seed}.keras"
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    hist_dict = {k: [float(x) for x in v] for k, v in history.history.items()}
    curve_path = RESULTS_DIR / f"curvas_{model_name}_seed{seed}.png"
    plot_training_curves(
        hist_dict, curve_path, f"EcoSort-CNN ({model_name} - seed {seed})"
    )

    best_val_acc = max(hist_dict["val_accuracy"])
    best_val_loss = min(hist_dict["val_loss"])
    print(
        f"Finalizado seed={seed} -> Mejor val_loss={best_val_loss:.4f} | val_acc={best_val_acc:.4f}"
    )

    return {
        "seed": seed,
        "epochs_ran": len(hist_dict["loss"]),
        "best_val_loss": round(best_val_loss, 4),
        "best_val_accuracy": round(best_val_acc, 4),
        "model_path": str(checkpoint_path),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Entrenamiento reproducible EcoSort-CNN"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mejorada",
        choices=["clase", "mejorada", "baseline_tl"],
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = parser.parse_args()

    results = []
    for seed in args.seeds:
        res = train_single_seed(args.model, args.epochs, args.batch_size, seed)
        results.append(res)

    summary_path = RESULTS_DIR / f"train_summary_{args.model}.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {"model": args.model, "runs": results}, f, indent=2, ensure_ascii=False
        )

    print(f"Resumen de entrenamiento guardado en: {summary_path}")


if __name__ == "__main__":
    main()

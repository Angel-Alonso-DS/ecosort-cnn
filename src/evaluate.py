"""
Evaluación rigurosa de modelos CNN para EcoSort-CNN.
Calcula métricas en NumPy (sin scikit-learn), calibra el umbral τ sobre
validación in-distribution (sin data leakage), evalúa rechazo en OOD
(desglosado por clase y monitoreo crítico de battery -> metal), evalúa
perfiles de contenedor (Binario y CDMX 2026), calcula IC de Wilson en
capturas reales y mide latencia en CPU.
"""

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image

from config import (
    CLASS_NAMES_PATH,
    CONTAINER_PROFILES,
    IMG_SIZE,
    MODELS_DIR,
    OOD_CLASSES,
    OUT_OF_CLASS_DIR,
    REAL_WORLD_DIR,
    RESCALE,
    RESULTS_DIR,
    TARGET_ID_COVERAGE,
)
from data import create_generators


def compute_confusion_matrix_numpy(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def compute_classification_metrics_numpy(
    cm: np.ndarray, class_names: list[str]
) -> dict:
    per_class = {}
    precisions, recalls, f1s = [], [], []

    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (
            float(2 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )

        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": int(cm[i, :].sum()),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    accuracy = float(np.trace(cm) / cm.sum()) if cm.sum() > 0 else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(np.mean(precisions)), 4),
        "macro_recall": round(float(np.mean(recalls)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
    }


def wilson_confidence_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p_hat = k / n
    denom = 1 + (z**2) / n
    center = p_hat + (z**2) / (2 * n)
    margin = z * math.sqrt((p_hat * (1 - p_hat) + (z**2) / (4 * n)) / n)
    low = max(0.0, (center - margin) / denom)
    high = min(1.0, (center + margin) / denom)
    return (round(low, 4), round(high, 4))


def plot_confusion_matrix(
    cm: np.ndarray, class_names: list[str], output_path: Path, title: str
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="Etiqueta Real",
        xlabel="Predicción del Modelo",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def calibrate_threshold_id(
    val_probs: np.ndarray, target_coverage: float = TARGET_ID_COVERAGE
) -> float:
    max_probs = np.max(val_probs, axis=1)
    quantile = max(0.0, min(1.0, 1.0 - target_coverage))
    tau = float(np.quantile(max_probs, quantile))
    return round(tau, 4)


def load_images_from_folder(folder: Path) -> np.ndarray:
    images = []
    if not folder.exists():
        return np.empty((0, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32)

    for img_path in sorted(folder.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        try:
            with Image.open(img_path) as img:
                img_rgb = img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
                arr = np.asarray(img_rgb, dtype=np.float32) * RESCALE
                images.append(arr)
        except Exception:
            continue

    if not images:
        return np.empty((0, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32)
    return np.stack(images, axis=0)


def evaluate_ood(model: tf.keras.Model, class_names: list[str], tau: float) -> dict:
    ood_report = {}
    metal_idx = class_names.index("metal") if "metal" in class_names else -1

    for ood_cls in OOD_CLASSES:
        cls_dir = OUT_OF_CLASS_DIR / ood_cls
        x_ood = load_images_from_folder(cls_dir)
        if len(x_ood) == 0:
            ood_report[ood_cls] = {"count": 0, "note": "Sin imágenes disponibles"}
            continue

        probs = model.predict(x_ood, batch_size=32, verbose=0)
        max_probs = np.max(probs, axis=1)
        preds = np.argmax(probs, axis=1)

        rejected = max_probs < tau
        accepted = ~rejected

        entry = {
            "count": int(len(x_ood)),
            "rejection_rate_tpr_ood": round(float(np.mean(rejected)), 4),
            "false_acceptance_rate_fpr": round(float(np.mean(accepted)), 4),
            "mean_max_confidence": round(float(np.mean(max_probs)), 4),
        }

        if ood_cls == "battery" and metal_idx != -1:
            accepted_as_metal = np.sum(accepted & (preds == metal_idx))
            entry["critical_false_accept_as_metal_count"] = int(accepted_as_metal)
            entry["critical_false_accept_as_metal_rate"] = round(
                float(accepted_as_metal / len(x_ood)), 4
            )

        ood_report[ood_cls] = entry

    return ood_report


def evaluate_container_profiles(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]
) -> dict:
    profile_metrics = {}
    for profile_name, mapping in CONTAINER_PROFILES.items():
        correct = 0
        total = len(y_true)
        for t_idx, p_idx in zip(y_true, y_pred):
            true_cls = class_names[int(t_idx)]
            pred_cls = class_names[int(p_idx)]
            if mapping.get(true_cls) == mapping.get(pred_cls):
                correct += 1
        acc = correct / total if total > 0 else 0.0
        profile_metrics[profile_name] = {
            "container_accuracy": round(float(acc), 4),
            "correct": int(correct),
            "total": int(total),
        }
    return profile_metrics


def evaluate_real_world_shift(
    model: tf.keras.Model, class_names: list[str], tau: float
) -> dict:
    if not REAL_WORLD_DIR.exists():
        return {
            "status": "Carpeta data/real_world/ no encontrada (pendiente de capturas propias)"
        }

    per_class = {}
    total_valid = 0
    total_accepted_valid = 0
    total_correct_accepted = 0

    for idx, cls_name in enumerate(class_names):
        cls_dir = REAL_WORLD_DIR / cls_name
        x_real = load_images_from_folder(cls_dir)
        n = len(x_real)
        if n == 0:
            continue

        probs = model.predict(x_real, batch_size=16, verbose=0)
        max_probs = np.max(probs, axis=1)
        preds = np.argmax(probs, axis=1)

        accepted_mask = max_probs >= tau
        n_acc = int(np.sum(accepted_mask))
        n_corr_acc = int(np.sum(accepted_mask & (preds == idx)))
        n_corr_all = int(np.sum(preds == idx))

        total_valid += n
        total_accepted_valid += n_acc
        total_correct_accepted += n_corr_acc

        per_class[cls_name] = {
            "n": n,
            "raw_accuracy": round(n_corr_all / n, 4),
            "raw_wilson_95_ci": wilson_confidence_interval(n_corr_all, n),
            "coverage_at_tau": round(n_acc / n, 4),
            "selective_accuracy": round(n_corr_acc / n_acc, 4) if n_acc > 0 else 0.0,
        }

    ood_real = {}
    for special_folder in ["fondo_vacio", "manos", "otros_real"]:
        x_sp = load_images_from_folder(REAL_WORLD_DIR / special_folder)
        if len(x_sp) > 0:
            probs = model.predict(x_sp, batch_size=16, verbose=0)
            rejected = np.max(probs, axis=1) < tau
            ood_real[special_folder] = {
                "n": int(len(x_sp)),
                "rejection_rate": round(float(np.mean(rejected)), 4),
            }

    return {
        "total_in_distribution_real": total_valid,
        "overall_coverage_at_tau": round(total_accepted_valid / total_valid, 4)
        if total_valid > 0
        else 0.0,
        "overall_selective_accuracy": round(
            total_correct_accepted / total_accepted_valid, 4
        )
        if total_accepted_valid > 0
        else 0.0,
        "per_class": per_class,
        "real_world_ood": ood_real,
    }


def benchmark_latency_cpu(
    model: tf.keras.Model, n_warmup: int = 10, n_runs: int = 100
) -> dict:
    dummy_input = np.random.rand(1, IMG_SIZE[0], IMG_SIZE[1], 3).astype(np.float32)
    with tf.device("/CPU:0"):
        for _ in range(n_warmup):
            _ = model(dummy_input, training=False)

        latencies_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(dummy_input, training=False)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    arr = np.array(latencies_ms)
    return {
        "device": "CPU:0 (batch=1, end-to-end tensor)",
        "runs": n_runs,
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluación integral EcoSort-CNN")
    parser.add_argument(
        "--model",
        type=str,
        default="mejorada",
        choices=["clase", "mejorada", "baseline_tl"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--coverage", type=float, default=TARGET_ID_COVERAGE)
    args = parser.parse_args()

    model_path = MODELS_DIR / f"modelo_{args.model}_seed{args.seed}.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"No se encontró el modelo entrenado: {model_path}")

    print(f"Cargando modelo desde {model_path}...")
    model = tf.keras.models.load_model(model_path)

    _, val_gen, test_gen, _ = create_generators(seed=args.seed)
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    else:
        idx_to_class = {v: k for k, v in test_gen.class_indices.items()}
        class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    val_gen.reset()
    val_probs = model.predict(val_gen, verbose=0)
    tau = calibrate_threshold_id(val_probs, target_coverage=args.coverage)
    print(
        f"Umbral τ calibrado en validación ID (cobertura objetivo={args.coverage:.0%}): τ = {tau}"
    )

    cal_path = MODELS_DIR / f"calibration_{args.model}_seed{args.seed}.json"
    with open(cal_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": args.model,
                "seed": args.seed,
                "tau": tau,
                "target_coverage": args.coverage,
            },
            f,
            indent=2,
        )

    test_gen.reset()
    test_probs = model.predict(test_gen, verbose=0)
    y_true = test_gen.classes
    y_pred = np.argmax(test_probs, axis=1)
    test_max_probs = np.max(test_probs, axis=1)

    cm = compute_confusion_matrix_numpy(y_true, y_pred, len(class_names))
    id_metrics = compute_classification_metrics_numpy(cm, class_names)
    test_coverage = float(np.mean(test_max_probs >= tau))

    accepted_test = test_max_probs >= tau
    selective_test_acc = (
        float(np.mean(y_pred[accepted_test] == y_true[accepted_test]))
        if np.any(accepted_test)
        else 0.0
    )

    cm_path = RESULTS_DIR / f"matriz_confusion_{args.model}_seed{args.seed}.png"
    plot_confusion_matrix(
        cm,
        class_names,
        cm_path,
        f"Matriz de Confusión ({args.model} - seed {args.seed})",
    )

    container_metrics = evaluate_container_profiles(y_true, y_pred, class_names)
    ood_metrics = evaluate_ood(model, class_names, tau)
    real_world_metrics = evaluate_real_world_shift(model, class_names, tau)
    latency_metrics = benchmark_latency_cpu(model)

    full_report = {
        "model": args.model,
        "seed": args.seed,
        "tau_calibrated": tau,
        "id_test_metrics": id_metrics,
        "id_test_coverage_at_tau": round(test_coverage, 4),
        "id_test_selective_accuracy_at_tau": round(selective_test_acc, 4),
        "container_profiles_accuracy": container_metrics,
        "ood_blind_evaluation": ood_metrics,
        "real_world_domain_shift": real_world_metrics,
        "cpu_latency_benchmark": latency_metrics,
    }

    report_path = RESULTS_DIR / f"metricas_reporte_{args.model}_seed{args.seed}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)

    print(f"=== RESUMEN DE EVALUACIÓN ({args.model} | seed={args.seed}) ===")
    print(
        f"Accuracy ID-Test:   {id_metrics['accuracy']:.4f} | Macro-F1: {id_metrics['macro_f1']:.4f}"
    )
    print(
        f"Cobertura ID-Test:  {test_coverage:.4f} | Acc Selectiva: {selective_test_acc:.4f}"
    )
    print(
        f"Latencia CPU (p50): {latency_metrics['median_ms']} ms (p95: {latency_metrics['p95_ms']} ms)"
    )
    print(f"Reporte guardado en: {report_path}")


if __name__ == "__main__":
    main()

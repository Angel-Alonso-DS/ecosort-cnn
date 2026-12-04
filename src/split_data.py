# Preparación, limpieza y partición estratificada del dataset para EcoSort-CNN.
# 1. Detecta automáticamente las 12 carpetas originales dentro de data/raw/.
# 2. Valida integridad y convierte imágenes a RGB.
# 3. Ejecuta deduplicación perceptual global (dHash 64-bit) sobre las 12 clases
#    juntas, eliminando duplicados intra-clase y colisiones inter-clase (ID vs OOD).
# 4. Aplica submuestreo estratificado en subclases de vidrio (white/brown/green).
# 5. Genera partición estratificada 70% train / 15% val / 15% test en data/split/
#    y exporta las 4 clases OOD limpias a data/out_of_class/.
# 6. Guarda conteos reales post-deduplicación en results/dataset_stats.json.

import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from config import (
    DEFAULT_SEED,
    DHASH_HASH_SIZE,
    DHASH_MAX_DISTANCE,
    GLASS_SUBCLASSES_CAPS,
    ID_CLASSES,
    OOD_CLASSES,
    OUT_OF_CLASS_DIR,
    RAW_DIR,
    RESULTS_DIR,
    SPLIT_DIR,
    SPLIT_RATIOS,
)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPECTED_RAW_CLASSES = {
    "biological",
    "cardboard",
    "metal",
    "paper",
    "plastic",
    "white-glass",
    "brown-glass",
    "green-glass",
    "battery",
    "clothes",
    "shoes",
    "trash",
}


def find_raw_class_dirs(raw_root: Path) -> dict[str, Path]:
    """Localiza las 12 carpetas de clase dentro de data/raw/ (soporta subcarpeta intermedia)."""
    if not raw_root.exists():
        raise FileNotFoundError(f"No existe la carpeta de datos crudos: {raw_root}")

    found: dict[str, Path] = {}
    for candidate in [raw_root] + [p for p in raw_root.rglob("*") if p.is_dir()]:
        if candidate.name in EXPECTED_RAW_CLASSES and candidate.name not in found:
            found[candidate.name] = candidate

    missing = EXPECTED_RAW_CLASSES - set(found.keys())
    if missing:
        raise FileNotFoundError(
            f"Faltan carpetas de clases en {raw_root}: {sorted(missing)}. "
            f"Encontradas: {sorted(found.keys())}"
        )
    return found


def compute_dhash(img_rgb: Image.Image, hash_size: int = DHASH_HASH_SIZE) -> int:
    """Calcula dHash de 64 bits (8x8 diferencias horizontales en escala de grises)."""
    gray = img_rgb.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.BILINEAR
    )
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    hash_val = 0
    for bit in bits:
        hash_val = (hash_val << 1) | int(bit)
    return hash_val


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def global_deduplication(
    class_dirs: dict[str, Path], seed: int = DEFAULT_SEED
) -> tuple[dict[str, list[Path]], dict]:
    """
    Deduplica globalmente sobre las 12 clases juntas.
    Prioriza conservar muestras ID sobre OOD en caso de colisión exacta/cercana,
    eliminando cualquier fuga entre conjuntos.
    """
    rng = random.Random(seed)
    all_records = []
    corrupt_count = 0

    # Ordenar procesando primero clases ID y luego OOD
    ordered_raw_classes = [
        c for c in EXPECTED_RAW_CLASSES if c not in OOD_CLASSES
    ] + OOD_CLASSES

    for raw_cls in ordered_raw_classes:
        folder = class_dirs[raw_cls]
        files = sorted(
            [p for p in folder.iterdir() if p.suffix.lower() in VALID_EXTENSIONS]
        )
        rng.shuffle(files)
        for img_path in files:
            try:
                with Image.open(img_path) as img:
                    img_rgb = img.convert("RGB")
                    h = compute_dhash(img_rgb)
                all_records.append((raw_cls, img_path, h))
            except Exception:
                corrupt_count += 1

    kept_hashes: list[tuple[str, int]] = []
    clean_by_class: dict[str, list[Path]] = defaultdict(list)
    intra_dups = 0
    inter_dups = 0

    for raw_cls, img_path, h in all_records:
        is_dup = False
        for existing_cls, existing_h in kept_hashes:
            if hamming_distance(h, existing_h) <= DHASH_MAX_DISTANCE:
                is_dup = True
                if existing_cls == raw_cls:
                    intra_dups += 1
                else:
                    inter_dups += 1
                break
        if not is_dup:
            kept_hashes.append((raw_cls, h))
            clean_by_class[raw_cls].append(img_path)

    dedup_stats = {
        "total_scanned": len(all_records) + corrupt_count,
        "corrupt_skipped": corrupt_count,
        "intra_class_duplicates_removed": intra_dups,
        "inter_class_collisions_removed": inter_dups,
        "total_unique_kept": sum(len(v) for v in clean_by_class.values()),
    }
    return clean_by_class, dedup_stats


def copy_as_rgb(src_path: Path, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        img_rgb = img.convert("RGB")
        # Guardar como JPEG limpio para estandarizar canales (3 canales RGB)
        out_file = dst_path.with_suffix(".jpg")
        img_rgb.save(out_file, format="JPEG", quality=95)


def main():
    print("Iniciando preparación y deduplicación global de EcoSort-CNN...")
    class_dirs = find_raw_class_dirs(RAW_DIR)
    clean_by_class, dedup_stats = global_deduplication(class_dirs, seed=DEFAULT_SEED)

    # Limpiar directorios destino previos para garantizar reproducibilidad
    if SPLIT_DIR.exists():
        shutil.rmtree(SPLIT_DIR)
    if OUT_OF_CLASS_DIR.exists():
        shutil.rmtree(OUT_OF_CLASS_DIR)

    rng = random.Random(DEFAULT_SEED)
    final_id_pool: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    glass_breakdown = {}

    # 1. Agrupar clases ID y aplicar submuestreo estratificado a subclases de vidrio
    for raw_cls, paths in clean_by_class.items():
        if raw_cls in OOD_CLASSES:
            continue
        if raw_cls in GLASS_SUBCLASSES_CAPS:
            cap = GLASS_SUBCLASSES_CAPS[raw_cls]
            selected = paths[:cap]
            glass_breakdown[raw_cls] = {
                "available_unique": len(paths),
                "selected_after_cap": len(selected),
            }
            for p in selected:
                final_id_pool["glass"].append((raw_cls, p))
        else:
            for p in paths:
                final_id_pool[raw_cls].append((raw_cls, p))

    # 2. Partición estratificada 70 / 15 / 15 en data/split/{train,val,test}/<clase>
    train_ratio, val_ratio, _ = SPLIT_RATIOS
    split_counts = {s: {} for s in ["train", "val", "test"]}

    for cls_name in ID_CLASSES:
        items = final_id_pool[cls_name]
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))

        splits = {
            "train": items[:n_train],
            "val": items[n_train : n_train + n_val],
            "test": items[n_train + n_val :],
        }

        for split_name, subset in splits.items():
            split_counts[split_name][cls_name] = len(subset)
            for idx, (orig_subcls, src_path) in enumerate(subset):
                dst_name = f"{orig_subcls}_{idx:04d}_{src_path.stem}.jpg"
                copy_as_rgb(src_path, SPLIT_DIR / split_name / cls_name / dst_name)

    # 3. Exportar clases OOD limpias a data/out_of_class/<clase>
    ood_counts = {}
    for ood_cls in OOD_CLASSES:
        paths = clean_by_class.get(ood_cls, [])
        ood_counts[ood_cls] = len(paths)
        for idx, src_path in enumerate(paths):
            dst_name = f"{ood_cls}_{idx:04d}_{src_path.stem}.jpg"
            copy_as_rgb(src_path, OUT_OF_CLASS_DIR / ood_cls / dst_name)

    # 4. Guardar estadísticas reales en JSON
    stats_report = {
        "seed": DEFAULT_SEED,
        "dhash_max_distance": DHASH_MAX_DISTANCE,
        "deduplication": dedup_stats,
        "glass_stratified_subsampling": glass_breakdown,
        "id_splits": split_counts,
        "id_totals_per_class": {
            c: sum(split_counts[s][c] for s in ["train", "val", "test"])
            for c in ID_CLASSES
        },
        "ood_counts": ood_counts,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stats_path = RESULTS_DIR / "dataset_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_report, f, indent=2, ensure_ascii=False)

    print("=== RESUMEN DE PARTICIÓN Y DEDUPLICACIÓN ===")
    print(
        f"Duplicados intra-clase eliminados: {dedup_stats['intra_class_duplicates_removed']}"
    )
    print(
        f"Colisiones inter-clase eliminadas: {dedup_stats['inter_class_collisions_removed']}"
    )
    for c in ID_CLASSES:
        tr = split_counts["train"][c]
        va = split_counts["val"][c]
        te = split_counts["test"][c]
        print(
            f"  {c:<12} -> train={tr:4d} | val={va:3d} | test={te:3d} (total={tr + va + te})"
        )
    print(f"Estadísticas guardadas en: {stats_path}")


if __name__ == "__main__":
    main()

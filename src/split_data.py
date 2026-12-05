# Preparación, limpieza y partición estratificada determinista para EcoSort-CNN.
# 1. Detecta las 12 carpetas originales dentro de data/raw/.
# 2. Ejecuta deduplicación perceptual global (dHash 64-bit) en orden fijo
#    (RAW_PROCESSING_ORDER) con RNG independiente por clase.
# 3. Exporta trazabilidad completa en results/dedup_removed.csv y desglosa
#    colisiones por tipo (intra_class, glass_subtypes, id_vs_id, id_vs_ood).
# 4. Aplica submuestreo estratificado en subclases de vidrio (white/brown/green).
# 5. Genera partición estratificada determinista 70/15/15 en data/split/ y
#    exporta las 4 clases OOD limpias a data/out_of_class/.
# 6. Exige --force antes de sobrescribir un split existente.

import argparse
import csv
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
    RAW_PROCESSING_ORDER,
    RESULTS_DIR,
    SPLIT_DIR,
    SPLIT_RATIOS,
)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPECTED_RAW_CLASSES = set(RAW_PROCESSING_ORDER)


def find_raw_class_dirs(raw_root: Path) -> dict[str, Path]:
    # Localiza las 12 carpetas de clase dentro de data/raw/ (soporta subcarpeta intermedia).

    if not raw_root.exists():
        raise FileNotFoundError(f"No existe la carpeta de datos crudos: {raw_root}")

    found: dict[str, Path] = {}
    for candidate in [raw_root] + sorted(
        [p for p in raw_root.rglob("*") if p.is_dir()]
    ):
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
    # Calcula dHash de 64 bits (8x8 diferencias horizontales en escala de grises).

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


def classify_collision(kept_cls: str, dup_cls: str) -> str:
    if kept_cls == dup_cls:
        return "intra_class"
    if kept_cls in GLASS_SUBCLASSES_CAPS and dup_cls in GLASS_SUBCLASSES_CAPS:
        return "glass_subtypes"
    kept_is_ood = kept_cls in OOD_CLASSES
    dup_is_ood = dup_cls in OOD_CLASSES
    if not kept_is_ood and not dup_is_ood:
        return "id_vs_id"
    if kept_is_ood and dup_is_ood:
        return "ood_vs_ood"
    return "id_vs_ood"


def global_deduplication(
    class_dirs: dict[str, Path], seed: int = DEFAULT_SEED
) -> tuple[dict[str, list[Path]], dict, list[dict]]:

    # Deduplica globalmente en orden fijo RAW_PROCESSING_ORDER usando un RNG
    # independiente por clase, garantizando determinismo total sin importar PYTHONHASHSEED.

    all_records = []
    corrupt_count = 0

    for raw_cls in RAW_PROCESSING_ORDER:
        folder = class_dirs[raw_cls]
        files = sorted(
            [p for p in folder.iterdir() if p.suffix.lower() in VALID_EXTENSIONS]
        )
        random.Random(f"{seed}-dedup-{raw_cls}").shuffle(files)
        for img_path in files:
            try:
                with Image.open(img_path) as img:
                    img_rgb = img.convert("RGB")
                    h = compute_dhash(img_rgb)
                all_records.append((raw_cls, img_path, h))
            except Exception:
                corrupt_count += 1

    kept_hashes: list[tuple[str, str, int]] = []
    clean_by_class: dict[str, list[Path]] = defaultdict(list)
    removed_log: list[dict] = []
    collision_breakdown = defaultdict(int)

    for raw_cls, img_path, h in all_records:
        is_dup = False
        for existing_cls, existing_name, existing_h in kept_hashes:
            dist = hamming_distance(h, existing_h)
            if dist <= DHASH_MAX_DISTANCE:
                is_dup = True
                ctype = classify_collision(existing_cls, raw_cls)
                collision_breakdown[ctype] += 1
                removed_log.append(
                    {
                        "removed_file": str(img_path.name),
                        "removed_class": raw_cls,
                        "kept_file": existing_name,
                        "kept_class": existing_cls,
                        "hamming_distance": dist,
                        "collision_type": ctype,
                    }
                )
                break
        if not is_dup:
            kept_hashes.append((raw_cls, img_path.name, h))
            clean_by_class[raw_cls].append(img_path)

    inter_total = (
        collision_breakdown["glass_subtypes"]
        + collision_breakdown["id_vs_id"]
        + collision_breakdown["id_vs_ood"]
        + collision_breakdown["ood_vs_ood"]
    )

    dedup_stats = {
        "total_scanned": len(all_records) + corrupt_count,
        "corrupt_skipped": corrupt_count,
        "intra_class_duplicates_removed": collision_breakdown["intra_class"],
        "inter_class_collisions_removed": inter_total,
        "inter_class_breakdown": {
            "glass_subtypes": collision_breakdown["glass_subtypes"],
            "id_vs_id": collision_breakdown["id_vs_id"],
            "id_vs_ood": collision_breakdown["id_vs_ood"],
            "ood_vs_ood": collision_breakdown["ood_vs_ood"],
        },
        "total_unique_kept": sum(len(v) for v in clean_by_class.values()),
    }
    return clean_by_class, dedup_stats, removed_log


def copy_as_rgb(src_path: Path, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        img_rgb = img.convert("RGB")
        out_file = dst_path.with_suffix(".jpg")
        img_rgb.save(out_file, format="JPEG", quality=95)


def run_split(
    raw_dir: Path = RAW_DIR,
    split_dir: Path = SPLIT_DIR,
    ood_dir: Path = OUT_OF_CLASS_DIR,
    results_dir: Path = RESULTS_DIR,
    seed: int = DEFAULT_SEED,
    force: bool = False,
) -> dict:
    if (split_dir.exists() or ood_dir.exists()) and not force:
        raise SystemExit(
            f"Los directorios {split_dir} o {ood_dir} ya existen. "
            "Usa --force únicamente si vas a regenerar el split y reentrenar todos los modelos."
        )

    print("Iniciando preparación y deduplicación global determinista de EcoSort-CNN...")
    class_dirs = find_raw_class_dirs(raw_dir)
    clean_by_class, dedup_stats, removed_log = global_deduplication(
        class_dirs, seed=seed
    )

    if split_dir.exists():
        shutil.rmtree(split_dir)
    if ood_dir.exists():
        shutil.rmtree(ood_dir)

    final_id_pool: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    glass_breakdown = {}

    for raw_cls in RAW_PROCESSING_ORDER:
        if raw_cls in OOD_CLASSES:
            continue
        paths = clean_by_class.get(raw_cls, [])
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

    train_ratio, val_ratio, _ = SPLIT_RATIOS
    split_counts = {s: {} for s in ["train", "val", "test"]}
    partition_manifest: dict[str, str] = {}

    for cls_name in ID_CLASSES:
        items = list(final_id_pool[cls_name])
        random.Random(f"{seed}-split-{cls_name}").shuffle(items)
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
                copy_as_rgb(src_path, split_dir / split_name / cls_name / dst_name)
                partition_manifest[f"{orig_subcls}/{src_path.name}"] = (
                    f"{split_name}/{cls_name}"
                )

    ood_counts = {}
    for ood_cls in OOD_CLASSES:
        paths = clean_by_class.get(ood_cls, [])
        ood_counts[ood_cls] = len(paths)
        for idx, src_path in enumerate(paths):
            dst_name = f"{ood_cls}_{idx:04d}_{src_path.stem}.jpg"
            copy_as_rgb(src_path, ood_dir / ood_cls / dst_name)
            partition_manifest[f"{ood_cls}/{src_path.name}"] = f"out_of_class/{ood_cls}"

    results_dir.mkdir(parents=True, exist_ok=True)
    dedup_csv_path = results_dir / "dedup_removed.csv"
    with open(dedup_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "removed_file",
                "removed_class",
                "kept_file",
                "kept_class",
                "hamming_distance",
                "collision_type",
            ],
        )
        writer.writeheader()
        writer.writerows(removed_log)

    stats_report = {
        "seed": seed,
        "deterministic_order": RAW_PROCESSING_ORDER,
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

    stats_path = results_dir / "dataset_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_report, f, indent=2, ensure_ascii=False)

    print("\n=== RESUMEN DE PARTICIÓN Y DEDUPLICACIÓN ===")
    print(
        f"Duplicados intra-clase eliminados: {dedup_stats['intra_class_duplicates_removed']}"
    )
    print(
        f"Colisiones inter-clase eliminadas: {dedup_stats['inter_class_collisions_removed']}"
    )
    print(f"  Desglose inter-clase: {dedup_stats['inter_class_breakdown']}")
    for c in ID_CLASSES:
        tr = split_counts["train"][c]
        va = split_counts["val"][c]
        te = split_counts["test"][c]
        print(
            f"  {c:<12} -> train={tr:4d} | val={va:3d} | test={te:3d} (total={tr + va + te})"
        )
    print(f"Estadísticas guardadas en: {stats_path}")
    print(f"Trazabilidad CSV guardada en: {dedup_csv_path}")

    return {"stats": stats_report, "manifest": partition_manifest}


def main():
    parser = argparse.ArgumentParser(
        description="Partición y deduplicación determinista EcoSort-CNN"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Permite sobrescribir data/split y data/out_of_class",
    )
    args = parser.parse_args()
    run_split(seed=args.seed, force=args.force)


if __name__ == "__main__":
    main()

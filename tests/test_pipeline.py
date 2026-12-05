# Pruebas automáticas de integridad para EcoSort-CNN:
# 1. Paridad exacta de preprocesamiento entre ImageDataGenerator y preprocess_rgb().
# 2. Determinismo del split bajo distintos valores de PYTHONHASHSEED.
# 3. Consistencia entre CLASS_NAMES_PATH y sorted(ID_CLASSES).

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from config import (
    CLASS_NAMES_PATH,
    ID_CLASSES,
    IMG_SIZE,
    INTERPOLATION,
    RAW_PROCESSING_ORDER,
    RESCALE,
)
from predict import preprocess_rgb


def test_preprocess_parity(tmp_path: Path):
    # El tensor generado por ImageDataGenerator y por preprocess_rgb debe ser idéntico.
    rng = np.random.default_rng(42)
    cls_dir = tmp_path / "biological"
    cls_dir.mkdir(parents=True, exist_ok=True)

    arr = rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8)
    img_path = cls_dir / "sample.jpg"
    Image.fromarray(arr).save(img_path, format="JPEG", quality=95)

    gen = ImageDataGenerator(rescale=RESCALE).flow_from_directory(
        directory=str(tmp_path),
        target_size=IMG_SIZE,
        batch_size=1,
        class_mode="categorical",
        interpolation=INTERPOLATION,
        shuffle=False,
    )
    tensor_from_gen = next(gen)[0][0]
    rgb_loaded = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    tensor_from_pred = preprocess_rgb(rgb_loaded)

    assert tensor_from_gen.shape == tensor_from_pred.shape
    assert np.allclose(tensor_from_gen, tensor_from_pred, atol=1e-6), (
        f"Desajuste máximo: {np.max(np.abs(tensor_from_gen - tensor_from_pred))}"
    )


def test_split_determinism_across_hashseeds(tmp_path: Path):
    # Dos ejecuciones con distinto PYTHONHASHSEED deben producir exactamente el mismo split.
    raw_dir = tmp_path / "raw"
    rng = np.random.default_rng(123)
    for cls_name in RAW_PROCESSING_ORDER:
        cdir = raw_dir / cls_name
        cdir.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            arr = rng.integers(0, 256, size=(40, 40, 3), dtype=np.uint8)
            Image.fromarray(arr).save(cdir / f"img_{i:02d}.jpg")

    manifests = []
    for idx, hash_seed in enumerate(["1", "999"]):
        out_split = tmp_path / f"split_{idx}"
        out_ood = tmp_path / f"ood_{idx}"
        out_res = tmp_path / f"res_{idx}"
        code = (
            f"import sys, json; sys.path.insert(0, {str(ROOT_DIR / 'src')!r}); "
            f"from pathlib import Path; from split_data import run_split; "
            f"r = run_split(Path({str(raw_dir)!r}), Path({str(out_split)!r}), "
            f"Path({str(out_ood)!r}), Path({str(out_res)!r}), seed=42, force=True); "
            f"print(json.dumps(r['manifest'], sort_keys=True))"
        )
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = hash_seed
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        last_line = proc.stdout.strip().splitlines()[-1]
        manifests.append(json.loads(last_line))

    assert manifests[0] == manifests[1], "El split varió al cambiar PYTHONHASHSEED."


def test_class_names_order():
    # Si models/class_names.json existe, debe coincidir con sorted(ID_CLASSES).
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            saved = json.load(f)
        assert saved == sorted(ID_CLASSES)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        test_preprocess_parity(tmp_p / "parity")
        test_split_determinism_across_hashseeds(tmp_p / "det")
        test_class_names_order()
    print("Todas las pruebas de integridad (test_pipeline.py) pasaron correctamente.")

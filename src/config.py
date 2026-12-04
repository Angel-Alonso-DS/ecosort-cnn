# Fuente única de verdad para EcoSort-CNN.
# Centraliza rutas multiplataforma (pathlib), hiperparámetros de imagen,
# definición de clases ID/OOD, submuestreo estratificado de vidrio,
# perfiles operativos de contenedores y umbrales de rechazo.

from pathlib import Path

# Rutas base del proyecto
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
SPLIT_DIR = DATA_DIR / "split"
OUT_OF_CLASS_DIR = DATA_DIR / "out_of_class"
REAL_WORLD_DIR = DATA_DIR / "real_world"

MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

# Parámetros de imagen y preprocesamiento (idénticos en train y predict)
IMG_SIZE = (140, 140)
IMG_CHANNELS = 3
INPUT_SHAPE = (IMG_SIZE[0], IMG_SIZE[1], IMG_CHANNELS)
RESCALE = 1.0 / 255.0

# Reproducibilidad y partición
DEFAULT_SEED = 42
SEEDS = [42, 123, 777]
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train, val, test

# Deduplicación perceptual (dHash 64 bits sobre las 12 clases juntas)
DHASH_HASH_SIZE = 8
DHASH_MAX_DISTANCE = (
    4  # Distancia de Hamming <= 4 se considera duplicado/casi-duplicado
)

# Clases activas In-Distribution (6 clases limpias y viables para cámara RGB)
ID_CLASSES = [
    "biological",
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
]
NUM_CLASSES = len(ID_CLASSES)

# Mapeo de subtipos de vidrio en el dataset crudo -> clase unificada 'glass'
# con topes de submuestreo estratificado para evitar dominancia de vidrio
GLASS_SUBCLASSES_CAPS = {
    "white-glass": 450,
    "brown-glass": 225,
    "green-glass": 225,
}

# Clases excluidas reservadas para evaluación ciega Out-Of-Distribution (OOD)
OOD_CLASSES = [
    "battery",
    "clothes",
    "shoes",
    "trash",
]

# Detección de incertidumbre / rechazo OOD
DEFAULT_UNKNOWN_THRESHOLD = 0.65
TARGET_ID_COVERAGE = 0.95  # Cobertura objetivo en validación ID para calibrar tau

# Perfiles configurables de separación de contenedores
CONTAINER_PROFILES = {
    "binario": {
        "biological": "Orgánico",
        "cardboard": "Inorgánico",
        "glass": "Inorgánico",
        "metal": "Inorgánico",
        "paper": "Inorgánico",
        "plastic": "Inorgánico",
    },
    "cdmx_2026": {
        "biological": "Orgánico (Contenedor Verde)",
        "cardboard": "Inorgánico Reciclable (Contenedor Gris)",
        "glass": "Inorgánico Reciclable (Contenedor Gris)",
        "metal": "Inorgánico Reciclable (Contenedor Gris)",
        "paper": "Inorgánico Reciclable (Contenedor Gris)",
        "plastic": "Inorgánico Reciclable (Contenedor Gris)",
    },
}

# Fuente única de verdad para EcoSort-CNN.
# Centraliza rutas multiplataforma (pathlib), hiperparámetros de imagen e interpolación,
# definición de clases ID/OOD, submuestreo estratificado de vidrio,
# perfiles operativos de contenedores, hiperparámetros de entrenamiento y umbrales.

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

# Parámetros de imagen y preprocesamiento (idénticos en train, evaluate y predict)
IMG_SIZE = (140, 140)
IMG_CHANNELS = 3
INPUT_SHAPE = (IMG_SIZE[0], IMG_SIZE[1], IMG_CHANNELS)
RESCALE = 1.0 / 255.0
INTERPOLATION = (
    "bilinear"  # Garantiza paridad exacta entre ImageDataGenerator y preprocess_rgb
)

# Reproducibilidad y partición
DEFAULT_SEED = 42
SEEDS = [42, 123, 777]
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train, val, test

# Hiperparámetros de entrenamiento
DEFAULT_EPOCHS = 30
DEFAULT_BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 6
LR_CLASE = 1e-3
LR_MEJORADA = 5e-4
LR_BASELINE_TL = 1e-3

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

# Orden determinista de procesamiento (elimina dependencia de iteración sobre set)
RAW_PROCESSING_ORDER = [
    "biological",
    "cardboard",
    "metal",
    "paper",
    "plastic",
    "white-glass",
    "brown-glass",
    "green-glass",
] + OOD_CLASSES

# Detección de incertidumbre / rechazo OOD
DEFAULT_UNKNOWN_THRESHOLD = 0.65
TARGET_ID_COVERAGE = 0.95  # Cobertura objetivo en validación ID para calibrar tau

# Perfiles configurables de separación de contenedores
CONTAINER_PROFILES = {
    "binario": {
        "biological": "Organico",
        "cardboard": "Inorganico",
        "glass": "Inorganico",
        "metal": "Inorganico",
        "paper": "Inorganico",
        "plastic": "Inorganico",
    },
    "cdmx_2026": {
        "biological": "Organico (Contenedor Verde)",
        "cardboard": "Inorganico Reciclable (Contenedor Gris)",
        "glass": "Inorganico Reciclable (Contenedor Gris)",
        "metal": "Inorganico Reciclable (Contenedor Gris)",
        "paper": "Inorganico Reciclable (Contenedor Gris)",
        "plastic": "Inorganico Reciclable (Contenedor Gris)",
    },
}

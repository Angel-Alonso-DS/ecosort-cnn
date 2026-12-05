# Arquitectura de Software y Diseño Experimental — EcoSort-CNN

## 1. Estructura Modular del Repositorio

Las rutas, dimensiones de imagen, método de interpolación e hiperparámetros están centralizados en `src/config.py`, evitando duplicación de código y garantizando paridad exacta entre entrenamiento, evaluación e inferencia en vivo.

```text
ecosort-cnn/
├── README.md                     # Resumen ejecutivo, métricas vigentes e inicio rápido
├── requirements.txt              # Dependencias pineadas (Python 3.11)
├── flake.nix / flake.lock        # Entorno reproducible NixOS + CUDA 12 + XCB
├── .gitignore                    # Exclusión de datasets locales y pesos binarios (.keras)
├── docs/                         # Documentación técnica y académica
├── scripts/
│   ├── make_tables.py            # Generador automático de tablas Markdown desde JSON
│   └── setup_windows_gpu.ps1     # Asistente de instalación rápida en Windows 11
├── data/                         # Datos locales (respaldados en Drive, ignorados en Git)
│   ├── raw/                      # Dataset original (12 carpetas)
│   ├── split/                    # Partición determinista 70/15/15 (train/val/test)
│   ├── out_of_class/             # 4 clases OOD limpias (8,082 imágenes)
│   └── real_world/               # Fotografías propias para evaluación de domain shift
├── src/
│   ├── __init__.py
│   ├── config.py                 # Fuente única de verdad (rutas, IMG_SIZE, INTERPOLATION, LR)
│   ├── split_data.py             # Deduplicación perceptual dHash 64-bit y split determinista
│   ├── data.py                   # Generadores ImageDataGenerator y class_weight en NumPy
│   ├── models.py                 # Arquitecturas CNN (clase, mejorada, baseline_tl)
│   ├── train.py                  # Entrenamiento multi-semilla con EarlyStopping y checkpoints
│   ├── evaluate.py               # Métricas NumPy, calibración de tau, OOD, Wilson CI y latencia
│   └── predict.py                # Motor único de inferencia (`preprocess_rgb`)
├── demo/
│   └── app_opencv.py             # Interfaz OpenCV (captura / continuo suavizado / imagen)
├── tests/
│   ├── test_nixos_deps.py        # Diagnóstico de librerías, GPU y HighGUI
│   └── test_pipeline.py          # Pruebas automáticas de paridad y determinismo
├── models/                       # Pesos .keras (en Drive) + metadatos JSON versionados
└── results/                      # Gráficas, matrices de confusión, CSV dedup y JSONs
```

---

## 2. Pipeline de Datos y Trazabilidad (`src/split_data.py`)

### 2.1 Deduplicación Perceptual Global (dHash de 64 bits)

Para evitar que copias idénticas o recortes casi iguales caigan simultáneamente en entrenamiento y prueba, `src/split_data.py` ejecuta **antes de dividir el dataset**:

1. **Procesamiento determinista (`RAW_PROCESSING_ORDER`):** Itera las 12 carpetas en orden fijo con generador independiente por clase (`random.Random(f"{seed}-dedup-{raw_cls}")`), logrando **0 % de variación** entre particiones ante distintos valores de `PYTHONHASHSEED` (verificado en `tests/test_pipeline.py`).
2. **Huella perceptual dHash (64 bits):** Redimensiona cada imagen a $9 \times 8$ en escala de grises y compara píxeles adyacentes horizontalmente ($8 \times 8 = 64$ bits).
3. **Filtro por distancia de Hamming ($d_H \le 4$):** Se descartaron **1,600 imágenes** con similitud perceptual cercana (57 coincidencias exactas $d_H=0$ y 1,543 similitudes cercanas $d_H \in [1, 4]$ a resolución $9 \times 8$), registrando cada decisión en `results/dedup_removed.csv`.

### 2.2 Submuestreo Estratificado de Vidrio y Partición 70 / 15 / 15

Las subclases originales de vidrio (`white-glass`, `brown-glass`, `green-glass`) se unifican bajo `glass` con topes estratificados (`450 + 225 + 225 = 900` imágenes) para evitar desbalance severo. Posteriormente cada clase ID se divide en **70 % entrenamiento**, **15 % validación** y **15 % prueba**.

#### Tabla 1. Composición del conjunto de datos tras deduplicación perceptual determinista

| Subconjunto / Clase                    | Train (70 %) | Val (15 %) | Test (15 %) |   Total   |
| :------------------------------------- | :----------: | :--------: | :---------: | :-------: |
| `biological` (ID)                      |     678      |    145     |     146     |    969    |
| `cardboard` (ID)                       |     587      |    126     |     125     |    838    |
| `glass` (ID, estratificado)            |     630      |    135     |     135     |    900    |
| `metal` (ID)                           |     506      |    108     |     109     |    723    |
| `paper` (ID)                           |     690      |    148     |     148     |    986    |
| `plastic` (ID)                         |     514      |    110     |     111     |    735    |
| **Subtotal In-Distribution (ID)**      |  **3,605**   |  **772**   |   **774**   | **5,151** |
| `battery` (OOD ciego)                  |      —       |     —      |      —      |    736    |
| `clothes` (OOD ciego)                  |      —       |     —      |      —      |   5,051   |
| `shoes` (OOD ciego)                    |      —       |     —      |      —      |   1,800   |
| `trash` (OOD ciego)                    |      —       |     —      |      —      |    495    |
| **Subtotal Out-Of-Distribution (OOD)** |      —       |     —      |      —      | **8,082** |

---

## 3. Preprocesamiento Unificado y Arquitecturas (`src/data.py`, `src/models.py`, `src/predict.py`)

- **Paridad exacta (`INTERPOLATION = "bilinear"`):** Tanto `ImageDataGenerator.flow_from_directory` como `preprocess_rgb()` utilizan redimensionamiento bilineal a `140 × 140` y reescalado `1/255`, con diferencia numérica máxima de `0.00` verificada en `tests/test_pipeline.py`.
- **Aumento de datos (solo `train`):** Rotación (`±20°`), traslación (`±10 %`), zoom (`±15 %`), volteo horizontal y brillo (`[0.85, 1.15]`), más pesos `class_weight` balanceados en NumPy.
- **Tres arquitecturas evaluadas:**
  1. **`cnn_clase` (3 bloques):** `Conv2D(32) -> MaxPool2D -> Conv2D(64) -> MaxPool2D -> Conv2D(128) -> MaxPool2D -> Flatten -> Dropout(0.4) -> Dense(128, relu) -> Dense(6, softmax)` con `Adam(lr=1e-3)`.
  2. **`cnn_mejorada` (4 bloques):** Bloques convolucionales progresivos `32 -> 64 -> 128 -> 256` con `Dropout` creciente (`0.15 -> 0.20 -> 0.25 -> 0.30`) y cabeza `Dense(256) -> Dropout(0.50) -> Dense(6, softmax)` con `Adam(lr=5e-4)`.
  3. **`baseline_mobilenetv2` (Referencia de _Transfer Learning_):** `MobileNetV2` congelado (`weights="imagenet"`), `Rescaling(2.0, -1.0)`, `GlobalAveragePooling2D`, `Dropout(0.3)` y `Dense(6, softmax)` con `Adam(lr=1e-3)`.

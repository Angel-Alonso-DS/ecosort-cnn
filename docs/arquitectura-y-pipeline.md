# Arquitectura de Software y Pipeline Experimental — EcoSort-CNN

## 1. Diseño Modular del Repositorio

El código fuente está estructurado en módulos independientes bajo `src/`, centralizando rutas, resoluciones, interpolación e hiperparámetros en `src/config.py` como fuente única de verdad:

```text
ecosort-cnn/
├── README.md                     # Documentación principal y resumen ejecutivo
├── requirements.txt              # Dependencias exactas pineadas (Python 3.11)
├── flake.nix / flake.lock        # Entorno reproducible NixOS + CUDA 12 + XCB
├── .gitignore                    # Exclusión de datasets crudos y pesos .keras
├── docs/                         # Documentación técnica y académica
├── scripts/
│   └── setup_windows_gpu.ps1     # Script de configuración en Windows 11
├── data/                         # Datos locales (respaldados en Google Drive)
│   ├── raw/                      # Dataset original (12 carpetas)
│   ├── split/                    # Partición determinista 70/15/15 (train/val/test)
│   ├── out_of_class/             # 4 clases OOD limpias (8,096 imágenes)
│   └── real_world/               # Fotografías propias para validación de domain shift
├── src/
│   ├── __init__.py
│   ├── config.py                 # Fuente única de verdad (IMG_SIZE, INTERPOLATION, LR, perfiles)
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
│   └── test_pipeline.py          # Pruebas automáticas de paridad bilineal y determinismo
├── models/                       # Pesos .keras (en Drive) + metadatos JSON versionados
└── results/                      # Gráficas, matrices de confusión, CSV dedup y JSONs
```

---

## 2. Deduplicación Global y Partición Determinista (`src/split_data.py`)

Para evitar fuga de datos (_data leakage_) entre entrenamiento, validación, prueba y conjunto OOD, `src/split_data.py` ejecuta la limpieza perceptual sobre las 12 carpetas originales **antes** de realizar la partición:

1. **Orden determinista e independencia de semilla:** Las carpetas se recorren mediante la lista fija `RAW_PROCESSING_ORDER` y cada clase utiliza su propio generador pseudoaleatorio (`random.Random(f"{seed}-dedup-{raw_cls}")`), garantizando reproducibilidad exacta independientemente de `PYTHONHASHSEED`.
2. **Huella perceptual dHash de 64 bits:** Cada imagen RGB se convierte a escala de grises, se redimensiona a $9 \times 8$ píxeles y se codifican las 64 diferencias horizontales de intensidad entre píxeles adyacentes.
3. **Filtro por distancia de Hamming ($d_H \le 4$):** Toda imagen con distancia $\le 4$ respecto a una muestra previamente conservada se descarta y se registra en `results/dedup_removed.csv` con su categoría de colisión (`intra_class`, `glass_subtypes`, `id_vs_id`, `id_vs_ood`, `ood_vs_ood`).
4. **Submuestreo estratificado de vidrio:** Las tres subclases de vidrio se consolidan en `glass` con topes estratificados (`450 white-glass + 225 brown-glass + 225 green-glass = 900` imágenes) para prevenir desbalance dominante.
5. **Partición estratificada 70 / 15 / 15:** Cada clase ID se divide con `random.Random(f"{seed}-split-{cls_name}")` en `train` (70 %), `val` (15 %) y `test` (15 %).

| Clase ID     | Train (70 %) | Val (15 %) | Test (15 %) | Total ID  |
| :----------- | :----------: | :--------: | :---------: | :-------: |
| `biological` |     678      |    145     |     146     |    969    |
| `cardboard`  |     587      |    126     |     125     |    838    |
| `glass`      |     630      |    135     |     135     |    900    |
| `metal`      |     506      |    108     |     109     |    723    |
| `paper`      |     690      |    148     |     148     |    986    |
| `plastic`    |     514      |    110     |     111     |    735    |
| **Total ID** |  **3,605**   |  **772**   |   **774**   | **5,151** |

---

## 3. Preprocesamiento Unificado y _Data Augmentation_ (`src/data.py` & `src/predict.py`)

- **Cero _train/serve skew_:** Todas las etapas del sistema utilizan `IMG_SIZE = (140, 140)`, `INTERPOLATION = "bilinear"` y `RESCALE = 1.0 / 255.0`. `ImageDataGenerator.flow_from_directory` emplea `interpolation="bilinear"`, mientras que evaluación y demo invocan la función única `preprocess_rgb()` basada en PIL `Image.Resampling.BILINEAR`. Esta equivalencia está verificada por prueba unitaria (`atol=1e-6`) en `tests/test_pipeline.py`.
- **Aumento de datos (exclusivo de `train`):** Rotación (`±20°`), desplazamiento horizontal y vertical (`±10 %`), zoom (`±15 %`), volteo horizontal (`horizontal_flip=True`) y ajuste de brillo (`[0.85, 1.15]`), omitiendo inversión vertical para conservar la orientación natural de los objetos.
- **Ponderación de clases (`class_weight`):** Calculada en NumPy mediante $w_j = \frac{N}{K \cdot N_j}$ para compensar la diferencia de soporte entre clases (`paper=690` frente a `metal=506`).

---

## 4. Arquitecturas Implementadas (`src/models.py`)

1. **`cnn_clase` (CNN Base — 3 Bloques Convolucionales):**
   - Construida íntegramente con primitivas vistas en clase: `Conv2D(32, 3x3, relu) -> MaxPool2D(2x2) -> Conv2D(64, 3x3, relu) -> MaxPool2D(2x2) -> Conv2D(128, 3x3, relu) -> MaxPool2D(2x2) -> Flatten -> Dropout(0.4) -> Dense(128, relu) -> Dense(6, softmax)`.
   - Entrenada con `Adam(lr=1e-3)` y `categorical_crossentropy`.
2. **`cnn_mejorada` (CNN Profunda — 4 Bloques Convolucionales):**
   - Construida desde cero con doble convolución inicial y regularización progresiva: `[2×Conv2D(32) -> MaxPool2D -> Dropout(0.15)] -> [2×Conv2D(64) -> MaxPool2D -> Dropout(0.20)] -> [Conv2D(128) -> MaxPool2D -> Dropout(0.25)] -> [Conv2D(256) -> MaxPool2D -> Dropout(0.30)] -> Flatten -> Dense(256, relu) -> Dropout(0.50) -> Dense(6, softmax)`.
   - Entrenada con `Adam(lr=5e-4)`.
3. **`baseline_mobilenetv2` (Referencia de _Transfer Learning_):**
   - Backbone `MobileNetV2` preentrenado en ImageNet con pesos congelados (`trainable=False`), capa `Rescaling(2.0, -1.0)`, `GlobalAveragePooling2D`, `Dropout(0.3)` y `Dense(6, softmax)`. Se emplea exclusivamente como referencia experimental para cuantificar la brecha frente al entrenamiento desde cero.

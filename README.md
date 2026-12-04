# EcoSort-CNN: Sistema de Clasificación de Residuos Sólidos mediante Visión Artificial

![Python](https://img.shields.io/badge/Python-3.11.6-blue.svg) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-orange.svg) ![Keras](https://img.shields.io/badge/Keras-3.13.2-red.svg) ![OpenCV](https://img.shields.io/badge/OpenCV-4.13.0-green.svg)

**EcoSort-CNN** es un prototipo académico de visión artificial basado en Redes Neuronales Convolucionales (CNN) diseñadas y entrenadas desde cero en Python y Keras. Su objetivo es asistir la separación primaria de residuos sólidos urbanos en **6 categorías valorizables** mediante cámara convencional (OpenCV), incorporando detección de objetos fuera de distribución (*Out-of-Distribution*, OOD) bajo la etiqueta `"desconocido"` y perfiles de mapeo adaptables a la normativa mexicana.

---

## Equipo de Desarrollo

| Integrante | Matrícula | Rol Principal en el Proyecto |
| :--- | :--- | :--- |
| **Angel Manuel Alonso Gómez** | `AGAO241496` | Arquitectura de software, entrenamiento en GPU (NixOS / `uv`) y evaluación técnica. |
| **Jesús Isaías Estrada Flores** | `EFJO240460` | Entrenamiento, validación de portabilidad en Windows 11 (`pip`) y pruebas de inferencia. |
| **Alan Suriel Cabrera Fabian** | `CFAO240006` | Documentación técnica, análisis de problemática ambiental, pruebas de campo (*domain shift*) y presentación. |

---

## 1. Contexto, Problemática y Alcance

De acuerdo con el *Diagnóstico Básico para la Gestión Integral de los Residuos* (DBGIR) de la SEMARNAT (abril de 2026), en México se generan **139,902 toneladas diarias** de residuos sólidos urbanos, pero **72 % no pasa por procesos de valorización** y apenas **5 %** recibe tratamiento. Asimismo, la recolección diferenciada cubre únicamente el **10.4 %** del total generado (14,679 t/día en 19 entidades, concentrando la Ciudad de México más del 80 %).

**EcoSort-CNN** aborda el error humano de identificación de materiales en el punto de origen (*wishcycling*), cubriendo **6 fracciones** que representan aproximadamente el **58.4 % del peso total de los RSU** (y **\~80.5 % de los materiales aprovechables** según la Tabla 14 del DBGIR 2026):

* **Clases Entrenadas (6):** `biological`, `cardboard`, `glass` (fusión de `brown-glass`, `green-glass` y `white-glass` conforme a la separación secundaria de vidrio como categoría única en la norma NADF-024), `metal`, `paper` y `plastic`.
* **Clases Reservadas para Prueba Ciega OOD (4):** `battery`, `clothes`, `shoes` y `trash` (excluidas del entrenamiento para evaluar el rechazo como `"desconocido"` junto con capturas propias de fondo vacío y manos).
* **Fronteras de Alcance:** El sistema clasifica tipo de material visual (no estado sanitario, humedad o grasa) y deriva a `"desconocido"` materiales reciclables fuera de las 6 categorías (como Tetra Pak, textiles o poliestireno expandido).

---

## 2. Arquitectura y Flujo del Repositorio

El proyecto adopta una arquitectura modular con flujo unidireccional de dependencias donde `src/config.py` actúa como única fuente de verdad (`IMG_SIZE = (140, 140)`, `RESCALE = 1/255.0`, semillas y rutas):

```text
ecosort-cnn/
├── README.md                     # Documentación técnica y guía de ejecución
├── requirements.txt              # Dependencias fijadas (Python 3.11.6)
├── .gitignore                    # Exclusión de datasets locales y modelos binarios pesados
├── docs/
│   └── problematica.md           # Justificación ambiental, cifras DBGIR 2026 y protocolo (15%)
├── data/                         # (Local / Google Drive; ignorado en Git)
│   ├── raw/                      # Carpetas originales descargadas de Kaggle (12 clases)
│   ├── split/                    # Partición estratificada 70/15/15 (train / val / test)
│   ├── out_of_class/             # Las 4 clases excluidas para evaluación OOD ciega
│   └── real_world/               # Fotografías propias con celular para domain shift (N >= 140)
├── src/
│   ├── __init__.py               # Inicialización del paquete
│   ├── config.py                 # Fuente única de verdad (constantes, perfiles y rutas)
│   ├── split_data.py             # Deduplicación global (dHash 64-bit), submuestreo y split
│   ├── data.py                   # Generadores ImageDataGenerator y cálculo de class_weight
│   ├── models.py                 # Arquitecturas CNN propias (clase, mejorada) + baseline TL
│   ├── train.py                  # Entrenamiento reproducible, callbacks y curvas
│   ├── evaluate.py               # Métricas en NumPy, calibración de τ, OOD y latencia CPU
│   └── predict.py                # Motor único de inferencia y mapeo de perfiles operativos
├── demo/
│   └── app_opencv.py             # Interfaz interactiva de cámara en vivo con OpenCV
├── models/                       # Artefactos entrenados (.keras en Drive; .json en repo)
└── results/                      # Reportes JSON, gráficas de entrenamiento y matrices de confusión
```

---

## 3. Modelos y Mejoras respecto al Código Base

En estricto apego a los objetivos de la asignatura, los modelos principales se construyen y entrenan **desde cero** utilizando exclusivamente las capas fundamentales vistas en clase (`Sequential`, `Conv2D`, `MaxPool2D`, `Flatten`, `Dropout`, `Dense` e `ImageDataGenerator`):

1. **Modelo Base (`clase`):** Arquitectura secuencial base del curso adaptada a 6 salidas `softmax`.
2. **Modelo Propuesto (`mejorada`):** CNN profunda de 4 bloques con doble convolución por bloque (`Conv2D` + `Conv2D` + `MaxPool2D`, filtros $32 \rightarrow 64 \rightarrow 128 \rightarrow 256$) y regularización mediante `Dropout`.
3. **Referencia Experimental (`baseline_tl`):** Modelo `MobileNetV2` (*Transfer Learning*) aislado exclusivamente como punto de comparación cuantitativa en la sección de pruebas bajo las mismas particiones y semillas.

### Correcciones de Ingeniería Aplicadas al Código Base

* **Eliminación de *Train/Serve Skew*:** Unificación de `RESCALE = 1.0 / 255.0` e interpolación bilineal `(140, 140)` entre `data.py`, `evaluate.py` y `app_opencv.py`.
* **Alineación exacta en evaluación:** Fijación de `shuffle=False` en los generadores de validación y prueba para evitar desorden entre predicciones y etiquetas reales.
* **Mapeo dinámico:** Sustitución de índices rígidos por `models/class_names.json` generado automáticamente.
* **Deduplicación global (12 clases juntas):** Filtrado mediante *hash* perceptual (`dHash` de 64 bits) antes del particionamiento, eliminando colisiones tanto intra-clase como inter-clase (evitando fuga de datos entre entrenamiento y prueba OOD).
* **Balanceo estratificado:** Submuestreo estratificado únicamente en `glass` (450 `white-glass`, 225 `brown-glass`, 225 `green-glass`) para conservar las muestras útiles de las demás clases, compensando diferencias residuales con `class_weight`.

---

## 4. Perfiles Operativos y Detección de "Desconocido"

El sistema aplica un umbral de confianza $\tau$ (`UNKNOWN_THRESHOLD`) sobre la probabilidad máxima de `softmax`, calibrado exclusivamente sobre el conjunto de validación *in-distribution* para conservar una **cobertura primaria del 95 %** (evitando *data leakage* con las clases OOD).

Las 6 salidas se traducen sin reentrenar mediante dos **perfiles configurables** en `src/config.py`:

| Salida del Modelo | Perfil `binario` (2 Flujos Nacional) | Perfil `cdmx_2026` (3 Flujos CDMX) |
| :--- | :--- | :--- |
| `biological` | Contenedor 1: Orgánico | Contenedor 1: Orgánicos |
| `cardboard`, `paper`, `plastic`, `metal`, `glass` | Contenedor 2: Inorgánico | Contenedor 2: Inorgánicos Reciclables |
| `"desconocido"` ($P_{\max} < \tau$) | **No reconocido — Verificar antes de depositar** | **No reconocido — Verificar antes de depositar** *(evita desechar textiles o Tetra Pak)* |

*(En ambos perfiles, la interfaz despliega una alerta preventiva indicando llevar pilas, baterías o electrónicos a puntos de acopio especial).*

---

## 5. Instalación y Guía de Ejecución

### Requisitos Previos

1. Descargar el dataset **[Garbage Classification (12 classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification/data)** y extraer las 12 carpetas dentro de `data/raw/`.
2. Utilizar **Python 3.11.6**.

### Opción A: Entorno Linux / NixOS (usando `uv`)

```bash
# Crear entorno virtual e instalar dependencias fijadas
uv venv --python 3.11.6
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Opción B: Entorno Windows 11 (usando `pip`)

```powershell
# Crear entorno virtual e instalar dependencias fijadas
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Flujo de Ejecución Paso a Paso

```bash
# 1. Deduplicación global (dHash 64-bit), submuestreo estratificado de vidrio y split 70/15/15
python -m src.split_data

# 2. Entrenamiento de arquitecturas propias (ejemplo con semilla 42 o múltiples semillas)
python -m src.train --model clase --seeds 42
python -m src.train --model mejorada --seeds 42 123 777

# (Opcional) Entrenamiento de referencia Transfer Learning
python -m src.train --model baseline_tl --seeds 42 123 777

# 3. Evaluación integral (Macro-F1, calibración de τ, prueba ciega OOD, perfiles y latencia CPU)
python -m src.evaluate --model mejorada --seed 42

# 4. Demostración interactiva con cámara en vivo (OpenCV)
python -m demo.app_opencv --model mejorada --seed 42 --profile cdmx_2026
```

*(Nota: Los pesos binarios `.keras` y las carpetas de imágenes se alojan en el repositorio de Google Drive de la entrega debido a los límites de tamaño de GitHub).*
# EcoSort-CNN: Clasificación Automatizada de Residuos Sólidos Urbanos

Sistema de visión artificial basado en Redes Neuronales Convolucionales (CNN) para la identificación y separación preliminar de residuos sólidos urbanos en puntos de acopio y hogares, con detección de incertidumbre mediante umbral calibrado ($\tau$) y perfiles configurables de disposición.

## Contexto y Justificación Ambiental

De acuerdo con el **Diagnóstico Básico para la Gestión Integral de los Residuos (DBGIR 2026)** de la SEMARNAT, México genera aproximadamente **128,487 toneladas diarias de residuos sólidos urbanos** (~0.97 kg/hab/día), de las cuales apenas el **11.58 %** recibe algún tipo de aprovechamiento o valorización. La mezcla de fracciones reciclables con materia orgánica degrada la calidad del papel, cartón y plásticos, elevando costos operativos en plantas de separación.

`EcoSort-CNN` aborda este problema mediante un clasificador visual ligero (`140x140` RGB) con capacidad explícita de abstención (`"desconocido"`) ante residuos peligrosos o fuera de distribución (como pilas y electrónicos).

---

## Arquitectura del Repositorio

```text
ecosort-cnn/
├── README.md                     # Documentación principal y guía de ejecución
├── requirements.txt              # Dependencias exactas del proyecto (Python 3.11)
├── flake.nix / flake.lock        # Entorno reproducible opcional para NixOS + CUDA 12 + XCB
├── .gitignore                    # Exclusión de datasets crudos y pesos binarios pesados
├── docs/                         # Documentación académica y diseño experimental
├── data/                         # Datos locales (no versionados en Git)
│   ├── raw/                      # Dataset original (12 clases)
│   ├── split/                    # Partición deduplicada y estratificada (train/val/test)
│   ├── out_of_class/             # Clases excluidas para prueba ciega OOD
│   └── real_world/               # Capturas propias para evaluación de domain shift
├── src/                          # Código fuente modular
│   ├── __init__.py
│   ├── config.py                 # Constantes, rutas, clases, perfiles y semillas
│   ├── split_data.py             # Deduplicación global (dHash 64-bit) y split 70/15/15
│   ├── data.py                   # Generadores ImageDataGenerator y class_weight
│   ├── models.py                 # Arquitecturas CNN (clase, mejorada y baseline TL)
│   ├── train.py                  # Entrenamiento multi-semilla con EarlyStopping
│   ├── evaluate.py               # Métricas NumPy, calibración de tau, OOD y latencia CPU
│   └── predict.py                # Motor único de inferencia (cero train/serve skew)
├── demo/
│   └── app_opencv.py             # Interfaz OpenCV (captura / vivo / imagen estática)
├── tests/
│   └── test_nixos_deps.py        # Verificación rápida de dependencias, GPU y HighGUI
├── models/                       # Pesos entrenados (.keras) y metadatos JSON
└── results/                      # Gráficas, matrices de confusión y reportes JSON
```

---

## Instalación y Configuración

### Opción A: Windows 11 / Linux estándar (`pip`)

```bash
python -m venv .venv
# En Windows: .venv\Scripts\activate
# En Linux:   source .venv/bin/activate
pip install -r requirements.txt
```

### Opción B: NixOS + Hyprland (`nix develop` + `uv`)

```bash
nix develop
uv sync
uv run python tests/test_nixos_deps.py
```

---

## Flujo de Ejecución del Pipeline

1. **Preparación, deduplicación global y partición estratificada:**
   Coloca las carpetas descargadas del dataset en `data/raw/` y ejecuta:

   ```bash
   python src/split_data.py
   ```

2. **Entrenamiento de modelos (arquitectura base vs. mejorada):**

   ```bash
   python src/train.py --model clase --epochs 30 --seeds 42 123 777
   python src/train.py --model mejorada --epochs 30 --seeds 42 123 777
   ```

3. **Evaluación integral, calibración de $\tau$ y prueba ciega OOD:**

   ```bash
   python src/evaluate.py --model mejorada --seed 42
   ```

4. **Demostración visual con OpenCV:**

   ```bash
   python demo/app_opencv.py --profile cdmx_2026
   # O sobre una imagen estática:
   python demo/app_opencv.py --image ruta/a/residuo.jpg --profile cdmx_2026
   ```

---

## Equipo de Desarrollo

* **Angel Manuel Alonso Gómez** — Arquitectura de software, pipeline de datos y entorno reproducible.
* **Jesús Isaías Estrada Flores** — Experimentación de arquitecturas CNN, entrenamiento y evaluación de métricas.
* **Alan Suriel Cabrera Fabian** — Investigación ambiental (DBGIR 2026), documentación académica y presentación.

# Guía de Instalación, Reproducibilidad y Despliegue — EcoSort-CNN

## 1. Requisitos del Sistema y Dependencias Fijas

El entorno de ejecución está estandarizado en **Python 3.11** con las versiones exactas especificadas en `requirements.txt`:

```text
numpy==2.4.4
scipy==1.17.1
pillow==12.1.1
matplotlib==3.11.2
tensorflow==2.21.0
opencv-python==4.13.0.92
```

---

## 2. Configuración del Entorno por Sistema Operativo

### Opción A: NixOS + Hyprland / Wayland (`flake.nix` + `uv`)

El repositorio incluye un `flake.nix` que provee soporte nativo para CUDA 12, XLA y bibliotecas gráficas X11/XCB necesarias para `cv2.imshow` bajo Wayland/Hyprland:

```bash
# 1. Activar el entorno reproducible Nix
nix develop

# 2. Crear entorno virtual e instalar dependencias exactas
uv venv && uv pip install -r requirements.txt

# 3. Ejecutar pruebas de diagnóstico y paridad del pipeline
uv run python tests/test_nixos_deps.py
uv run python tests/test_pipeline.py
```

> **Nota sobre certificados SSL en NixOS:** Para descargas de pesos preentrenados (como `MobileNetV2` en `baseline_tl`), antepón `SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt` al comando `uv run`.

### Opción B: Windows 11 (Nativo + WSL2 Ubuntu para GPU RTX)

1. **Entorno Windows Nativo (recomendado para acceso directo a webcam en `demo/app_opencv.py`):** Ejecuta en PowerShell desde la raíz del proyecto:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\scripts\setup_windows_gpu.ps1
   ```

2. **Entorno WSL2 Ubuntu (recomendado para entrenamiento acelerado en GPU NVIDIA RTX):** Dado que TensorFlow $\ge 2.11$ no ofrece soporte nativo de CUDA en Windows, para entrenar en GPU dentro de Windows 11 utiliza **Ubuntu (WSL2)**:

   ```bash
   sudo apt update && sudo apt install -y python3.11 python3.11-venv libgl1 libglib2.0-0 libxcb1 libx11-6
   python3.11 -m venv .venv_wsl
   source .venv_wsl/bin/activate
   pip install --upgrade pip
   pip install "tensorflow[and-cuda]==2.21.0" -r requirements.txt
   ```

---

## 3. Ejecución del Pipeline Completo

### Paso 1: Deduplicación Global y Partición Determinista

Coloca las 12 carpetas originales del dataset en `data/raw/` y ejecuta:

```bash
python src/split_data.py --force
```

_Genera `data/split/{train,val,test}/`, `data/out_of_class/`, `results/dataset_stats.json` y `results/dedup_removed.csv`._

### Paso 2: Entrenamiento Multi-Semilla

```bash
python src/train.py --model clase --epochs 30 --seeds 42 123 777
python src/train.py --model mejorada --epochs 30 --seeds 42 123 777
SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt python src/train.py --model baseline_tl --epochs 15 --seeds 42
```

```bash
python src/evaluate.py --model clase --seed 42
```

_Calibra $\tau$ en validación ID, evalúa test ID, perfiles `binario` y `cdmx_2026`, prueba ciega OOD, fotografías reales en `data/real_world/` y latencia mediana ($p\_{50}$) en CPU._

### Paso 4: Demostración Interactiva con OpenCV

- **Con cámara web (modo por captura `[C]` o modo continuo suavizado a 5 frames `[L]`):**

  ```bash
  python demo/app_opencv.py \
    --model models/modelo_clase_seed42.keras \
    --calibration models/calibration_clase_seed42.json \
    --profile cdmx_2026
  ```

- **Sobre una imagen estática:**

  ```bash
  python demo/app_opencv.py \
    --model models/modelo_clase_seed42.keras \
    --calibration models/calibration_clase_seed42.json \
    --image ruta/a/residuo.jpg \
    --profile cdmx_2026
  ```

- **Controles en ventana:** `[C]` Analizar cuadro actual · `[L]` Activar/desactivar inferencia continua · `[S]` Guardar captura anotada en `results/captura_demo_opencv.jpg` · `[Q]` o `[ESC]` Salir.

---

## 4. Artefactos Respaldados Fuera de Git (Google Drive)

Por buenas prácticas de control de versiones (`.gitignore`), los datos locales y pesos binarios se distribuyen mediante la carpeta compartida de Google Drive del proyecto:

1. Pesos entrenados (`models/modelo_clase_seed42.keras` y demás checkpoints `.keras`).
2. Partición determinista del dataset (`data/split/` y `data/out_of_class/`).
3. Capturas propias de validación en campo (`data/real_world/`).

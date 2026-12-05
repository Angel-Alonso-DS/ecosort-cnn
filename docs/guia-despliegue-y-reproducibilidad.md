# Guía de Instalación, Reproducibilidad y Despliegue — EcoSort-CNN

## 1. Dependencias Pineadas (Python 3.11)

El entorno está fijado en `requirements.txt` con las siguientes versiones exactas:

```text
numpy==2.4.4
scipy==1.17.1
pillow==12.1.1
matplotlib==3.11.2
tensorflow==2.21.0
keras==3.13.2
opencv-python==4.13.0.92
```

---

## 2. Configuración del Entorno por Plataforma

### Opción A: NixOS + Hyprland / Wayland (`flake.nix` + `uv`)

```bash
nix develop
uv venv && uv pip install -r requirements.txt
uv run python tests/test_nixos_deps.py
uv run python tests/test_pipeline.py
```

### Opción B: Windows 11 (Nativo para Webcam + WSL2 Ubuntu para GPU RTX)

1. **Entorno Windows Nativo (ejecución de pruebas y demo con cámara web):**

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\scripts\setup_windows_gpu.ps1
   ```

2. **Entorno WSL2 Ubuntu (entrenamiento acelerado en GPU NVIDIA RTX):**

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

```bash
python src/split_data.py
```

_(Nota: si `data/split/` ya fue descargado desde Google Drive, omite este paso. Usa `--force` únicamente si deseas regenerar la partición desde `data/raw/`)._

### Paso 2: Entrenamiento Multi-Semilla

```bash
python src/train.py --model clase --epochs 30 --seeds 42 123 777
python src/train.py --model mejorada --epochs 30 --seeds 42 123 777
SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt python src/train.py --model baseline_tl --epochs 15 --seeds 42
```

### Paso 3: Evaluación Integral, Calibración de $\tau$ y Domain Shift

```bash
python src/evaluate.py --model clase --seed 42
python scripts/make_tables.py
```

### Paso 4: Demostración Interactiva con OpenCV

- **Cámara web en vivo (modelo principal `clase` seed 42 por defecto):**

  ```bash
  python demo/app_opencv.py --profile cdmx_2026
  ```

- **Imagen estática:**

  ```bash
  python demo/app_opencv.py --image ruta/a/residuo.jpg --profile cdmx_2026
  ```

- **Controles:** `[C]` Capturar cuadro · `[L]` Modo continuo suavizado (5 frames) · `[S]` Guardar captura en `results/captura_demo_opencv.jpg` · `[Q/ESC]` Salir.

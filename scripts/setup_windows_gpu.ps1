# Script de configuracion rapida para Windows 11 (CPU / Webcam Demo)
# Nota: Para entrenamiento acelerado por GPU NVIDIA en Windows 11, usar WSL2 Ubuntu
# siguiendo docs/guia-despliegue-y-reproducibilidad.md.

$ErrorActionPreference = "Stop"

Write-Host "=== Configurando entorno EcoSort-CNN en Windows 11 ===" -ForegroundColor Cyan

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python 3.11 no encontrado en PATH. Instalalo antes de continuar."
}

python -m venv .venv
& .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

Write-Host "Verificando integridad del pipeline..." -ForegroundColor Green
python tests/test_pipeline.py

Write-Host "Entorno listo. Ejecuta el demo con:" -ForegroundColor Cyan
Write-Host "python demo/app_opencv.py --model models/modelo_clase_seed42.keras --calibration models/calibration_clase_seed42.json --profile cdmx_2026"

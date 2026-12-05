# EcoSort-CNN: Clasificación Automatizada de Residuos Sólidos Urbanos

Sistema de visión artificial basado en Redes Neuronales Convolucionales (CNN) entrenadas desde cero para la clasificación preliminar de residuos sólidos urbanos (`140 × 140` RGB), con mecanismo de abstención (`"desconocido"`) mediante umbral calibrado ($\tau$) y perfiles configurables de separación (`binario` y `cdmx_2026`).

---

## Contexto y Problemática Ambiental

De acuerdo con los reportes oficiales de presentación del **Diagnóstico Básico para la Gestión Integral de los Residuos (DBGIR 2026)** de la SEMARNAT (mayo de 2026), México genera aproximadamente **139,902 toneladas diarias de residuos sólidos urbanos** (\~**1.08 kg/hab/día**), donde cerca del **31.56 %** corresponde a materiales susceptibles de aprovechamiento que pierden valor al contaminarse con materia orgánica.

`EcoSort-CNN` aborda esta problemática mediante un clasificador visual ligero con interpolación bilineal unificada entre entrenamiento e inferencia y una latencia mediana de **23.40 ms en CPU**.

> **Alcance operativo del perfil `cdmx_2026`:** El esquema vigente en la Ciudad de México establece tres contenedores: **Verde** (Orgánico), **Gris** (Inorgánico Reciclable, incluyendo textiles) y **Naranja** (Inorgánico No Reciclable). `EcoSort-CNN` clasifica 6 materiales de visión mapeados a los flujos **Verde** y **Gris**, delegando objetos ajenos al dominio entrenado (como pilas, textiles o calzado) al estado de abstención **`"desconocido"`**.

---

## Documentación Técnica del Proyecto

- [1. Problemática Ambiental y Alcance del Sistema](docs/problemica-ecosort-cnn.md)
- [2. Arquitectura de Software y Pipeline Experimental](docs/arquitectura-y-pipeline.md)
- [3. Resultados Experimentales y Análisis Crítico](docs/resultados-experimentales.md)
- [4. Guía de Instalación, Reproducibilidad y Despliegue](docs/guia-despliegue-y-reproducibilidad.md)

---

Todos los modelos fueron entrenados y evaluados sobre el split determinista deduplicado (`3,605 train / 772 val / 774 test`) y el conjunto ciego OOD (`8,096` imágenes):

| Arquitectura                      | Enfoque                  | Accuracy ID-Test ($\mu \pm \sigma$, 3 seeds) | Macro-F1 ($\mu \pm \sigma$) | Latencia CPU ($p_{50}$) | Checkpoint Principal                          |
| :-------------------------------- | :----------------------- | :------------------------------------------: | :-------------------------: | :---------------------: | :-------------------------------------------- |
| **`clase`** (3 bloques)           | CNN propia desde cero    |              **74.33 ± 3.23 %**              |     **0.7347 ± 0.0314**     |        23.40 ms         | `modelo_clase_seed42.keras` (**77.65 %**)     |
| **`mejorada`** (4 bloques)        | CNN propia desde cero    |                72.35 ± 4.14 %                |       0.7160 ± 0.0413       |        31.49 ms         | `modelo_mejorada_seed777.keras` (**76.61 %**) |
| **`baseline_tl`** (`MobileNetV2`) | Transfer Learning (ref.) |           **89.79 %** _(seed 42)_            |   **0.8944** _(seed 42)_    |        120.02 ms        | `modelo_baseline_tl_seed42.keras`             |

---

## Inicio Rápido

```bash
# 1. Instalar dependencias exactas (Python 3.11)
pip install -r requirements.txt

# 2. Ejecutar pruebas automáticas de paridad y determinismo
python tests/test_pipeline.py

# 3. Iniciar demostración visual con OpenCV (modelo principal seleccionado)
python demo/app_opencv.py \
  --model models/modelo_clase_seed42.keras \
  --calibration models/calibration_clase_seed42.json \
  --profile cdmx_2026
```

Para detalles de configuración en **NixOS + Hyprland** (`flake.nix`) y **Windows 11 / WSL2 (GPU RTX)**, consulta la [Guía de Instalación y Despliegue](docs/guia-despliegue-y-reproducibilidad.md).

---

## Equipo de Desarrollo

- **Angel Manuel Alonso Gómez** — Arquitectura de software, pipeline determinista de datos y entorno reproducible.
- **Jesús Isaías Estrada Flores** — Experimentación de arquitecturas CNN, validación de deduplicación y análisis de métricas.
- **Alan Suriel Cabrera Fabian** — Investigación ambiental (DBGIR 2026), documentación académica y presentación.

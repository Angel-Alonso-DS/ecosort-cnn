# EcoSort-CNN: Clasificación Automatizada de Residuos Sólidos Urbanos

Sistema de visión artificial basado en Redes Neuronales Convolucionales (CNN) entrenadas desde cero para la clasificación preliminar de residuos sólidos urbanos en origen, con detección de incertidumbre mediante umbral calibrado ($\tau$) y perfiles configurables de disposición (`binario` y `cdmx_2026`).

## Problemática, Objetivo e Impacto

De acuerdo con el **Diagnóstico Básico para la Gestión Integral de los Residuos (DBGIR 2026)** de la SEMARNAT (mayo de 2026), México genera aproximadamente **139,902 toneladas diarias de residuos sólidos urbanos** (**1.076 kg/hab/día**), de las cuales **31.56 %** corresponde a materiales susceptibles de aprovechamiento que pierden calidad al contaminarse con materia orgánica.

- **Objetivo general:** Desarrollar y evaluar un sistema de visión artificial basado en CNN entrenadas desde cero que clasifique imágenes de residuos en seis categorías (`biological`, `cardboard`, `glass`, `metal`, `paper`, `plastic`), para apoyar la separación en origen entre residuos orgánicos y reciclables, reportando su desempeño, latencia y límites ante objetos fuera de dominio.
- **Impacto esperado:** Reducir la contaminación cruzada de materiales reciclables con materia orgánica y orientar a los usuarios en tiempo real conforme a los esquemas de separación vigentes (`binario` y `cdmx_2026`, flujos Verde y Gris).

---

## Documentación Técnica

- [1. Problemática Ambiental, Objetivo e Impacto](docs/problemica-ecosort-cnn.md)
- [2. Arquitectura de Software y Pipeline Experimental](docs/arquitectura-y-pipeline.md)
- [3. Resultados Experimentales y Análisis Crítico](docs/resultados-experimentales.md)
- [4. Guía de Instalación, Reproducibilidad y Despliegue](docs/guia-despliegue-y-reproducibilidad.md)

---

## Resumen de Resultados (`ID-Test`, $N = 774$, $\mu \pm \sigma$ en 3 semillas)

| Arquitectura                      | Enfoque                  |    Accuracy ID-Test    |       Macro-F1        | Latencia CPU ($p_{50}$) | Modelo Seleccionado               |
| :-------------------------------- | :----------------------- | :--------------------: | :-------------------: | :---------------------: | :-------------------------------- |
| **`clase`** (3 bloques)           | CNN propia desde cero    |   **74.33 ± 3.23 %**   |  **0.7347 ± 0.0314**  |        ~23.4 ms         | `modelo_clase_seed42.keras`       |
| **`mejorada`** (4 bloques)        | CNN propia desde cero    |     72.35 ± 4.14 %     |    0.7160 ± 0.0413    |        ~31.5 ms         | `modelo_mejorada_seed777.keras`   |
| **`baseline_tl`** (`MobileNetV2`) | Transfer Learning (ref.) | **89.79 %** _(1 seed)_ | **0.8944** _(1 seed)_ |        ~120.0 ms        | `modelo_baseline_tl_seed42.keras` |

---

## Inicio Rápido

```bash
# 1. Instalar dependencias (Python 3.11)
pip install -r requirements.txt

# 2. Ejecutar pruebas automáticas de paridad y determinismo
python tests/test_pipeline.py

# 3. Ejecutar demostración visual con OpenCV (usa clase seed 42 por defecto)
python demo/app_opencv.py --profile cdmx_2026
```

---

## Equipo de Desarrollo

- **Angel Manuel Alonso Gómez** — Arquitectura de software, pipeline determinista de datos y entorno reproducible.
- **Jesús Isaías Estrada Flores** — Experimentación de arquitecturas CNN, auditoría de deduplicación y análisis de métricas.
- **Alan Suriel Cabrera Fabian** — Investigación ambiental (DBGIR 2026), documentación académica y presentación.

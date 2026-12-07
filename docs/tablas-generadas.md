### Tabla 1. Desempeño detallado en prueba In-Distribution (ID-Test, N = 774) por arquitectura y semilla

| Modelo | Semilla | Accuracy ID-Test | Macro-F1 | Umbral τ (Val 95%) | Cobertura ID-Test | Acc. Selectiva (p ≥ τ) | Latencia CPU (p50 / p95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clase` | `42` | 77.65 % | 0.7670 | 0.4074 | 94.44 % | 80.85 % | 23.94 / 24.71 ms |
| `clase` | `123` | 71.19 % | 0.7042 | 0.3296 | 95.74 % | 72.60 % | 23.64 / 24.92 ms |
| `clase` | `777` | 74.16 % | 0.7329 | 0.3596 | 94.70 % | 76.53 % | 26.99 / 28.04 ms |
| `mejorada` | `42` | 68.35 % | 0.6756 | 0.3098 | 94.83 % | 70.44 % | 38.24 / 39.55 ms |
| `mejorada` | `123` | 72.09 % | 0.7145 | 0.3021 | 93.67 % | 73.79 % | 38.87 / 40.50 ms |
| `mejorada` | `777` | 76.61 % | 0.7579 | 0.3663 | 94.57 % | 79.37 % | 38.92 / 40.72 ms |
| `baseline_tl` | `42` | 89.79 % | 0.8944 | 0.5498 | 93.80 % | 91.46 % | 111.50 / 118.91 ms |

### Tabla 2. Resumen estadístico consolidado en ID-Test (media ± desviación estándar, n = 3 semillas)

| Arquitectura | Enfoque | Accuracy ID-Test | Macro-F1 | Latencia CPU (p50) | Modelo Seleccionado |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`clase`** | CNN propia (3 bloques, curso) | **74.33 ± 3.23 %** | **0.7347 ± 0.0314** | ~24.9 ms | `modelo_clase_seed42.keras` |
| **`mejorada`** | CNN propia (4 bloques, curso) | **72.35 ± 4.14 %** | **0.7160 ± 0.0412** | ~38.7 ms | `modelo_mejorada_seed777.keras` |
| **`baseline_tl`** | Transfer Learning (`MobileNetV2`, ref.) | **89.79 %** *(1 seed)* | **0.8944** *(1 seed)* | ~111.5 ms | `modelo_baseline_tl_seed42.keras` |

### Tabla 3. Desglose de F1-Score por clase en ID-Test (mejor corrida y media de 3 semillas)

| Clase ID | Soporte | `clase` (seed 42) | `clase` (media 3 seeds) | `mejorada` (seed 777) | `mejorada` (media 3 seeds) | `baseline_tl` (seed 42) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `biological` | 146 | 0.8610 | 0.8221 | 0.8533 | 0.8214 | 0.9728 |
| `cardboard` | 125 | 0.9004 | 0.8588 | 0.8390 | 0.8507 | 0.9268 |
| `glass` | 135 | 0.6844 | 0.6200 | 0.7250 | 0.6445 | 0.8657 |
| `metal` | 109 | 0.6226 | 0.6184 | 0.6573 | 0.5889 | 0.8545 |
| `paper` | 148 | 0.8552 | 0.7955 | 0.7727 | 0.7324 | 0.8970 |
| `plastic` | 111 | 0.6783 | 0.6933 | 0.7000 | 0.6580 | 0.8493 |

### Tabla 4. Evaluación ciega Out-Of-Distribution (OOD, N = 8,082) con τ calibrado al 95 % de cobertura ID

| Clase OOD | Imágenes (N) | `clase` (seed 42) Rechazo | `clase` (seed 42) Conf. Media | `mejorada` (seed 777) Rechazo | `baseline_tl` (seed 42) Rechazo |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `battery` | 736 | 3.94 % | 0.7642 | 2.85 % | 30.16 % |
| `clothes` | 5,051 | 10.95 % | 0.6615 | 11.90 % | 35.70 % |
| `shoes` | 1,800 | 10.50 % | 0.6661 | 13.61 % | 32.72 % |
| `trash` | 495 | 5.05 % | 0.7314 | 4.65 % | 25.45 % |

### Tabla 5. Falsa aceptación crítica de pilas (`battery`) clasificadas como `metal`

| Modelo (Semilla) | Umbral τ | `battery` Rechazada | `battery` → `metal` (Conteo / %) |
| :--- | :---: | :---: | :---: |
| `clase` (`42`) | 0.4074 | 3.94 % | 348/736 (47.28 %) |
| `clase` (`123`) | 0.3296 | 1.77 % | 457/736 (62.09 %) |
| `clase` (`777`) | 0.3596 | 3.26 % | 317/736 (43.07 %) |
| `mejorada` (`42`) | 0.3098 | 1.36 % | 433/736 (58.83 %) |
| `mejorada` (`123`) | 0.3021 | 1.77 % | 382/736 (51.90 %) |
| `mejorada` (`777`) | 0.3663 | 2.85 % | 440/736 (59.78 %) |
| `baseline_tl` (`42`) | 0.5498 | 30.16 % | 191/736 (25.95 %) |


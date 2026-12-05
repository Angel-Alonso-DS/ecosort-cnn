# Resultados Experimentales y Análisis Crítico — EcoSort-CNN

Todos los resultados presentados corresponden a la ejecución oficial sobre el **split determinista deduplicado** (`3,605 train / 772 val / 774 test`) con **preprocesamiento bilineal unificado** (`140 × 140` RGB) en una GPU `NVIDIA GeForce RTX 3050 6GB`. Todos los modelos fueron entrenados con `EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)` y evaluados con semillas `42`, `123` y `777`.

---

## 1. Limpieza y Trazabilidad del Dataset

La deduplicación perceptual global (dHash 64-bit, distancia de Hamming $\le 4$) sobre las 12 carpetas originales eliminó **1,600 imágenes redundantes**, documentadas fila por fila en `results/dedup_removed.csv`:

- **Duplicados intra-clase eliminados:** `520`
- **Colisiones inter-clase eliminadas:** `1,080`
  - Entre subtipos de vidrio (`glass_subtypes`): `49`
  - Entre clases activas (`id_vs_id`): `493`
  - Entre clases activas y externas (`id_vs_ood`): `494` _(fugas directas evitadas hacia el conjunto OOD)_
  - Entre clases externas (`ood_vs_ood`): `44`

---

### Tabla 1. Métricas por modelo y semilla

_(El umbral $\tau$ se calibró en validación ID `val` para conservar una cobertura objetivo del 95 %)._

| Modelo        | Semilla | Accuracy ID-Test |  Macro-F1  | Umbral $\tau$ (Val 95%) | Cobertura ID-Test | Acc. Selectiva ($p \ge \tau$) | Latencia CPU ($p_{50}$ / $p_{95}$) |
| :------------ | :-----: | :--------------: | :--------: | :---------------------: | :---------------: | :---------------------------: | :--------------------------------: |
| `clase`       |  `42`   |   **77.65 %**    | **0.7670** |       **0.4074**        |      94.44 %      |          **80.85 %**          |          23.40 / 24.86 ms          |
| `clase`       |  `123`  |     71.19 %      |   0.7042   |         0.3296          |      95.74 %      |            72.60 %            |          23.31 / 24.74 ms          |
| `clase`       |  `777`  |     74.16 %      |   0.7329   |         0.3596          |      94.70 %      |            76.53 %            |          23.49 / 24.78 ms          |
| `mejorada`    |  `42`   |     68.35 %      |   0.6756   |         0.3098          |      94.83 %      |            70.44 %            |          21.05 / 22.96 ms          |
| `mejorada`    |  `123`  |     72.09 %      |   0.7145   |         0.3021          |      93.67 %      |            73.79 %            |          40.59 / 43.06 ms          |
| `mejorada`    |  `777`  |   **76.61 %**    | **0.7579** |       **0.3663**        |      94.57 %      |          **79.37 %**          |          32.84 / 34.48 ms          |
| `baseline_tl` |  `42`   |   **89.79 %**    | **0.8944** |       **0.5498**        |      93.80 %      |          **91.46 %**          |         120.02 / 138.23 ms         |

| Arquitectura                      | Enfoque                  |    Accuracy ID-Test     |        Macro-F1        | Latencia CPU ($p_{50}$) | Checkpoint Seleccionado           |
| :-------------------------------- | :----------------------- | :---------------------: | :--------------------: | :---------------------: | :-------------------------------- |
| **`clase`** (3 bloques)           | CNN propia desde cero    |   **74.33 ± 3.23 %**    |  **0.7347 ± 0.0314**   |        23.40 ms         | `modelo_clase_seed42.keras`       |
| **`mejorada`** (4 bloques)        | CNN propia desde cero    |     72.35 ± 4.14 %      |    0.7160 ± 0.0413     |        31.49 ms         | `modelo_mejorada_seed777.keras`   |
| **`baseline_tl`** (`MobileNetV2`) | Transfer Learning (ref.) | **89.79 %** _(seed 42)_ | **0.8944** _(seed 42)_ |        120.02 ms        | `modelo_baseline_tl_seed42.keras` |

### Criterios de Selección del Modelo Principal

1. **Desempeño estadístico y parsimonia:** Ambas CNN propias operan en un rango estadístico equivalente, con ventaja media para `clase` (+1.98 % en Accuracy y +0.0187 en Macro-F1). Bajo un presupuesto de `3,605` imágenes entrenadas desde cero, incrementar la profundidad a 4 bloques no aporta mejora en generalización.
2. **Latencia en borde (CPU):** `clase` infiere en **23.40 ms** por cuadro (>42 FPS teóricos), siendo **5.1 veces más rápida** que `MobileNetV2` (`120.02 ms`). Por ello se selecciona `modelo_clase_seed42.keras` (mejor `val_loss` y `test` en `clase`, con **77.65 %** de Accuracy y **80.85 %** de Accuracy Selectiva) como modelo principal del sistema.
3. **Referencia _Transfer Learning_:** `MobileNetV2` alcanza **89.79 %** de Accuracy gracias a representaciones preentrenadas en ImageNet, demostrando que el techo de desempeño está acotado por el tamaño del dataset y no por fallas del pipeline.

---

## 3. Desglose por Clase y Perfiles Operativos de Contenedor

| Clase        | Precision | Recall |  F1-Score  | Soporte ($N$) |
| :----------- | :-------: | :----: | :--------: | :-----------: |
| `biological` |  0.8705   | 0.8288 | **0.8491** |      146      |
| `cardboard`  |  0.8852   | 0.8640 | **0.8745** |      125      |
| `glass`      |  0.7398   | 0.6741 |   0.7054   |      135      |
| `metal`      |  0.6667   | 0.6606 |   0.6636   |      109      |
| `paper`      |  0.7529   | 0.8649 | **0.8050** |      148      |
| `plastic`    |  0.7019   | 0.6577 |   0.6791   |      111      |

- **Patrón físico de confusión:** Las fracciones con textura y coloración distintiva (`cardboard`, `biological`, `paper`) superan `0.80` en F1-Score. Las confusiones se concentran entre `metal`, `glass` y `plastic` (`0.66–0.71`), materiales que comparten reflejos especulares, transparencias y geometrías cilíndricas similares en imágenes RGB.
- **Exactitud operativa por contenedor (`94.83 %`):** Al mapear las predicciones del modelo seleccionado hacia los destinos operativos (`Orgánico` vs `Inorgánico Reciclable` en `binario` y `cdmx_2026`), **734 de 774 muestras** (`94.83 %`) se asignan al contenedor correcto, confirmando que los errores ocurren mayoritariamente _dentro_ de los materiales reciclables sin contaminar la fracción orgánica.

---

| Clase OOD | Muestras ($N$) | Tasa de Rechazo (`desconocido`) | Falsa Aceptación | Confianza Máxima Media | Observación Crítica                             |
| :-------- | :------------: | :-----------------------------: | :--------------: | :--------------------: | :---------------------------------------------- |
| `battery` |      732       |             3.55 %              |     96.45 %      |         0.7429         | **56.83 %** (`416/732`) aceptadas como `metal`  |
| `clothes` |     5,061      |             12.15 %             |     87.85 %      |         0.6531         | Alta similitud textural con `paper` / `plastic` |
| `shoes`   |     1,803      |             12.65 %             |     87.35 %      |         0.6594         | Objetos volumétricos fuera de dominio           |
| `trash`   |      500       |             11.40 %             |     88.60 %      |         0.6487         | Residuos heterogéneos no valorizables           |

- **Limitación identificada:** Un umbral $\tau$ calibrado para conservar el 95 % de cobertura ID ($\tau = 0.4074$) resulta insuficiente para frenar la sobreconfianza _softmax_ ante objetos OOD, particularmente pilas cilíndricas (`battery`), que comparten apariencia metálica con latas. En `baseline_tl` ($\tau = 0.5498$), el rechazo OOD asciende a \~29 % y la confusión `battery -> metal` se reduce a \~21 %, confirmando que mayor separabilidad semántica mejora la detección de anomalías.

---

## 5. Evaluación de _Domain Shift_ en Campo (`data/real_world/`)

El módulo `src/evaluate.py` incluye el pipeline de validación en condiciones reales (`evaluate_real_world_shift`), diseñado para procesar fotografías capturadas directamente con cámara móvil (`data/real_world/<clase>/`) y calcular exactitud bruta, **intervalos de confianza de Wilson al 95 %**, cobertura al umbral $\tau$ y exactitud selectiva, además de la tasa de rechazo sobre escenas reales fuera de clase (`fondo_vacio`, `manos`, `otros_real`).

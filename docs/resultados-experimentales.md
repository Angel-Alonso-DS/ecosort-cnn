# Resultados Experimentales y Análisis Crítico — EcoSort-CNN

Todas las métricas reportadas en este documento corresponden exactamente a los archivos `results/metricas_reporte_*.json` generados sobre el split determinista (`train = 3,605`, `val = 772`, `test = 774`) con preprocesamiento bilineal unificado (`140 × 140` RGB), entrenados en GPU (`NVIDIA GeForce RTX 3050 6GB`) con `EarlyStopping(monitor="val_loss", patience=6)`.

---

## 1. Trazabilidad de Deduplicación Perceptual

La deduplicación global (dHash 64-bit, distancia de Hamming $\le 4$) eliminó **1,600 imágenes** (`results/dedup_removed.csv`):

- **Duplicados intra-clase:** `520` (incluyendo `57` coincidencias exactas con distancia $0$ y `1,543` similitudes cercanas con distancia $1$ a $4$ a resolución $9 \times 8$).
- **Colisiones inter-clase:** `1,080` (`49` en `glass_subtypes`, `493` en `id_vs_id`, `494` en `id_vs_ood` y `44` en `ood_vs_ood`).

---

## 2. Desempeño en Prueba _In-Distribution_ (`ID-Test`, $N = 774$)

### Tabla 1. Desempeño detallado por arquitectura y semilla (calibración de $\tau$ sobre validación ID al 95 % de cobertura)

| Modelo        | Semilla | Accuracy ID-Test |  Macro-F1  | Umbral $\tau$ (Val 95%) | Cobertura ID-Test | Acc. Selectiva ($p \ge \tau$) | Latencia CPU ($p_{50}$ / $p_{95}$) |
| :------------ | :-----: | :--------------: | :--------: | :---------------------: | :---------------: | :---------------------------: | :--------------------------------: |
| `clase`       |  `42`   |   **77.65 %**    | **0.7670** |       **0.4074**        |      94.44 %      |          **80.85 %**          |          23.40 / 24.86 ms          |
| `clase`       |  `123`  |     71.19 %      |   0.7042   |         0.3296          |      95.74 %      |            72.60 %            |          23.31 / 24.74 ms          |
| `clase`       |  `777`  |     74.16 %      |   0.7329   |         0.3596          |      94.70 %      |            76.53 %            |          23.49 / 24.78 ms          |
| `mejorada`    |  `42`   |     68.35 %      |   0.6756   |         0.3098          |      94.83 %      |            70.44 %            |          21.05 / 22.96 ms          |
| `mejorada`    |  `123`  |     72.09 %      |   0.7145   |         0.3021          |      93.67 %      |            73.79 %            |          40.59 / 43.06 ms          |
| `mejorada`    |  `777`  |   **76.61 %**    | **0.7579** |       **0.3663**        |      94.57 %      |          **79.37 %**          |          32.84 / 34.48 ms          |
| `baseline_tl` |  `42`   |   **89.79 %**    | **0.8944** |       **0.5498**        |      93.80 %      |          **91.46 %**          |         120.02 / 138.23 ms         |

### Tabla 2. Resumen estadístico consolidado en ID-Test (media $\pm$ desviación estándar, $n = 3$ semillas)

| Arquitectura      | Enfoque                                 |    Accuracy ID-Test    |       Macro-F1        | Latencia CPU ($p_{50}$) | Modelo Seleccionado               |
| :---------------- | :-------------------------------------- | :--------------------: | :-------------------: | :---------------------: | :-------------------------------- |
| **`clase`**       | CNN propia (3 bloques, curso)           |   **74.33 ± 3.23 %**   |  **0.7347 ± 0.0314**  |        ~23.4 ms         | `modelo_clase_seed42.keras`       |
| **`mejorada`**    | CNN propia (4 bloques, curso)           |     72.35 ± 4.14 %     |    0.7160 ± 0.0413    |        ~31.5 ms         | `modelo_mejorada_seed777.keras`   |
| **`baseline_tl`** | Transfer Learning (`MobileNetV2`, ref.) | **89.79 %** _(1 seed)_ | **0.8944** _(1 seed)_ |        ~120.0 ms        | `modelo_baseline_tl_seed42.keras` |

### Criterio de Selección de Modelo

- **Equivalencia estadística y parsimonia:** La diferencia media entre `clase` (`74.33 ± 3.23 %`) y `mejorada` (`72.35 ± 4.14 %`) es de `1.98` puntos porcentuales, menor que la desviación estándar entre semillas. Con ~3,605 imágenes entrenadas desde cero, incrementar la profundidad a 4 bloques no aporta mejora y eleva la latencia CPU de **23.4 ms** a **31.5 ms**.
- **Ausencia de sesgo de selección:** `modelo_clase_seed42.keras` obtiene simultáneamente la mejor pérdida de validación (`val_loss = 0.7641`) y la mejor exactitud en prueba (`77.65 %`, 601/774 aciertos), siendo 5.1 veces más rápido en CPU que `MobileNetV2` (`120.02 ms`).

---

## 3. Desglose por Clase y Perfiles Operativos de Contenedor

### Tabla 3. Desglose de F1-Score por clase en ID-Test (mejor corrida y media de 3 semillas)

| Clase ID     | Soporte | `clase` (seed 42) | `clase` (media 3 seeds) | `mejorada` (seed 777) | `mejorada` (media 3 seeds) | `baseline_tl` (seed 42) |
| :----------- | :-----: | :---------------: | :---------------------: | :-------------------: | :------------------------: | :---------------------: |
| `biological` |   146   |      0.8610       |         0.8220          |        0.8621         |           0.8214           |         0.9726          |
| `cardboard`  |   125   |      0.9004       |         0.8588          |        0.8803         |           0.8513           |         0.9274          |
| `paper`      |   148   |      0.8552       |         0.7945          |        0.7946         |           0.7316           |         0.8973          |
| `plastic`    |   111   |      0.6783       |         0.6929          |        0.7085         |           0.6584           |         0.8493          |
| `glass`      |   135   |      0.6844       |         0.6203          |        0.6615         |           0.6448           |         0.8657          |
| `metal`      |   109   |      0.6226       |         0.6184          |        0.6406         |           0.5886           |         0.8545          |

- **Análisis de confusión (Figura 1: `results/matriz_confusion_clase_seed42.png`):** `cardboard` (`0.9004`), `biological` (`0.8610`) y `paper` (`0.8552`) concentran el mejor desempeño. Las confusiones principales ocurren entre `metal` (`0.6226`), `plastic` (`0.6783`) y `glass` (`0.6844`) debido a reflejos especulares y transparencias.
- **Exactitud operativa binaria por contenedor:** Al agrupar las 6 categorías en destino operativo (`Orgánico` vs `Inorgánico Reciclable`, perfiles `binario` y `cdmx_2026`), `modelo_clase_seed42.keras` alcanza **94.70 % (733/774)** de acierto de contenedor, ya que la mayoría de los errores ocurre entre materiales reciclables sin contaminar el flujo orgánico.

---

## 4. Evaluación Ciega _Out-Of-Distribution_ (OOD, $N = 8,082$)

### Tabla 4. Tasa de rechazo OOD (`desconocido`) y confianza media con $\tau$ calibrado al 95 % de cobertura ID

| Clase OOD | Imágenes ($N$) | `clase` (seed 42) Rechazo | `clase` (seed 42) Conf. Media | `mejorada` (seed 777) Rechazo | `baseline_tl` (seed 42) Rechazo |
| :-------- | :------------: | :-----------------------: | :---------------------------: | :---------------------------: | :-----------------------------: |
| `battery` |      736       |          3.94 %           |            0.7642             |            2.85 %             |             30.16 %             |
| `clothes` |     5,051      |          10.95 %          |            0.6615             |            12.16 %            |             36.27 %             |
| `shoes`   |     1,800      |          10.50 %          |            0.6661             |            10.67 %            |             33.44 %             |
| `trash`   |      495       |          5.05 %           |            0.7314             |            7.47 %             |             24.04 %             |

### Tabla 5. Falsa aceptación crítica de pilas (`battery`) clasificadas como `metal`

| Modelo (Semilla)     | Umbral $\tau$ | `battery` Rechazada | `battery` $\rightarrow$ `metal` (Conteo / %) |
| :------------------- | :-----------: | :-----------------: | :------------------------------------------: |
| `clase` (`42`)       |    0.4074     |       3.94 %        |           **348 / 736 (47.28 %)**            |
| `clase` (`123`)      |    0.3296     |       1.77 %        |             457 / 736 (62.09 %)              |
| `clase` (`777`)      |    0.3596     |       3.26 %        |             317 / 736 (43.07 %)              |
| `mejorada` (`42`)    |    0.3098     |       1.36 %        |             433 / 736 (58.83 %)              |
| `mejorada` (`123`)   |    0.3021     |       1.77 %        |             382 / 736 (51.90 %)              |
| `mejorada` (`777`)   |    0.3663     |       2.85 %        |             440 / 736 (59.78 %)              |
| `baseline_tl` (`42`) |    0.5498     |       30.16 %       |           **191 / 736 (25.95 %)**            |

- **Limitación medida:** Calibrar $\tau$ exclusivamente con datos ID al 95 % de cobertura deja umbrales bajos (`0.30–0.41`) en las CNN propias, provocando que entre **43.1 % y 62.1 %** de las pilas (`battery`) sean aceptadas como `metal`. Esto confirma la necesidad de señalización física preventiva para pilas y electrónicos en puntos de acopio.

---

## 5. Evaluación de *Domain Shift* en Entorno Real (`data/real_world/`, $N = 108$)

Se evaluó el desempeño fuera de laboratorio mediante **108 fotografías propias** tomadas con cámara móvil ($n = 18$ por cada una de las 6 categorías activas) en condiciones domésticas reales, calculando intervalos de confianza de Wilson al 95 %:

### Tabla 6. Desempeño en captura real (`data/real_world/`, $N = 108$, $n = 18$ por clase)

| Clase Real ($n=18$) | `clase` (seed 42) Acc. Bruta | IC Wilson 95 % (`clase` 42) | `mejorada` (seed 777) Acc. Bruta | `baseline_tl` (seed 42) Acc. Bruta |
| :--- | :---: | :---: | :---: | :---: |
| **`cardboard`** | **77.78 %** (14/18) | `[54.78 %, 91.00 %]` | 66.67 % (12/18) | **88.89 %** (16/18) |
| **`biological`** | **61.11 %** (11/18) | `[38.62 %, 79.70 %]` | **66.67 %** (12/18) | **72.22 %** (13/18) |
|| **`metal`** | **38.89 %** (7/18) | `[20.30 %, 61.38 %]` | 16.67 % (3/18) | 27.78 % (5/18) |
| **`plastic`** | **38.89 %** (7/18) | `[20.30 %, 61.38 %]` | 27.78 % (5/18) | **66.67 %** (12/18) |
| **`glass`** | 16.67 % (3/18) | `[5.84 %, 39.22 %]` | 5.56 % (1/18) | 27.78 % (5/18) |
| **`paper`** | 11.11 % (2/18) | `[3.10 %, 32.80 %]` | 11.11 % (2/18) | 27.78 % (5/18) |
| **Global ($N=108$)** | **40.74 %** (44/108) | `[31.95 %, 50.17 %]` | **32.41 %** (35/108) | **51.85 %** (56/108) |

* **Análisis de *Domain Shift*:** Frente al `77.65 %` obtenido en `ID-Test`, la exactitud global en entorno real desciende a **40.74 %** (`IC 95 %: [31.95 %, 50.17 %]`) en `clase` seed 42 (y **51.85 %** en `baseline_tl`). Mientras que materiales con textura y color distintivos como `cardboard` (`77.78 %`) y `biological` (`61.11 %`) mantienen buena generalización, materiales transparentes o blancos (`glass` `16.67 %`, `paper` `11.11 %`) sufren caída por reflejos especulares y fondos domésticos no uniformes, evidenciando la necesidad de un fondo controlado en el punto de captura o *fine-tuning* con datos locales.



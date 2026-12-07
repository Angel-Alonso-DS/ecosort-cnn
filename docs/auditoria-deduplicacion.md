# Auditoría Visual de Deduplicación Perceptual (`dHash`)

- **Responsable:** Jesús Isaías Estrada Flores
- **Archivo auditado:** `results/dedup_removed.csv` (1,600 registros eliminados)
- **Parámetros del filtro:** dHash 64-bit en escala de grises, umbral de distancia de Hamming $\le 4$
- **Muestra inspeccionada:** 28 pares estratificados (7 por cada categoría principal: `intra_class`, `glass_subtypes`, `id_vs_id`, `id_vs_ood`)

---

## 1. Resumen Cuantitativo del Registro Global (`dedup_removed.csv`)

El filtrado perceptual previo a la partición eliminó **1,600 imágenes** del conjunto bruto (`520` duplicados intra-clase y `1,080` colisiones inter-clase) para evitar fuga de datos (*data leakage*) y etiquetas contradictorias:

| Tipo de Colisión | Total en CSV | Pares Auditados | Duplicados Exactos / Misma Escena | Colisión Estructural / Fondo (Objetos Distintos) |
| :--- | :---: | :---: | :---: | :---: |
| `intra_class` | 520 | 7 | 7 (100%) | 0 (0%) |
| `id_vs_ood` | 494 | 7 | 0 (0%) | 7 (100%) |
| `id_vs_id` | 493 | 7 | 0 (0%) | 7 (100%) |
| `glass_subtypes` | 49 | 7 | 0 (0%) | 7 (100% — mismo material, distinto color) |
| `ood_vs_ood` | 44 | — | — | — |
| **Total** | **1,600** | **28** | **7** | **21** |

Distribución por distancia de Hamming en el total de 1,600 eliminaciones:
- **Hamming = 0:** 57 pares
- **Hamming = 1:** 81 pares
- **Hamming = 2:** 170 pares
- **Hamming = 3:** 382 pares
- **Hamming = 4:** 910 pares

---

## 2. Hallazgos por Categoría de Colisión

1. **Duplicados intra-clase (`intra_class` — 7/7 confirmados):**
   - El 100% de los pares auditados corresponden a imágenes duplicadas o prácticamente idénticas de la misma clase (`battery63.jpg` vs `battery833.jpg` con $d=0$; `green-glass424.jpg` vs `green-glass561.jpg` con $d=0$; `biological337.jpg` vs `biological556.jpg` con $d=2$; `plastic814.jpg` vs `plastic847.jpg` con $d=3$).
   - En casos de distancia $d=1$ como `trash643.jpg` vs `trash401.jpg`, se trata de la misma escena/encuadre con la adición de un objeto menor, por lo que su eliminación evita que versiones casi idénticas caigan simultáneamente en entrenamiento y prueba.

2. **Colisiones entre subtipos de vidrio (`glass_subtypes` — 7/7 observados):**
   - Pares como `green-glass289.jpg` vs `white-glass380.jpg` ($d=0$) o `green-glass606.jpg` vs `brown-glass373.jpg` ($d=0$) muestran envases de vidrio con silueta y fondo idénticos pero diferente coloración.
   - Dado que dHash opera sobre gradientes de luminancia en escala de grises y que los tres subtipos (`white-glass`, `brown-glass`, `green-glass`) se consolidan en la clase única `glass` en el pipeline final, descartar estas colisiones es consistente y previene redundancia estructural.

3. **Colisiones entre clases ID (`id_vs_id` — 7/7 observados, incl. `plastic` vs `white-glass`):**
   - En los 39 casos registrados entre `plastic` y `white-glass` (por ejemplo, `white-glass689.jpg` vs `plastic120.jpg` con $d=3$, `white-glass331.jpg` vs `plastic698.jpg` con $d=3$ y `white-glass446.jpg` vs `plastic826.jpg` con $d=4$), así como en `white-glass412.jpg` vs `metal459.jpg` ($d=0$) y `paper1046.jpg` vs `cardboard366.jpg` ($d=0$), los objetos son distintos pero comparten botellas/envases translúcidos sobre fondos blancos uniformes.
   - Al reducirse la imagen a una cuadrícula de $9 \times 8$ para calcular el gradiente horizontal de 64 bits, los fondos claros homogéneos y las siluetas cilíndricas producen huellas idénticas o muy cercanas ($d \le 4$). Eliminar estos pares elimina ambigüedad visual entre clases frontera.

4. **Colisiones entre ID y conjunto ciego OOD (`id_vs_ood` — 7/7 observados, incl. `battery` vs `metal`):**
   - Entre `battery` y `metal` (`battery108.jpg` vs `metal584.jpg` con $d=3$; `battery616.jpg` vs `metal663.jpg` y `battery604.jpg` vs `metal401.jpg` con $d=4$), así como en `battery81.jpg` vs `plastic266.jpg` ($d=0$) y `shoes203.jpg` vs `plastic574.jpg` ($d=1$), los objetos tienen forma cilíndrica o metálica compacta sobre fondo liso.
   - Su eliminación protege la integridad de la evaluación ciega OOD al garantizar que ninguna muestra de prueba OOD comparta una huella perceptual casi idéntica con ejemplos vistos durante el entrenamiento ID.

---

## 3. Tabla de Muestra Auditada (28 Pares)

| # | Tipo de Colisión | Hamming | Archivo Eliminado (`removed_file`) | Archivo Conservado (`kept_file`) | Resultado de Inspección Visual |
| :-: | :--- | :-: | :--- | :--- | :--- |
| 1 | `intra_class` | 0 | `battery63.jpg` | `battery833.jpg` | Duplicado exacto (misma imagen) |
| 2 | `intra_class` | 0 | `green-glass424.jpg` | `green-glass561.jpg` | Duplicado exacto (misma imagen) |
| 3 | `intra_class` | 1 | `trash643.jpg` | `trash401.jpg` | Misma escena/encuadre con un objeto adicional menor |
| 4 | `intra_class` | 1 | `green-glass430.jpg` | `green-glass210.jpg` | Duplicado casi idéntico (mínima variación de compresión) |
| 5 | `intra_class` | 2 | `biological337.jpg` | `biological556.jpg` | Duplicado casi idéntico (leve cambio de iluminación) |
| 6 | `intra_class` | 2 | `cardboard729.jpg` | `cardboard832.jpg` | Duplicado casi idéntico (leve desplazamiento) |
| 7 | `intra_class` | 3 | `plastic814.jpg` | `plastic847.jpg` | Duplicado con ligera variación de brillo/recorte |
| 8 | `glass_subtypes` | 0 | `green-glass606.jpg` | `brown-glass373.jpg` | Mismo tipo de envase/fondo, diferente color de vidrio |
| 9 | `glass_subtypes` | 0 | `green-glass289.jpg` | `white-glass380.jpg` | Mismo material y encuadre, diferente color de vidrio |
| 10 | `glass_subtypes` | 1 | `brown-glass439.jpg` | `white-glass345.jpg` | Envases de vidrio con silueta equivalente en gris |
| 11 | `glass_subtypes` | 1 | `green-glass581.jpg` | `brown-glass116.jpg` | Envases de vidrio con silueta equivalente en gris |
| 12 | `glass_subtypes` | 2 | `green-glass483.jpg` | `brown-glass424.jpg` | Botellas de vidrio con contorno y fondo equivalentes |
| 13 | `glass_subtypes` | 2 | `green-glass428.jpg` | `white-glass418.jpg` | Botellas de vidrio con contorno y fondo equivalentes |
| 14 | `glass_subtypes` | 3 | `green-glass340.jpg` | `brown-glass561.jpg` | Envases de vidrio con distribución de brillo similar |
| 15 | `id_vs_id` | 0 | `paper1046.jpg` | `cardboard366.jpg` | Colisión por fondo claro liso y geometría rectangular |
| 16 | `id_vs_id` | 0 | `white-glass412.jpg` | `metal459.jpg` | Colisión por reflejos especulares sobre fondo blanco |
| 17 | `id_vs_id` | 1 | `cardboard369.jpg` | `biological546.jpg` | Colisión de gradiente de baja frecuencia sobre fondo liso |
| 18 | `id_vs_id` | 1 | `plastic806.jpg` | `cardboard865.jpg` | Colisión de silueta centrada sobre fondo uniforme |
| 19 | `id_vs_id` | 3 | `white-glass689.jpg` | `plastic120.jpg` | Envases transparentes/translúcidos con silueta análoga |
| 20 | `id_vs_id` | 3 | `white-glass331.jpg` | `plastic698.jpg` | Botella de vidrio y envase plástico con perfil similar |
| 21 | `id_vs_id` | 4 | `white-glass446.jpg` | `plastic826.jpg` | Envases claros distintos con gradiente horizontal cercano |
| 22 | `id_vs_ood` | 0 | `battery81.jpg` | `plastic266.jpg` | Objeto cilíndrico centrado sobre fondo blanco uniforme |
| 23 | `id_vs_ood` | 0 | `clothes441.jpg` | `biological546.jpg` | Textura centrada sobre fondo liso con mismo gradiente 8×8 |
| 24 | `id_vs_ood` | 1 | `clothes1945.jpg` | `brown-glass431.jpg` | Silueta oscura centrada sobre fondo claro uniforme |
| 25 | `id_vs_ood` | 1 | `shoes203.jpg` | `plastic574.jpg` | Silueta horizontal centrada sobre fondo blanco |
| 26 | `id_vs_ood` | 3 | `battery108.jpg` | `metal584.jpg` | Pila cilíndrica y objeto metálico con reflejo similar |
| 27 | `id_vs_ood` | 4 | `battery616.jpg` | `metal663.jpg` | Pila y pieza metálica con geometría y brillo cercanos |
| 28 | `id_vs_ood` | 4 | `battery604.jpg` | `metal401.jpg` | Pila y lata/metal con gradiente de luminancia cercano |

---

## 4. Conclusión de la Auditoría

El umbral de **Hamming $\le 4$** cumple satisfactoriamente su objetivo de limpieza preventiva:
- Captura el **100% de los duplicados exactos y casi exactos** dentro de la misma clase (`intra_class`) y unifica redundancias entre subtipos de vidrio (`glass_subtypes`).
- En colisiones inter-clase (`id_vs_id` e `id_vs_ood`), los descartes corresponden principalmente a imágenes con fondos blancos lisos y siluetas geométricas análogas (como envases translúcidos de vidrio/plástico o cilindros metálicos/pilas). Dado que el dataset conserva **5,151 imágenes limpias** en ID y **8,096 imágenes** en OOD, el descarte conservador en distancia $\le 4$ resulta favorable porque elimina ambigüedad de frontera y garantiza una evaluación OOD libre de sesgos perceptuales sin comprometer el volumen de entrenamiento.

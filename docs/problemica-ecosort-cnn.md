# Problemática Ambiental y Alcance del Sistema — EcoSort-CNN

## 1. Contexto de los Residuos Sólidos Urbanos en México

La gestión integral de los Residuos Sólidos Urbanos (RSU) constituye uno de los principales desafíos ambientales y operativos en las ciudades de México. De acuerdo con los reportes oficiales de presentación del **Diagnóstico Básico para la Gestión Integral de los Residuos (DBGIR 2026)** de la Secretaría de Medio Ambiente y Recursos Naturales (SEMARNAT, mayo de 2026):

- **Generación nacional diaria:** México genera aproximadamente **139,902 toneladas de RSU al día**.
- **Generación per cápita:** El promedio nacional se ubica alrededor de **1.08 kg/hab/día** (`1.076 kg/hab/día`).
- **Fracción susceptible de aprovechamiento:** Cerca del **31.56 %** de los residuos generados corresponde a materiales valorizables (papel, cartón, plásticos, vidrio y metales).

### Problema Operativo: Contaminación Cruzada en Origen

Cuando los residuos reciclables se mezclan con materia orgánica (restos de comida, líquidos y residuos biodegradables), materiales fibrosos como el papel y el cartón absorben humedad y grasas, degradando su calidad y reduciendo su tasa real de reciclaje. De igual forma, el ingreso de residuos peligrosos o de manejo especial (como pilas y baterías) en contenedores convencionales representa un riesgo químico y operativo en plantas de separación.

---

## 2. Solución Implementada y Alcance del Sistema

**EcoSort-CNN** implementa un clasificador visual ligero (`140 × 140` píxeles RGB) basado en Redes Neuronales Convolucionales (CNN) diseñadas desde cero, orientado a asistir en la separación preliminar en puntos de acopio domésticos y escolares mediante cámara convencional.

### 2.1 Categorías Activas (_In-Distribution_, ID)

El modelo opera sobre **6 clases visuales** representativas de los principales flujos domésticos separables mediante imagen RGB:

| Clase ID     | Materiales Comprendidos                                          | Destino (`binario`) | Destino (`cdmx_2026`)                   |
| :----------- | :--------------------------------------------------------------- | :------------------ | :-------------------------------------- |
| `biological` | Restos de alimentos, cáscaras, residuos orgánicos biodegradables | Orgánico            | Orgánico (Contenedor Verde)             |
| `cardboard`  | Cajas y empaques de cartón corrugado o rígido                    | Inorgánico          | Inorgánico Reciclable (Contenedor Gris) |
| `glass`      | Envases y botellas de vidrio (transparente, ámbar y verde)       | Inorgánico          | Inorgánico Reciclable (Contenedor Gris) |
| `metal`      | Latas de aluminio, envases metálicos y hojalata                  | Inorgánico          | Inorgánico Reciclable (Contenedor Gris) |
| `paper`      | Hojas, periódicos, revistas y papel limpio                       | Inorgánico          | Inorgánico Reciclable (Contenedor Gris) |
| `plastic`    | Botellas PET, envases rígidos y empaques plásticos               | Inorgánico          | Inorgánico Reciclable (Contenedor Gris) |

### 2.2 Categorías Externas (_Out-Of-Distribution_, OOD) y Abstención

Para evaluar el comportamiento del modelo ante objetos ajenos a su entrenamiento sin introducir sesgos en el aprendizaje, se aislaron **4 categorías externas** (`8,096` imágenes en total):

- **`battery` (732 imágenes):** Residuo peligroso / de manejo especial. Por su carcasa metálica y forma cilíndrica, presenta alta similitud visual con latas (`metal`), por lo que la interfaz despliega una advertencia explícita para su canalización a centros de acopio especiales.
- **`clothes` (5,061 imágenes) y `shoes` (1,803 imágenes):** Textiles y calzado empleados como prueba ciega OOD al no formar parte de las 6 clases entrenadas.
- **`trash` (500 imágenes):** Residuos mezclados sin firma visual homogénea.

En inferencia, si la probabilidad máxima _softmax_ es inferior al umbral calibrado $\tau$ ($\max_k P(y = k \mid x) < \tau$), el sistema se abstiene y clasifica la captura como **`"desconocido"`**.

### 2.3 Delimitación del Perfil `cdmx_2026`

La norma de separación vigente en la Ciudad de México (desde enero de 2026) establece **tres flujos**:

1. **Contenedor Verde:** Residuos Orgánicos.
2. **Contenedor Gris:** Residuos Inorgánicos Reciclables (incluyendo papel, cartón, plástico, vidrio, metales y textiles).
3. **Contenedor Naranja:** Residuos Inorgánicos No Reciclables (sanitarios, colillas, envolturas metalizadas compuestas, etc.).

En `EcoSort-CNN`, el perfil `cdmx_2026` automatiza la asignación entre los contenedores **Verde** (`biological`) y **Gris** (`cardboard`, `glass`, `metal`, `paper`, `plastic`), delegando materiales no incluidos en el modelo visual (textiles y fracciones no reciclables) al estado **`"desconocido"`** para inspección manual.

---

## 3. Referencias Bibliográficas (APA 7)

- Gobierno de la Ciudad de México / Secretaría del Medio Ambiente (SEDEMA). (2025). _Lineamientos para la separación de residuos sólidos urbanos en la Ciudad de México (esquema Verde, Gris y Naranja 2026)_. SEDEMA CDMX.
- Secretaría de Medio Ambiente y Recursos Naturales (SEMARNAT). (2026). _Diagnóstico Básico para la Gestión Integral de los Residuos (DBGIR 2026)_. Gobierno de México.

# Problemática Ambiental, Objetivo e Impacto — EcoSort-CNN

## 1. Contexto de los Residuos Sólidos Urbanos en México

La gestión integral de los Residuos Sólidos Urbanos (RSU) constituye uno de los retos ambientales y operativos más críticos en las zonas urbanas de México. De acuerdo con los datos oficiales presentados en el **Diagnóstico Básico para la Gestión Integral de los Residuos (DBGIR 2026)** de la Secretaría de Medio Ambiente y Recursos Naturales (SEMARNAT, mayo de 2026):

- **Generación nacional diaria:** México genera aproximadamente **139,902 toneladas de RSU al día**.
- **Generación per cápita:** El promedio nacional se sitúa en **1.076 kg/hab/día** (~**1.08 kg/hab/día**).
- **Fracción susceptible de aprovechamiento:** Alrededor del **31.56 %** de los residuos generados corresponde a materiales valorizables (papel, cartón, plásticos, vidrio y metales).

En la práctica operativa, cuando estos materiales valorizables se depositan mezclados con materia orgánica (restos de alimentos y líquidos), el papel y el cartón absorben humedad y grasas, reduciendo su calidad técnica para el reciclaje. Paralelamente, la presencia de residuos peligrosos o de manejo especial (como pilas y baterías) en los contenedores domésticos representa un riesgo químico en las plantas de separación.

---

## 2. Objetivo General e Impacto Esperado

- **Objetivo general:** Desarrollar y evaluar un sistema de visión artificial basado en Redes Neuronales Convolucionales (CNN) entrenadas desde cero que clasifique imágenes de residuos sólidos urbanos en seis categorías (`biological`, `cardboard`, `glass`, `metal`, `paper`, `plastic`), para apoyar la separación preliminar en origen entre residuos orgánicos y reciclables mediante perfiles configurables y detección de incertidumbre, reportando de manera transparente su desempeño, latencia y límites ante objetos fuera de dominio.
- **Impacto esperado:**
  - **Impacto ambiental:** Disminuir la contaminación cruzada de materiales reciclables con residuos orgánicos en puntos de acopio domésticos y escolares, preservando la calidad de los materiales valorizables y alertando sobre residuos peligrosos (como pilas) que requieren acopio especializado.
  - **Impacto educativo:** Orientar a los usuarios en tiempo real sobre el destino correcto de cada residuo conforme a esquemas vigentes de separación en origen (`binario` y `cdmx_2026`).

---

## 3. Alcance Técnico del Sistema

### 3.1 Clases Activas (_In-Distribution_, ID)

El sistema clasifica **6 categorías visuales** separables mediante cámara RGB estándar (`140 × 140` píxeles):

| Clase ID     | Descripción de Materiales                                        | Perfil `binario` | Perfil `cdmx_2026`                      |
| :----------- | :--------------------------------------------------------------- | :--------------- | :-------------------------------------- |
| `biological` | Restos de alimentos, cáscaras, residuos orgánicos biodegradables | Orgánico         | Orgánico (Contenedor Verde)             |
| `cardboard`  | Cajas y empaques de cartón corrugado o rígido                    | Inorgánico       | Inorgánico Reciclable (Contenedor Gris) |
| `glass`      | Envases y botellas de vidrio (transparente, ámbar y verde)       | Inorgánico       | Inorgánico Reciclable (Contenedor Gris) |
| `metal`      | Latas de aluminio, envases metálicos y hojalata                  | Inorgánico       | Inorgánico Reciclable (Contenedor Gris) |
| `paper`      | Hojas, periódicos, revistas y papel limpio                       | Inorgánico       | Inorgánico Reciclable (Contenedor Gris) |
| `plastic`    | Botellas PET, envases rígidos y empaques plásticos               | Inorgánico       | Inorgánico Reciclable (Contenedor Gris) |

### 3.2 Clases Excluidas (_Out-Of-Distribution_, OOD) y Abstención

Se reservaron **4 categorías externas** (`8,082` imágenes limpias tras deduplicación) exclusivamente para evaluación ciega fuera de distribución:

- **`battery` (736 imágenes):** Residuo peligroso / de manejo especial con carcasa metálica.
- **`clothes` (5,051 imágenes) y `shoes` (1,800 imágenes):** Textiles y calzado fuera del dominio de 6 materiales.
- **`trash` (495 imágenes):** Residuos mezclados o no valorizables.

Cuando la confianza máxima _softmax_ es inferior al umbral calibrado ($\max_k P(y=k \mid x) < \tau$), el sistema responde **`"desconocido"`** e instruye verificación manual.

### 3.3 Alcance frente al Esquema CDMX 2026

La regulación vigente en la Ciudad de México (enero de 2026) establece **tres flujos**: **Verde** (Orgánico), **Gris** (Inorgánico Reciclable, que incluye textiles) y **Naranja** (Inorgánico No Reciclable). Dado que `EcoSort-CNN` reconoce 6 materiales visuales, el perfil `cdmx_2026` cubre explícitamente los contenedores **Verde** y **Gris**, delegando objetos no entrenados al estado de abstención **`"desconocido"`**.

---

## 4. Referencias (Formato APA 7)

- Congreso de la Ciudad de México. (2025, 24 de diciembre). _Ley de Residuos Sólidos del Distrito Federal (última reforma publicada en la Gaceta Oficial de la Ciudad de México)_. Procuraduría Ambiental y del Ordenamiento Territorial (PAOT). <https://paot.org.mx/centro/leyes/df/pdf/2026/LEY%20DE%20RESIDUOS%20SOLIDOS%20DE%20LA%20CIUDAD%20DE%20MEXICO%2024_12_2025.pdf>
- Secretaría de Medio Ambiente y Recursos Naturales (SEMARNAT). (2026, mayo). _Diagnóstico Básico para la Gestión Integral de los Residuos (DBGIR 2026)_. Gobierno de México. <https://www.proyectosmexico.gob.mx/como-invertir-en-infraestructura-en-mexico/ciclo-inversion/residuos-solidos/>

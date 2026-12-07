# Guion del video de entrega — EcoSort-CNN

**Duración máxima:** 15 min · **Entrega:** lunes 7-dic-2026, 09:00 · **Formato:** video en Google Drive con permiso de lectura para el profesor.

| Bloque | Expositor | Tiempo | Diapositivas |
| :-- | :-- | :-: | :-- |
| 1 | Alan Suriel Cabrera Fabian | 0:00–4:30 | Portada, Tabla 1 (contexto), Figura 1 (parte inicial) |
| 2 | Jesús Isaías Estrada Flores | 4:30–9:30 | Tabla 2, Figura 2, Tabla 3 |
| 3 | Angel Manuel Alonso Gómez | 9:30–14:30 | Figura 1 (pipeline), Tabla 4, Figura 3, demo en vivo |

**Control de tiempo:** el guion hablado suma ~1,400 palabras (~10 min a 140 palabras por minuto), más la demo en vivo y las pausas: ≈ 12–13 min. Cronométrenlo; si pasa de 15, acorten primero los cierres.

Regla de la rúbrica: toda tabla y figura va **numerada, con epígrafe**, y se **menciona en voz alta** ("como muestra la Tabla 2…").

---

## Bloque 1 — Alan (~440 palabras)

**[0:00 · Portada] Presentación (20 s) — mostrar portada e índice**
"Buenos días. Somos el equipo de EcoSort-CNN. Yo soy Alan Cabrera y voy a presentar la problemática ambiental, por qué elegimos seis clases y cómo se conectan con los contenedores reales. Después Jesús presenta los experimentos y Angel la arquitectura y la demo."

**[0:20 · Datos del DBGIR 2026] El problema (1 min 15 s)**
"El Diagnóstico Básico para la Gestión Integral de los Residuos 2026 de SEMARNAT, presentado el 20 de mayo, estima que México genera **139,902 toneladas diarias** de residuos sólidos urbanos, unos **1.076 kilogramos por habitante al día** (Tabla 7, página 31). De ese total, **40.15 %** son orgánicos, **36.26 %** son materiales susceptibles de aprovechamiento y **23.59 %** son otros residuos (Gráfica 1, página 41)."
"Aquí una aclaración de rigor: 139,902 es la generación **total**; el 36.26 % es solo la **fracción aprovechable** de ese total. No son lo mismo y no deben mezclarse."
"A pesar de ese potencial, SEMARNAT reporta que solo el 5 % recibe algún tratamiento y el 72 % no pasa por valorización (comunicado de prensa del 20 de mayo de 2026). Y la recolección separada es de 14,679 toneladas diarias: el **10.4 %** de lo generado (Tabla 7, página 31); la Ciudad de México aporta el 81.48 % de esa recolección separada (Tabla 22, página 50)."

**[1:35 · Hipótesis] Wishcycling (45 s)**
"Nuestra hipótesis se enfoca en el punto de origen: cuando una persona no sabe de qué material es un objeto y lo deposita en el contenedor equivocado. Un residuo orgánico húmedo junto a cartón o papel deteriora la fibra y puede hacer que el lote se rechace. EcoSort-CNN no pretende resolver toda la brecha de infraestructura; ataca el error de identificación de material antes de depositar."

**[2:20 · Tabla 1 / cobertura] Las seis clases (50 s)**
"Entrenamos seis clases: biological, cardboard, glass, metal, paper y plastic. Según la composición nacional del DBGIR (Tabla 14, página 40), cubren cerca del **58.4 % del peso total** de los residuos y alrededor del **80.5 % de los materiales aprovechables**. Quedan fuera Tetra Pak, textiles y unicel, que el sistema envía a 'desconocido'."

**[3:10 · Perfiles de contenedores] Alcance real (1 min)**
"El sistema tiene dos perfiles. El perfil **binario**: orgánico e inorgánico. Y el perfil **cdmx_2026**: desde enero de 2026 la Ciudad de México usa tres contenedores: **Verde** para orgánicos, **Gris** para inorgánicos reciclables y **Naranja** para no reciclables. EcoSort solo asigna Verde y Gris. Lo que pertenece al Naranja, los textiles —que en CDMX son reciclables pero no están entrenados— y los residuos peligrosos, como pilas, se marcan como 'desconocido' y requieren verificación del usuario."
"Un punto que defenderemos: la exactitud operativa de **94.7 %** (733 de 774) corresponde a la decisión **binaria** de destino; la exactitud fina de **seis clases** del mismo modelo es de **77.65 %**. Son métricas distintas."

**[4:10 · Transición]** "Con este alcance claro, Jesús explica cómo medimos el desempeño."

---

## Bloque 2 — Jesús Isaías (~370 palabras)

**[4:30 · Diseño experimental] (50 s)**
"Gracias, Alan. Yo explico cómo medimos el desempeño. Comparamos tres modelos: **clase**, una CNN de tres bloques; **mejorada**, una CNN de cuatro bloques; y **baseline_tl**, una referencia con transfer learning sobre MobileNetV2. Las dos CNN propias se entrenaron con tres semillas, 42, 123 y 777, para no depender de una sola corrida. El conjunto de datos se parte de forma determinista en 3,605 imágenes de entrenamiento, 772 de validación y 774 de prueba (**Tabla 1**)."

**[5:20 · Limpieza con dHash] (1 min)**
"Antes de partir los datos limpiamos duplicados con una huella perceptual dHash de 64 bits y una distancia de Hamming máxima de 4. De 15,515 imágenes, descartamos 1,600: 520 duplicados dentro de una misma clase y 1,080 colisiones entre clases. Quedaron 13,915 imágenes únicas. Esto evita que la misma foto aparezca en entrenamiento y en prueba, que inflaría la exactitud. Además, el vidrio original venía en tres colores y lo unimos en una sola clase `glass` de 900 imágenes con un muestreo estratificado."

**[6:20 · Tabla 2] (1 min 15 s)**
"En la **Tabla 2** están los resultados en prueba. La CNN **clase** alcanza 74.33 % de exactitud con desviación de 3.23, y la **mejorada** 72.35 % con desviación de 4.14. La diferencia, menos de dos puntos, es menor que la variación entre semillas, así que no podemos decir que la mejorada sea mejor. Elegimos **clase** por parsimonia y velocidad: unos 23 milisegundos en CPU contra 31 de la mejorada. El **baseline con transfer learning** llega a 89.79 %, pero con una sola semilla y unos 120 milisegundos de latencia."

**[7:35 · Figura 2] (1 min)**
"La **Figura 2** muestra, a la izquierda, las curvas de entrenamiento de clase con semilla 42: se ve un sobreajuste moderado. A la derecha, la matriz de confusión. Los errores se concentran entre **metal, glass y plastic**, materiales con reflejos y transparencias. En la clasificación binaria de destino, orgánico contra inorgánico reciclable, la exactitud es de 94.7 %."

**[8:35 · Tabla 3] (1 min)**
"Por último, objetos fuera de dominio. Calibramos un umbral τ para que el modelo conteste solo cuando su confianza es suficiente, con una cobertura del 95 % en validación. Con objetos que el modelo no conoce (**Tabla 3**), el rechazo es bajo: 3.94 % en pilas, 10.95 % en ropa, 10.50 % en zapatos y 5.05 % en basura general. El riesgo crítico es que el **47.28 % de las pilas se acepta como metal**; entre los modelos propios el rango es de 43 a 62 %. Por eso las pilas necesitan señalización física, y no solo el modelo."

**[9:30 · Transición]** "Con estos límites claros, Angel explica la arquitectura y prueba el sistema con fotos propias."

---

## Bloque 3 — Angel (~330 palabras)

**[9:30 · Figura 1] Arquitectura reproducible (1 min 15 s)**
"Gracias, Jesús. Yo presento cómo está construido el sistema. La **Figura 1** muestra el pipeline: un `split_data` determinista, un generador de imágenes con interpolación bilineal, las CNN clase y mejorada, la calibración del umbral τ y la aplicación en OpenCV. Las rutas, el tamaño de imagen de 140 por 140 y los hiperparámetros están centralizados en un solo archivo, `config.py`, y las librerías tienen versiones fijas en `requirements.txt`: TensorFlow 2.21, Keras 3.13, NumPy y OpenCV."

**[10:45 · Paridad de preprocesamiento] (45 s)**
"Un punto técnico importante es la **paridad**: el entrenamiento, la evaluación y la demo en vivo usan exactamente el mismo preprocesamiento, redimensionado bilineal a 140 por 140 y escala de 0 a 1. Lo verificamos con una prueba automática en `tests/test_pipeline.py`, y la diferencia numérica máxima es cero. Así evitamos que el modelo se comporte distinto en la demo que en las métricas."

**[11:30 · Tabla 4] Domain shift con fotos propias (1 min 45 s)**
"Para probar el sistema fuera del dataset tomamos **108 fotos propias**, 18 por clase. En la **Tabla 4** vemos que la exactitud total baja a **40.74 %**, con un intervalo de Wilson al 95 % de 32 a 50 %, contra 77.65 % en el conjunto de prueba. Por clase: cardboard 77.78 %, biological 61.11 %, metal y plastic 38.89 %, glass 16.67 % y paper 11.11 %. Con el umbral τ el sistema contesta en el 80.56 % de los casos y acierta el 43.68 % de esas respuestas. No medimos la causa, pero probablemente influyen la iluminación, los fondos y la cámara, distintos a los del dataset público. Además, la tasa de rechazo con fotos de fondo vacío o manos quedó **pendiente**, porque no alcanzamos a capturarlas. Preferimos reportar esta caída con claridad antes que ocultarla."

**[13:15 · Demo en vivo y Figura 3] (1 min 15 s)**
"Ahora la demostración. Corremos `python demo/app_opencv.py --profile cdmx_2026`. (Antes de grabar: tener listas 6 imágenes, una por clase, y 1 o 2 de fuera de clase.) El sistema muestra la clase, la confianza y el contenedor: Verde para orgánicos y Gris para reciclables. Probamos una imagen de cada una de las seis clases y después un objeto que el modelo no conoce, como una pila o una prenda de ropa: si la confianza está bajo el umbral, responde 'desconocido' en lugar de adivinar. La **Figura 3** es una captura de esta demo."

**[14:30 · Cierre del bloque] (15 s)**
"Con esto cerramos la parte técnica. Sigue el cierre del equipo."

---

## Cierre del video (≈3 min, 1 min por persona)

Cada integrante dice: **a) qué aprendió, b) cuál fue su mayor reto y c) un suceso relevante**. Los textos son borradores: cada quien debe ajustarlos a su experiencia real y decirlos con sus palabras.

**1. Alan (≈1 min)**
"Aprendí que una cifra citada en un README no es una cifra verificada: al revisar el DBGIR 2026 en el PDF oficial encontramos que la fracción aprovechable es 36.26 %, no 31.56 %, y lo corregimos con la página exacta. Lo más difícil fue distinguir qué mide cada porcentaje: generación total, fracción aprovechable y recolección separada. Lo relevante: con fotos propias la exactitud bajó de 77.65 % a 40.74 %, y eso nos obliga a ser honestos sobre los límites del sistema."

**2. Jesús Isaías (≈1 min)**
"Aprendí que una diferencia pequeña entre modelos no significa nada si no se repite con varias semillas. Lo más difícil fue limpiar los duplicados sin perder datos útiles. Y lo relevante: el modelo más pequeño, hecho desde cero, resulta cinco veces más rápido que el de transfer learning, aunque menos exacto."

**3. Angel (≈1 min)**
"Aprendí que un modelo bueno en el conjunto de prueba puede fallar con fotos propias, y que eso se tiene que medir y reportar. Lo más difícil fue mantener igual el preprocesamiento en entrenamiento, evaluación y demo. Lo relevante: con fotos reales la exactitud bajó de 77.65 % a 40.74 %, y eso define el trabajo futuro: más datos propios y fotos de fondo vacío y manos."

**Cierre final (10 s, cualquiera de los tres):** "Gracias por su atención. El código, los datos y este video están en el repositorio del equipo."

---

## Captions (formato APA 7, para pegar en las diapositivas)

**Tabla 1** — *Composición del dataset tras la deduplicación (5,151 imágenes ID: 3,605 train, 772 val, 774 test; y 8,082 imágenes OOD)*
**Figura 1** — *Arquitectura del pipeline: split_data determinista → ImageDataGenerator bilineal → CNN clase vs. mejorada → calibración de τ → app_opencv.py*
**Tabla 2** — *Resultados comparativos en ID-Test (μ ± σ, 3 semillas) y latencia en CPU*
**Figura 2** — *Curvas de entrenamiento y matriz de confusión del modelo clase (seed 42)*
**Tabla 3** — *Evaluación ciega OOD (battery, clothes, shoes, trash) y falsa aceptación de battery como metal (43.07–62.09 % según modelo y semilla; 47.28 % en clase seed 42)*
**Tabla 4** — *Domain shift con capturas reales (n = 18 por clase, 108 fotos; IC de Wilson 95 %): exactitud total 40.74 % (44/108) frente a 77.65 % en test ID*
**Figura 3** — *Captura del demo OpenCV (results/captura_demo_opencv.jpg)*


---

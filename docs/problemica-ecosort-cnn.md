# Problemática y Justificación Técnica: EcoSort-CNN

**Proyecto:** EcoSort-CNN — Sistema de Clasificación de Residuos Sólidos mediante Visión Artificial  
**Equipo:**

* Angel Manuel Alonso Gómez (AGAO241496)  
* Jesús Isaías Estrada Flores (EFJO240460)  
* Alan Suriel Cabrera Fabian (CFAO240006)

## 1\. Planteamiento del Problema (Contexto y Datos Duros)

La gestión de los Residuos Sólidos Urbanos (RSU) constituye uno de los principales retos ambientales y de infraestructura en México. De acuerdo con el *Diagnóstico Básico para la Gestión Integral de los Residuos* (DBGIR) de la SEMARNAT (abril de 2026; presentado oficialmente el 20 de mayo de 2026\) (SEMARNAT, 2026a), en el país se generan **139,902 toneladas diarias** de RSU, equivalentes a **1.076 kg/hab/día** (SEMARNAT, 2026a, Tabla 7, p. 31; Tabla 9, p. 34), distribuidas en **40.15 %** de residuos orgánicos, **36.26 %** de materiales susceptibles de aprovechamiento y **23.59 %** de otros desechos (Tabla 7, p. 31; Gráfica 1, p. 41).

A pesar de este potencial de recuperación, las cifras oficiales presentadas junto con el DBGIR 2026 (SEMARNAT, 2026a, 2026b) revelan una brecha crítica en la valorización: apenas el **5 %** de los residuos recibe algún tipo de tratamiento y el **72 %** no pasa por ningún proceso de valorización. Asimismo, el DBGIR 2026 reporta que la recolección diferenciada (principalmente separada en orgánicos e inorgánicos en 19 entidades) alcanza apenas 14,679 t/día, lo que equivale al **10.4 %** del total generado (y 13.5 % de lo recolectado) (SEMARNAT, 2026a, Tabla 7, p. 31; Tabla 22, p. 50), con la Ciudad de México aportando el 81.48 % de esa recolección separada (Tabla 22, p. 50). Por su parte, datos del Censo de Población y Vivienda 2020 (INEGI, 2021) evidencian una fuerte disparidad estatal en los hábitos de separación primaria en viviendas (desde **90.8 %** en la Ciudad de México hasta **30.9 %** en Nuevo León), sin que dicho indicador mida la precisión con la que la población identifica cada material.

> **Nota de verificación (6-dic-2026):** la fracción susceptible de aprovechamiento es **36.26 %** (Tabla 7, p. 31; Gráfica 1, p. 41). El valor 31.56 % que aparece en algunas notas de prensa y en versiones previas del `README.md` **no** corresponde a esa fracción: en el DBGIR 2026 solo aparece como el porcentaje de municipios de tamaño mediano (Tabla 8, p. 33). Las páginas citadas son las impresas en el pie de página del documento.

### Hipótesis del Proyecto: Calidad de Separación en el Punto de Origen (*Wishcycling*)

Si bien la brecha nacional responde en parte a limitaciones de infraestructura y cobertura de tratamiento (SEMARNAT, 2026b), **la hipótesis que aborda este proyecto** se enfoca en un cuello de botella operativo específico en el punto de generación (hogares, escuelas y oficinas): **el error humano de identificación de materiales** o *wishcycling* (depositar objetos en contenedores de reciclaje sin certeza de su categoría):

* **Contaminación cruzada:** Cuando residuos orgánicos (biological) o con humedad se depositan junto con materiales celulósicos secos (paper, cardboard), los lixiviados deterioran las fibras, reduciendo el rendimiento del lote o provocando su rechazo según las políticas de calidad de la planta de acopio.  
* **Riesgos y costos de triaje:** La mezcla de materiales valorizables con objetos cortantes (vidrio roto, bordes metálicos) o residuos de manejo especial incrementa los costos operativos de clasificación secundaria y expone indirectamente al personal de acopio a riesgos sanitarios y de seguridad.

## 2\. Propuesta de Solución y Alcance Técnico

**EcoSort-CNN** es un prototipo académico de asistencia visual basado en **Redes Neuronales Convolucionales (CNN)** diseñadas y entrenadas desde cero en Python y Keras. Su propósito es identificar el tipo de residuo sólido a partir de una imagen capturada mediante cámara convencional (OpenCV) para orientar al usuario **antes** de depositar el objeto en un contenedor.

* **Enfoque de bajo costo y protocolo de latencia:** A diferencia de sistemas industriales basados en espectrometría infrarroja o robótica de triaje en banda, el uso de visión artificial con cámaras estándar permite evaluar la viabilidad de asistentes de clasificación en estaciones domésticas o institucionales. Para reflejar un entorno realista de bajo costo sin depender de aceleración dedicada, la latencia se evaluará extremo a extremo (captura OpenCV \+ preprocesamiento \+ inferencia) con batch\_size \= 1 tras calentamiento previo (*warm-up*) sobre **CPU (AMD Ryzen 5\)**, fijando una meta de mediana **\$\< 200\\text{ ms}\$ por cuadro** (\$\>5\\text{ FPS}\$) y reportando mediana y percentil 95 (\$p\_{95}\$).  
* **Arquitecturas evaluadas y referencia comparativa:** En estricto cumplimiento con los objetivos pedagógicos de la asignatura, se diseñan y entrenan desde cero dos arquitecturas propias en Keras: **clase** (modelo secuencial base visto en sesiones de curso adaptado a 6 salidas) y **mejorada** (arquitectura profunda de 4 bloques con doble convolución por bloque y regularización mediante Dropout). Adicionalmente, bajo exactamente los mismos splits, aumento de datos, presupuesto de épocas y **\$\\ge 3\$ semillas aleatorias** (reportando media \$\\pm\$ desviación estándar y calibrando \$\\tau\$ por modelo), se entrenará un modelo de referencia mediante aprendizaje por transferencia (*Transfer Learning*, MobileNetV2) para cuantificar de manera objetiva la brecha de desempeño frente al entrenamiento desde cero.

## 2\.1 Objetivo General e Impacto Esperado

* **Objetivo general:** Desarrollar y evaluar un sistema de visión artificial basado en CNN entrenadas desde cero que clasifique imágenes de residuos sólidos urbanos en seis categorías (`biological`, `cardboard`, `glass`, `metal`, `paper`, `plastic`), para apoyar la separación preliminar en origen entre residuos orgánicos y reciclables mediante perfiles configurables y detección de incertidumbre, reportando de manera transparente su desempeño, latencia y límites ante objetos fuera de dominio.
* **Impacto ambiental esperado:** Disminuir la contaminación cruzada de materiales reciclables con residuos orgánicos en puntos de acopio domésticos y escolares, y alertar sobre residuos peligrosos (como pilas) que requieren acopio especializado.
* **Impacto educativo esperado:** Orientar a los usuarios en tiempo real sobre el destino correcto de cada residuo conforme a los esquemas de separación en origen (`binario` y `cdmx_2026`).

### Limitaciones Explícitas del Sistema

Para mantener rigor técnico y evitar sobredimensionar las capacidades del modelo, se declaran las siguientes fronteras de alcance:

1. **Clasificación de material, no de estado sanitario:** El modelo identifica la categoría visual del objeto (p. ej., cardboard), pero **no detecta suciedad, humedad ni impregnación de grasa** (como una caja de pizza contaminada). Actúa exclusivamente sobre el error de identificación de material por parte del usuario.  
2. **Granularidad de polímeros y reciclables cotidianos excluidos:** La clase plastic agrupa envases cotidianos sin distinguir resinas específicas (PET, HDPE, PP, películas flexibles o poliestireno expandido). Asimismo, fracciones reciclables presentes en el flujo urbano nacional como **envases multicapa (Tetra Pak)** (\~1.88 % de RSU; SEMARNAT, 2026a, Tabla 14, p. 40), **fibras sintéticas/textiles** (\~1.43 %) y **poliestireno expandido** (\~0.94 %) quedan fuera de las 6 categorías entrenadas, por lo que serán derivadas a "desconocido" para revisión manual.  
3. **Condiciones de captura (*Domain Shift*):** El dataset base consiste en imágenes curadas obtenidas mediante recopilación web; su generalización ante iluminación variable, fondos complejos y oclusiones parciales se evaluará de forma exploratoria mediante un conjunto de prueba propio capturado con cámara externa de al menos **\$N \\ge 140\$ fotografías** (20 por cada una de las 6 clases \= 120 muestras ID, más \$\\ge 20\$ muestras OOD propias compuestas por fondo vacío, manos y objetos fuera de catálogo), totalmente aisladas de entrenamiento y calibración, reportando intervalos de confianza de Wilson al 95 %.

## 3\. Selección de Categorías, Cobertura Real y Mapeo Operativo

A partir del conjunto de datos [*Garbage Classification (12 classes)*](https://www.kaggle.com/datasets/mostafaabla/garbage-classification/data) (Mohamed, 2021) (15,515 imágenes listadas en metadatos; se reportará el conteo exacto tras descarga y limpieza local), se seleccionaron **6 categorías principales** representativas de la separación primaria urbana.

### Cobertura del Modelo frente a la Composición Nacional de RSU

Al contrastar las 6 clases seleccionadas contra la composición nacional de subproductos del DBGIR 2026 (SEMARNAT, 2026a, Tabla 14, p. 40), el modelo cubre aproximadamente el **58.4 % del peso total de los RSU** (o **66.7 %** si se incluyen residuos de jardinería dentro de biological) y cerca del **80.5 % de los materiales susceptibles de aprovechamiento** (29.2 de 36.26 puntos porcentuales):

| Clase en EcoSort-CNN | Subproductos Equivalentes en DBGIR 2026 (SEMARNAT, 2026a, Tabla 14, p. 40) | % del Peso Total RSU | Justificación Técnica y Ambiental |
| :---- | :---- | :---: | :---- |
| **biological** | Residuos alimenticios (29.19 %) \[+ jardinería 8.34 %\] | 29.19 % (37.53 %) | Fracción individual más grande de los RSU (40.15 % orgánicos totales (SEMARNAT, 2026a)). Su separación evita la contaminación de materiales secos. |
| **plastic** | Plástico rígido y de película | 7.69 % | Fracción de alta persistencia ambiental con alta demanda en centros de acopio. |
| **cardboard** | Cartón | 6.70 % | Material celulósico de alto volumen y rápida reincorporación industrial cuando se acopia seco. |
| **glass** | Vidrio transparente (3.97 %) \+ vidrio de color (1.72 %) | 5.69 % | La norma NADF-024 (SEDEMA, s. f.-b) contempla el vidrio como categoría única en separación secundaria; el vidrio transparente representa \~70 % del flujo real. |
| **paper** | Papel | 5.36 % | Requiere aislamiento estricto de humedad y materia orgánica para conservar su fibra. |
| **metal** | Lata (1.65 %) \+ ferroso (1.52 %) \+ no ferroso (0.62 %) | 3.80 % | Material de alto valor comercial con capacidad de reprocesamiento continuo sin pérdida de propiedades. |
| **Total Cubierto** | **6 categorías entrenadas** | **\~58.4 % (\~66.7 %)** | **Cubre \~80.5 % de los materiales aprovechables (29.2 / 36.26 %)**; el \~7.1 % restante corresponde a Tetra Pak, unicel, hule y fibras (SEMARNAT, 2026a). |

### Estrategia de Deduplicación y Submuestreo Estratificado

1. **Deduplicación global previa al particionamiento (12 clases juntas):** Antes de dividir en train, val y test, se calcula un *hash* perceptual (**dHash de 64 bits**) sobre **las 12 clases en conjunto** para detectar duplicados exactos o casi idénticos (distancia de Hamming \$\\le 4\$, validando visualmente una muestra de pares en rangos \$\\le 4\$ y \$5\\text{–}10\$). Los duplicados intra-clase se eliminan conservando una copia, mientras que **cualquier duplicado inter-clase se elimina de ambas categorías** para evitar fuga de datos entre entrenamiento y prueba OOD, reportando ambos conteos.  
2. **Submuestreo estratificado solo en glass \+ class\_weight:** Mientras el resto de clases mantiene proporciones moderadas (paper: 1,050; biological: 985; cardboard: 891; plastic: 865; metal: 769), la fusión de vidrio suma \~2,011 imágenes (\~30.6 %). Para corregir este desbalance sin descartar **\~810 imágenes útiles** de las otras clases en un entrenamiento desde cero, se submuestrea **únicamente glass** a **\~900 imágenes** de forma estratificada por dificultad visual (**\~450 de white-glass** —por su alta confusión visual con plástico transparente y su predominio en RSU— y **\~225 de brown-glass \+ \~225 de green-glass**), compensando diferencias residuales mediante class\_weight y reportando conteos finales post-deduplicación junto con **Macro-F1**.

### Mapeo Operativo Configurable hacia la Infraestructura Real

En México coexisten distintos esquemas normativos: a nivel nacional predomina la recolección diferenciada binaria (orgánico/inorgánico) (SEMARNAT, 2026a), mientras que la Ciudad de México —que concentra **más del 80 %** de la recolección diferenciada nacional (SEMARNAT, 2026a, Tabla 22, p. 50)— opera desde enero de 2026 un esquema obligatorio de **3 fracciones** (orgánicos, inorgánicos reciclables e inorgánicos no reciclables, donde los reciclables incluyen también textiles y multicapa) (SEDEMA, s. f.-a), complementado con programas específicos de acopio de pilas (*Ponte Pilas con tu Ciudad*) (SEDEMA, s. f.-b).

Para adaptarse a cada entorno sin reentrenar el modelo, **EcoSort-CNN** traduce sus 6 salidas mediante **perfiles operativos configurables**:

| Salida del Modelo | Perfil `binario` (2 flujos) | Perfil `cdmx_2026` (Verde / Gris; Naranja fuera de alcance) (SEDEMA, s. f.-a) |
| :---- | :---- | :---- |
| biological | **Contenedor 1:** Orgánico | **Contenedor Verde:** Orgánicos |
| cardboard, paper, plastic, metal, glass | **Contenedor 2:** Inorgánico | **Contenedor Gris:** Inorgánicos Reciclables |
| "desconocido" (confianza \$\<\\tau\$) | **No reconocido — Verificar antes de depositar:** No asignar flujo automático (evita desechar reciclables no entrenados como Tetra Pak/textiles o mezclar pilas). | **No reconocido — Verificar antes de depositar:** No asignar automáticamente al contenedor Naranja ("No reciclable") (pues textiles y Tetra Pak son reciclables en CDMX (SEDEMA, s. f.-a)). |
| *Nota preventiva en interfaz* | *Si el objeto es una pila, batería o electrónico, llevarlo a un punto de acopio especial (SEDEMA, s. f.-b).* | *Si el objeto es una pila, batería o electrónico, llevarlo a un punto de acopio especial (SEDEMA, s. f.-b).* |

**Alcance del perfil `cdmx_2026`:** el esquema vigente desde el 1 de enero de 2026 usa tres contenedores: **Verde** (orgánicos), **Gris** (inorgánicos reciclables, que incluyen textiles y envases multicapa) y **Naranja** (inorgánicos no reciclables: pañales, toallas sanitarias, colillas) (SEDEMA, s. f.-a). EcoSort-CNN solo asigna flujos **Verde** y **Gris**; los objetos del flujo Naranja, los textiles (p. ej., `clothes`, clase OOD no entrenada) y los residuos peligrosos como pilas se derivan a **"desconocido"** con señalización física.

**Interpretación de la exactitud:** la exactitud operativa (94.70 %, 733/774, modelo `clase` seed 42) corresponde a la decisión binaria de destino (Orgánico vs. Inorgánico Reciclable) y es distinta de la exactitud fina de 6 clases (77.65 % en ese mismo modelo; 74.33 ± 3.23 % como media de 3 semillas); nunca deben presentarse como equivalentes.

En evaluación se reportará el **Macro-F1 a nivel de 6 clases** y el **Accuracy operativo agrupado** bajo ambos perfiles.

## 4\. Manejo de Clase "Desconocido" y Riesgos Asimétricos

Las 4 categorías restantes del dataset original —**battery** (736 imágenes), **clothes** (5,051), **shoes** (1,800) y **trash** (495), 8,082 en total tras la deduplicación— junto con las capturas propias de **fondo vacío y manos** se excluyen del entrenamiento y funcionan como banco de evaluación fuera de distribución (*Out-of-Distribution*, OOD) mediante umbralización de confianza \$\\tau\$ (UNKNOWN\_THRESHOLD) sobre la probabilidad máxima de softmax (Hendrycks & Gimpel, 2017). Se reconoce explícitamente como limitación del enfoque base que la probabilidad softmax presenta una correspondencia limitada con la incertidumbre real y puede exhibir sobreconfianza frente a entradas OOD (Hendrycks & Gimpel, 2017):

* **Calibración de \$\\tau\$ sin *Data Leakage*:** El umbral \$\\tau\$ se fija exclusivamente sobre **todas las muestras del conjunto de validación *in-distribution* (ID)** para conservar una **cobertura primaria del 95 %** sobre muestras reciclables válidas (reportando 90 % como análisis de sensibilidad). Las 4 clases excluidas y las capturas propias OOD permanecen totalmente aisladas como **prueba ciega**, reportando tanto la **cobertura (TPR) alcanzada en ID-test y en capturas reales** como la tasa de falsa aceptación OOD bajo la métrica **FPR al \$\\tau\$ calibrado (TPR \$\\approx 95%\$)**.  
* **Análisis desglosado (OOD lejano vs. cercano) y ruido de etiquetas:** Dado que clothes (\~5,325 imágenes) y shoes (\~1,977) constituyen OOD lejano respecto a las 6 clases entrenadas, mientras que battery (\~945) comparte similitud geométrica y metálica con metal (OOD cercano), se reportará la **tasa de rechazo desglosada por categoría** (incluyendo fondo vacío y manos) para evitar que clothes domine el promedio. Asimismo, se declara que trash (\~697) presenta fronteras visuales difusas con plastic o paper, por lo que su tasa de rechazo se interpreta como indicador referencial.  
* **Costos de error asimétricos (battery vs. metal):** Clasificar erróneamente una batería (battery) dentro del flujo reciclable (metal) conlleva un riesgo operativo y ambiental crítico (contaminación por metales pesados y compuestos tóxicos (SEDEMA, s. f.-b)), muy superior al de confundir paper con cardboard. Por ello, se reportará de manera explícita la **tasa de falsa aceptación de battery** como métrica prioritaria de seguridad.

## 5\. Puntos Clave para Presentación (Guía para Diapositivas — 15% Rúbrica)

* **Diapositiva 1 — Contexto Nacional e Hipótesis del Proyecto:**  
  * México genera **139,902 t/día** de RSU (40.15 % orgánicos; SEMARNAT, 2026a, p. 31), pero **72 % no pasa por valorización** y solo **5 %** recibe tratamiento (SEMARNAT, 2026b).  
  * **Hipótesis:** Además de las brechas de infraestructura, el error humano de identificación en origen (*wishcycling*) contamina lotes celulósicos y eleva los costos de triaje.  
* **Diapositiva 2 — Propuesta Técnica y Alcance de EcoSort-CNN:**  
  * Prototipo de visión artificial de bajo costo (arquitecturas propias clase y mejorada desde cero \+ referencia MobileNetV2 con 3 semillas \+ OpenCV) con meta de latencia **\$\< 200\\text{ ms}\$/cuadro** en CPU (batch=1).  
  * **Fronteras claras:** Cubre **\~80.5 % de los materiales aprovechables** en RSU (SEMARNAT, 2026a); no evalúa suciedad/humedad ni materiales excluidos (Tetra Pak, textiles, unicel).  
* **Diapositiva 3 — Selección de 6 Clases, Perfiles Reales y Seguridad OOD:**  
  * **6 clases** con deduplicación global (dHash 64-bit en 12 clases), submuestreo estratificado solo en glass (450 white, 225 brown, 225 green) y class\_weight.  
  * **Perfiles configurables** (Binario / CDMX 3 flujos) \+ **salida segura de verificación** ante "desconocido".  
  * **Evaluación OOD sin *leakage*:** \$\\tau\$ fijado al 95 % de cobertura en validación ID, métricas **FPR al \$\\tau\$ calibrado** desglosadas por clase y monitoreo crítico de falsa aceptación de battery.

## 6\. Referencias

Hendrycks, D., & Gimpel, K. (2017). *A baseline for detecting misclassified and out-of-distribution examples in neural networks*. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1610.02136

Instituto Nacional de Estadística y Geografía. (2021). *Censo de Población y Vivienda 2020, cuestionario ampliado: Viviendas particulares habitadas por condición de separación de residuos, 2020* [Tabla D1_EMPVIV02_21]. En Secretaría de Medio Ambiente y Recursos Naturales, *Compendio de estadísticas ambientales 2021*. https://apps1.semarnat.gob.mx:8443/dgeia/compendio_2021/archivos/04_empleovivienda/d1_empviv02_21.pdf

Mohamed, M. (2021). *Garbage classification (12 classes)* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/mostafaabla/garbage-classification/data

Secretaría de Medio Ambiente de la Ciudad de México. (s. f.-a). *CDMX arranca la campaña "Transforma tu ciudad, cada residuo en su lugar"*. https://www.sedema.cdmx.gob.mx/comunicacion/nota/cdmx-arranca-la-campana-transforma-tu-ciudad-cada-residuo-en-su-lugar

Secretaría de Medio Ambiente de la Ciudad de México. (s. f.-b). *Inventario de residuos sólidos de la Ciudad de México 2017*. https://www.sedema.cdmx.gob.mx/storage/app/media/IRS_2017_FINAL_BAJA.pdf

Secretaría de Medio Ambiente y Recursos Naturales. (2026a). *Diagnóstico básico para la gestión integral de los residuos* (DBGIR 2026). https://www.gob.mx/semarnat/documentos/diagnostico-basico-para-la-gestion-integral-de-los-residuos-426099

Secretaría de Medio Ambiente y Recursos Naturales. (2026b, 20 de mayo). *Semarnat presenta diagnóstico nacional para transformar gestión de residuos y avanzar hacia la economía circular* [Comunicado de prensa]. https://www.gob.mx/semarnat/prensa/semarnat-presenta-diagnostico-nacional-para-transformar-gestion-de-residuos-y-avanzar-hacia-la-economia-circular

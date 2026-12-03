# EcoSort-CNN: Sistema de Clasificación de Residuos Sólidos mediante Visión Artificial

![Python](https://img.shields.io/badge/Python-3.11.6-blue.svg) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-orange.svg) ![Keras](https://img.shields.io/badge/Keras-3.13.2-red.svg) ![OpenCV](https://img.shields.io/badge/OpenCV-4.13.0-green.svg)

**EcoSort-CNN** es un sistema de visión artificial basado en Redes Neuronales Convolucionales (CNN) diseñadas y entrenadas desde cero en Python y Keras. Su propósito es apoyar la separación primaria de residuos sólidos urbanos en **6 categorías valorizables**, incorporando detección de muestras fuera de distribución (*Out-of-Distribution*) mediante umbralización de confianza y una interfaz de inferencia visual mediante OpenCV.

---

## Equipo de Desarrollo

| Integrante | Matrícula | Rol Principal en el Proyecto |
| :--- | :--- | :--- |
| **Angel Manuel Alonso Gómez** | `AGAO241496` | Arquitectura de software, entrenamiento de modelos en GPU (NixOS / `uv`) y evaluación técnica. |
| **Jesús Isaías Estrada Flores** | `EFJO240460` | Entrenamiento, validación de portabilidad en Windows 11 (`pip`) y pruebas de inferencia. |
| **Alan Suriel Cabrera Fabian** | `CFAO240006` | Documentación técnica, análisis de problemática ambiental, pruebas de campo (*domain shift*) y presentación. |

---

## Tabla de Contenidos

1. [Problemática y Selección de Clases](#1-problem%C3%A1tica-y-selecci%C3%B3n-de-clases)
2. [Arquitectura Conceptual del Sistema](#2-arquitectura-conceptual-del-sistema)
3. [Modelos Propuestos](#3-modelos-propuestos)
4. [Mejoras Técnicas respecto al Código Base](#4-mejoras-t%C3%A9cnicas-respecto-al-c%C3%B3digo-base)
5. [Entornos de Desarrollo e Infraestructura](#5-entornos-de-desarrollo-e-infraestructura)
6. [Manejo de Clase "Desconocido"](#6-manejo-de-clase-desconocido)

---

## 1. Problemática y Selección de Clases

Una de las principales causas del bajo aprovechamiento en las plantas de reciclaje es la **contaminación cruzada** originada por una separación deficiente en origen. Cuando residuos orgánicos o líquidos entran en contacto con materiales reciclables como papel o cartón, lotes enteros pierden su valor comercial y terminan en rellenos sanitarios.

Para construir un sistema práctico y acotado al flujo estándar de reciclaje urbano, se tomó como base el dataset **[Garbage Classification (12 classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification/data)** aplicando los siguientes criterios de selección y depuración:

### Categorías Entrenadas (6 Clases)

Se priorizaron las 6 fracciones fundamentales de la separación primaria y recuperación de materiales:

1. **`biological` (Orgánico):** Residuos biodegradables cuya segregación evita la contaminación de materiales secos.
2. **`cardboard` (Cartón):** Material celulósico de alto volumen y alta tasa de recuperación.
3. **`glass` (Vidrio):** Fusión de las variantes `brown-glass`, `green-glass` y `white-glass`. En la separación doméstica el vidrio se acopia en un flujo único; agruparlo evita falsos negativos provocados por reflejos o cambios de iluminación y mantiene equilibrado el alcance del modelo dentro de los tiempos de desarrollo.
4. **`metal` (Metal):** Envases metálicos y latas de aluminio/acero de alto valor en reciclaje.
5. **`paper` (Papel):** Papel limpio y derivados que requieren aislamiento estricto de humedad y materia orgánica.
6. **`plastic` (Plástico):** Envases poliméricos de uso cotidiano.

### Categorías Reservadas para Pruebas Fuera de Distribución (`out_of_class`)

Las 4 clases restantes del dataset original (**`battery`**, **`clothes`**, **`shoes`** y **`trash`**) **no forman parte del entrenamiento**. Estas corresponden a residuos de manejo especial, textiles o rechazo general que no pertenecen al flujo convencional de reciclaje domiciliario. En este proyecto se reservan exclusivamente para la fase de evaluación con el fin de medir la capacidad del sistema de rechazar objetos ajenos bajo la etiqueta **`"desconocido"`**.

---

## 2. Arquitectura Conceptual del Sistema

El proyecto abandona el enfoque de *notebooks* monolíticos para adoptar una arquitectura modular donde un módulo central de configuración actúa como única fuente de verdad para rutas, dimensiones de entrada, factor de normalización, semilla aleatoria y umbral de decisión.

```text
ecosort-cnn/
├── README.md                 # Documentación conceptual y técnica del repositorio
├── requirements.txt          # Dependencias exactas fijadas para reproducibilidad
├── .gitignore                # Exclusión de archivos temporales y datasets pesados
├── data/
│   ├── raw/                  # Dataset original extraído
│   ├── split/                # Partición estratificada (train / val / test)
│   └── out_of_class/         # Muestras excluidas (battery, clothes, shoes, trash) para pruebas OOD
├── src/
│   ├── config.py             # Fuente única de verdad (hiperparámetros, rutas y constantes)
│   ├── split_data.py         # Validación de integridad, deduplicación por hash y división estratificada
│   ├── data.py               # Flujo de preprocesamiento y aumento de datos en entrenamiento
│   ├── models.py             # Definición de arquitecturas CNN propias
│   ├── train.py              # Ciclo de entrenamiento, callbacks y registro de historial
│   ├── evaluate.py           # Cálculo de métricas por clase, matriz de confusión y análisis de umbral
│   └── predict.py            # Lógica de inferencia y clasificación con rechazo por confianza
├── demo/
│   └── app_opencv.py         # Interfaz visual interactiva mediante captura de cámara con OpenCV
├── models/                   # Artefactos entrenados (.keras) y diccionario dinámico de clases (.json)
└── results/                  # Curvas de aprendizaje, matrices de confusión y reportes comparativos
```

### Flujo de Procesamiento (Pipeline)

1. **Ingesta y Limpieza:** Verificación de archivos corruptos, eliminación de imágenes duplicadas mediante *hashing* y balanceo por límite máximo de muestras por clase (`MAX_PER_CLASS = 750`) para evitar sesgos hacia clases mayoritarias.
2. **Partición Estratificada:** División proporcional en conjuntos de entrenamiento (`train`), validación (`val`) y prueba (`test`), manteniendo completamente aisladas las 4 categorías fuera de distribución.
3. **Entrenamiento y Regularización:** Aumento de datos geométrico realista aplicado únicamente sobre `train`, mientras que `val` y `test` conservan sus imágenes originales sin alteraciones.
4. **Evaluación y Despliegue:** Medición de desempeño mediante *Precision*, *Recall*, *F1-Score* y matriz de confusión, culminando en una demostración visual en tiempo real o por captura manual mediante OpenCV.

---

## 3. Modelos Propuestos

En estricto apego a los objetivos pedagógicos del curso, todas las arquitecturas son diseñadas y entrenadas **desde cero** utilizando exclusivamente las capas fundamentales vistas en clase (`Sequential`, `Conv2D`, `MaxPool2D`, `Flatten`, `Dropout`, `Dense` e `ImageDataGenerator`), sin recurrir a modelos preentrenados (*Transfer Learning*).

Se plantean dos arquitecturas para análisis comparativo:

1. **Modelo Base (`clase`):**
   * Adapta la arquitectura secuencial vista en clase a una salida multiclase de 6 categorías con activación `softmax`.
   * Establece la línea base (*baseline*) de rendimiento para cuantificar el impacto de las mejoras estructurales.
2. **Modelo Propuesto (`mejorada`):**
   * Arquitectura convolucional más profunda organizada en **4 bloques de extracción de características** con doble convolución por bloque (`Conv2D` + `Conv2D` + `MaxPool2D`) y crecimiento progresivo de filtros ($32 \rightarrow 64 \rightarrow 128 \rightarrow 256$).
   * Integra regularización mediante `Dropout` tanto en etapas intermedias como antes de la capa densa de clasificación para reducir el sobreajuste (*overfitting*) y mejorar la generalización ante cambios de fondo e iluminación en escenarios reales (*domain shift*).

---

## 4. Mejoras Técnicas respecto al Código Base

Durante la reingeniería del código base de clase hacia la estructura de `ecosort-cnn`, se corrigieron cinco problemas críticos de ingeniería de Machine Learning:

1. **Eliminación de *Train/Serve Skew*:** En el código original existía una discrepancia de escala entre el entrenamiento (`rescale=1./200`) y la predicción (`imagen / 255.0`). Ambos procesos ahora comparten exactamente la misma constante de normalización definida en `config.py`.
2. **Alineación de etiquetas en evaluación:** Se desactivó el barajado aleatorio (`shuffle=False`) en los flujos de validación y prueba, garantizando correspondencia exacta entre las predicciones del modelo y las etiquetas reales al construir la matriz de confusión.
3. **Mapeo dinámico de clases:** Se reemplazaron las condiciones rígidas (`if arg == 0:`) por un archivo de metadatos (`class_names.json`) generado automáticamente a partir de los índices asignados durante el entrenamiento.
4. **Optimización de inferencia en OpenCV:** Se unificó el método de redimensionamiento de imagen con el estándar utilizado en entrenamiento y se extrajo la carga del modelo fuera del ciclo de captura de cámara para evitar recargas innecesarias de pesos en cada fotograma.
5. **Aumento de datos realista y control de convergencia:** Se descartó la inversión vertical (`vertical_flip`) por generar orientaciones irreales de residuos apoyados sobre superficies, y se incorporaron mecanismos de parada temprana (`EarlyStopping`) y guardado del mejor modelo (`ModelCheckpoint`).

---

## 5. Entornos de Desarrollo e Infraestructura

El proyecto está estructurado para mantener compatibilidad multiplataforma (Linux y Windows) mediante Python `3.11.6` y un archivo `requirements.txt` con versiones fijadas:

* **Estación de Entrenamiento Principal (Linux):** Lenovo LOQ (AMD Ryzen 5, NVIDIA RTX 3060 6GB VRAM, 16GB RAM + 8GB Swap) ejecutando **NixOS** con gestión de entornos Python mediante **`uv`** y aceleración GPU activada vía entorno CUDA.
* **Estación de Entrenamiento y Validación Secundaria (Windows):** HP Victus (AMD Ryzen 5, NVIDIA RTX 4050 6GB VRAM, 16GB RAM) ejecutando **Windows 11** con gestión estándar de paquetes mediante **`pip`**.
* **Entorno de Documentación y Pruebas de Campo:** Equipo auxiliar dedicado a la redacción técnica, captura de muestras reales con cámara externa y elaboración de material audiovisual.

*(Nota: Las instrucciones detalladas de ejecución por línea de comandos se incorporarán una vez finalizada la validación de los scripts definitivos).*

---

## 6. Manejo de Clase "Desconocido"

Dado que una capa de salida `softmax` siempre distribuye probabilidades que suman $1.0$ incluso frente a objetos completamente ajenos al problema, **EcoSort-CNN** incorpora un criterio de rechazo basado en un umbral de confianza $\tau$ (`UNKNOWN_THRESHOLD`):

$$
\hat{y} = \begin{cases} \arg\max_i P(y=i \mid x), & \text{si } \max_i P(y=i \mid x) \ge \tau \\ \text{"desconocido"}, & \text{si } \max_i P(y=i \mid x) < \tau \end{cases}
$$

Este enfoque permite que el sistema opere de manera segura en entornos reales: cuando se le presenta un objeto fuera de las 6 categorías reciclables entrenadas (como baterías, textiles o calzado), la baja certeza de la red dispara la clasificación como `"desconocido"` en lugar de forzar una asignación errónea.
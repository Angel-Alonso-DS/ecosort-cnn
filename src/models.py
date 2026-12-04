# Definición de arquitecturas CNN para EcoSort-CNN.
# - build_model_clase(): CNN compacta construida exclusivamente con las capas
#   vistas en clase (Sequential, Conv2D, MaxPool2D, Flatten, Dropout, Dense).
# - build_model_mejorada(): CNN profunda de 4 bloques convolucionales con
#   regularización Dropout progresiva, construida también desde cero con
#   las mismas primitivas base del curso.
# - build_model_baseline_tl(): Referencia experimental aislada con MobileNetV2
#   para contraste empírico en la sección de Pruebas.


import tensorflow as tf
from tensorflow.keras import layers, models

from config import INPUT_SHAPE, NUM_CLASSES


def build_model_clase(
    input_shape=INPUT_SHAPE, num_classes: int = NUM_CLASSES
) -> tf.keras.Model:
    # Arquitectura base estilo clase (3 bloques Conv2D + MaxPool2D + cabeza densa).
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPool2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPool2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.MaxPool2D((2, 2)),
            layers.Flatten(),
            layers.Dropout(0.4),
            layers.Dense(128, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="cnn_clase",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_mejorada(
    input_shape=INPUT_SHAPE, num_classes: int = NUM_CLASSES
) -> tf.keras.Model:
    # Arquitectura mejorada desde cero (4 bloques convolucionales progresivos
    # 32 -> 64 -> 128 -> 256 con Dropout espacial y denso para controlar sobreajuste).

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPool2D((2, 2)),
            layers.Dropout(0.15),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPool2D((2, 2)),
            layers.Dropout(0.20),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.MaxPool2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
            layers.MaxPool2D((2, 2)),
            layers.Dropout(0.30),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.50),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="cnn_mejorada",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_baseline_tl(
    input_shape=INPUT_SHAPE, num_classes: int = NUM_CLASSES
) -> tf.keras.Model:
    # Referencia experimental aislada (Transfer Learning con MobileNetV2 congelado).
    # Se utiliza únicamente para comparar desempeño frente a las CNN propias.

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    # Re-escalar de [0, 1] (ImageDataGenerator) a [-1, 1] esperado por MobileNetV2
    inputs = layers.Input(shape=input_shape)
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="baseline_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_model_builder(model_name: str):
    builders = {
        "clase": build_model_clase,
        "mejorada": build_model_mejorada,
        "baseline_tl": build_model_baseline_tl,
    }
    if model_name not in builders:
        raise ValueError(
            f"Modelo desconocido '{model_name}'. Opciones: {list(builders.keys())}"
        )
    return builders[model_name]

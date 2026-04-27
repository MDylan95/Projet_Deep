from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten,
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.regularizers import l2
from config import IMAGE_SIZE

def construire_cancernet():
    """
    Architecture CancerNet :
    - 3 blocs CONV → BN → POOL → DROPOUT
    - 1 bloc Dense → DROPOUT
    - Sortie binaire (sigmoid)
    """

    model = Sequential(name="CancerNet")

    input_shape = (IMAGE_SIZE[0], IMAGE_SIZE[1], 3)

    # ── Bloc 1 ──────────────────────────────────────────
    model.add(Conv2D(32, (3, 3), padding="same",
                     activation="relu",
                     kernel_regularizer=l2(0.0001),
                     input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(Conv2D(32, (3, 3), padding="same",
                     activation="relu",
                     kernel_regularizer=l2(0.0001)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # ── Bloc 2 ──────────────────────────────────────────
    model.add(Conv2D(64, (3, 3), padding="same",
                     activation="relu",
                     kernel_regularizer=l2(0.0001)))
    model.add(BatchNormalization())
    model.add(Conv2D(64, (3, 3), padding="same",
                     activation="relu",
                     kernel_regularizer=l2(0.0001)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # ── Bloc 3 ──────────────────────────────────────────
    model.add(Conv2D(128, (3, 3), padding="same",
                     activation="relu",
                     kernel_regularizer=l2(0.0001)))
    model.add(BatchNormalization())
    model.add(Conv2D(128, (3, 3), padding="same",
                     activation="relu",
                     kernel_regularizer=l2(0.0001)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # ── Bloc Dense ──────────────────────────────────────
    model.add(Flatten())
    model.add(Dense(256, activation="relu",
                    kernel_regularizer=l2(0.0001)))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))

    # ── Sortie ──────────────────────────────────────────
    model.add(Dense(1, activation="sigmoid"))

    return model
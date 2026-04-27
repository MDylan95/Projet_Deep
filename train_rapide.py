import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from cancernet import construire_cancernet
from config import OUTPUT_PATH, IMAGE_SIZE, BATCH_SIZE

os.makedirs(OUTPUT_PATH, exist_ok=True)

DATASET_SPLIT_PATH = "dataset_split"
LIMITE             = 15000

train_aug = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=20,
    zoom_range=0.05,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode="nearest"
)
val_aug = ImageDataGenerator(rescale=1.0 / 255.0)

train_gen = train_aug.flow_from_directory(
    f"{DATASET_SPLIT_PATH}/train",
    class_mode="binary",
    target_size=IMAGE_SIZE,
    color_mode="rgb",
    shuffle=True,
    batch_size=BATCH_SIZE
)

val_gen = val_aug.flow_from_directory(
    f"{DATASET_SPLIT_PATH}/val",
    class_mode="binary",
    target_size=IMAGE_SIZE,
    color_mode="rgb",
    shuffle=False,
    batch_size=BATCH_SIZE
)

test_gen = val_aug.flow_from_directory(
    f"{DATASET_SPLIT_PATH}/test",
    class_mode="binary",
    target_size=IMAGE_SIZE,
    color_mode="rgb",
    shuffle=False,
    batch_size=BATCH_SIZE
)

# ── Poids des classes ────────────────────────────────────
labels        = train_gen.classes
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels
)
class_weights = dict(enumerate(class_weights))
print(f"[INFO] Poids des classes : {class_weights}")

# ── Modèle ───────────────────────────────────────────────
model = construire_cancernet()
model.compile(
    optimizer=Adam(learning_rate=3e-4),   # ← parenthèse fermée ici
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ── Callbacks ────────────────────────────────────────────
callbacks = [
    ModelCheckpoint(
        filepath=os.path.join(OUTPUT_PATH, "cancernet_best.keras"),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

# ── Entraînement ─────────────────────────────────────────
print("[INFO] Entraînement en cours (20 époques)...")

historique = model.fit(
    train_gen,
    steps_per_epoch=LIMITE // BATCH_SIZE,  # 468 steps
    validation_data=val_gen,
    validation_steps=None,   # évalue TOUT le set de validation
    epochs=20,
    class_weight=class_weights,
    callbacks=callbacks
)

model.save(os.path.join(OUTPUT_PATH, "cancernet_rapide.keras"))
print("✅ Modèle sauvegardé !")

# ── Courbes ──────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(historique.history["accuracy"],     label="Train")
ax1.plot(historique.history["val_accuracy"], label="Validation")
ax1.set_title("Accuracy")
ax1.set_xlabel("Époque")
ax1.set_ylabel("Accuracy")
ax1.legend()
ax1.grid(True)

ax2.plot(historique.history["loss"],     label="Train")
ax2.plot(historique.history["val_loss"], label="Validation")
ax2.set_title("Loss")
ax2.set_xlabel("Époque")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, "courbes_rapide.png"))
plt.show()
print("✅ Courbes sauvegardées dans output/")
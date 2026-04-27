import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)
from cancernet import construire_cancernet
from load_data import creer_generateurs
from config import EPOCHS, LEARNING_RATE, OUTPUT_PATH

# ── 1. Créer le dossier de sortie ───────────────────────
os.makedirs(OUTPUT_PATH, exist_ok=True)

# ── 2. Charger les données ───────────────────────────────
train_gen, val_gen, test_gen = creer_generateurs()

# ── 3. Gérer le déséquilibre des classes ─────────────────
# (198 738 images saines vs 78 786 cancéreuses)
labels = train_gen.classes
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels
)
class_weights = dict(enumerate(class_weights))
print(f"[INFO] Poids des classes : {class_weights}")

# ── 4. Construire le modèle ──────────────────────────────
model = construire_cancernet()

model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ── 5. Callbacks ─────────────────────────────────────────
callbacks = [

    # Sauvegarde le meilleur modèle automatiquement
    ModelCheckpoint(
        filepath=os.path.join(OUTPUT_PATH, "cancernet_best.keras"),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    # Arrête l'entraînement si ça ne s'améliore plus
    EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),

    # Réduit le taux d'apprentissage si on stagne
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    )
]

# ── 6. Lancer l'entraînement ─────────────────────────────
print("[INFO] Entraînement en cours...")

historique = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# ── 7. Sauvegarder le modèle final ───────────────────────
model.save(os.path.join(OUTPUT_PATH, "cancernet_final.keras"))
print("✅ Modèle sauvegardé !")

# ── 8. Visualiser les courbes ────────────────────────────
def tracer_courbes(historique):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Courbe Accuracy
    ax1.plot(historique.history["accuracy"],     label="Train")
    ax1.plot(historique.history["val_accuracy"], label="Validation")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True)

    # Courbe Loss
    ax2.plot(historique.history["loss"],     label="Train")
    ax2.plot(historique.history["val_loss"], label="Validation")
    ax2.set_title("Loss")
    ax2.set_xlabel("Époque")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PATH, "courbes_entrainement.png"))
    plt.show()
    print("✅ Courbes sauvegardées dans output/")

tracer_courbes(historique)
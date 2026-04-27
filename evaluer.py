import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score
)
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import IMAGE_SIZE, BATCH_SIZE, OUTPUT_PATH

DATASET_SPLIT_PATH = "dataset_split"

# ── 1. Charger le meilleur modèle ───────────────────────
print("[INFO] Chargement du modèle...")
model = load_model(os.path.join(OUTPUT_PATH, "cancernet_best.keras"))

# ── 2. Générateur de test ────────────────────────────────
test_aug = ImageDataGenerator(rescale=1.0 / 255.0)

test_gen = test_aug.flow_from_directory(
    f"{DATASET_SPLIT_PATH}/test",
    class_mode="binary",
    target_size=IMAGE_SIZE,
    color_mode="rgb",
    shuffle=False,
    batch_size=BATCH_SIZE
)

# ── 3. Prédictions ───────────────────────────────────────
print("[INFO] Calcul des prédictions...")
predictions = model.predict(test_gen, verbose=1)

# Convertir probabilités → classes (seuil 0.5)
y_pred = (predictions > 0.5).astype("int32").flatten()
y_true = test_gen.classes

# ── 4. Rapport de classification ─────────────────────────
print("\n📊 Rapport de classification :")
print(classification_report(
    y_true, y_pred,
    target_names=["Non cancéreux (0)", "Cancéreux (1)"]
))

# Score AUC
auc = roc_auc_score(y_true, predictions)
print(f"🎯 Score AUC : {auc:.4f}")

# ── 5. Matrice de confusion ──────────────────────────────
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Non cancéreux", "Cancéreux"],
    yticklabels=["Non cancéreux", "Cancéreux"]
)
plt.title("Matrice de confusion — CancerNet")
plt.ylabel("Vraie classe")
plt.xlabel("Classe prédite")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, "matrice_confusion.png"))
plt.show()
print("✅ Matrice sauvegardée dans output/matrice_confusion.png")

# ── 6. Résumé des erreurs ────────────────────────────────
TN, FP, FN, TP = cm.ravel()
print(f"\n📋 Résumé :")
print(f"  Vrais Négatifs  (TN) : {TN}  → images saines bien détectées")
print(f"  Faux Positifs   (FP) : {FP}  → saines classées cancéreuses")
print(f"  Faux Négatifs   (FN) : {FN}  → cancéreuses manquées ⚠️")
print(f"  Vrais Positifs  (TP) : {TP}  → cancers bien détectés")
print(f"\n  Sensibilité (Recall) : {TP/(TP+FN):.4f}")
print(f"  Spécificité          : {TN/(TN+FP):.4f}")
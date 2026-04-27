import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    f1_score, classification_report,
    confusion_matrix, roc_curve
)
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import IMAGE_SIZE, BATCH_SIZE, OUTPUT_PATH

DATASET_SPLIT_PATH = "dataset_split"

# ── Charger le modèle ────────────────────────────────────
print("[INFO] Chargement du modèle...")
model = load_model(os.path.join(OUTPUT_PATH, "cancernet_best.keras"))

# ── Générateur de test ───────────────────────────────────
test_aug = ImageDataGenerator(rescale=1.0 / 255.0)
test_gen = test_aug.flow_from_directory(
    f"{DATASET_SPLIT_PATH}/test",
    class_mode="binary",
    target_size=IMAGE_SIZE,
    color_mode="rgb",
    shuffle=False,
    batch_size=BATCH_SIZE
)

# ── Prédictions ──────────────────────────────────────────
print("[INFO] Calcul des prédictions (patience...)...")
predictions = model.predict(test_gen, verbose=1)
y_true = test_gen.classes

# ── Recherche du meilleur seuil ──────────────────────────
print("\n[INFO] Recherche du seuil optimal...")

seuils        = np.arange(0.05, 0.95, 0.05)
meilleur_seuil = 0.5
meilleur_f1    = 0.0
resultats      = []

for seuil in seuils:
    y_pred_tmp = (predictions > seuil).astype("int32").flatten()
    f1         = f1_score(y_true, y_pred_tmp, pos_label=1, zero_division=0)
    recall     = np.sum((y_pred_tmp == 1) & (y_true == 1)) / np.sum(y_true == 1)
    precision  = np.sum((y_pred_tmp == 1) & (y_true == 1)) / (np.sum(y_pred_tmp == 1) + 1e-6)
    resultats.append((seuil, f1, recall, precision))
    print(f"  Seuil {seuil:.2f} → F1: {f1:.4f} | Recall: {recall:.4f} | Precision: {precision:.4f}")
    if f1 > meilleur_f1:
        meilleur_f1    = f1
        meilleur_seuil = seuil

print(f"\n✅ Meilleur seuil : {meilleur_seuil:.2f} (F1 = {meilleur_f1:.4f})")

# ── Évaluation avec seuil optimal ───────────────────────
y_pred_opt = (predictions > meilleur_seuil).astype("int32").flatten()

print("\n📊 Rapport avec seuil optimisé :")
print(classification_report(
    y_true, y_pred_opt,
    target_names=["Non cancéreux (0)", "Cancéreux (1)"]
))

cm = confusion_matrix(y_true, y_pred_opt)
TN, FP, FN, TP = cm.ravel()
print(f"📋 Résumé :")
print(f"  Vrais Négatifs  (TN) : {TN}")
print(f"  Faux Positifs   (FP) : {FP}")
print(f"  Faux Négatifs   (FN) : {FN}  ⚠️")
print(f"  Vrais Positifs  (TP) : {TP}")
print(f"  Sensibilité (Recall) : {TP/(TP+FN):.4f}")
print(f"  Spécificité          : {TN/(TN+FP):.4f}")

# ── Graphique 1 : Matrice de confusion optimisée ─────────
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Non cancéreux", "Cancéreux"],
    yticklabels=["Non cancéreux", "Cancéreux"]
)
plt.title(f"Matrice optimisée — seuil = {meilleur_seuil:.2f}")
plt.ylabel("Vraie classe")
plt.xlabel("Classe prédite")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, "matrice_optimisee.png"))
plt.show()

# ── Graphique 2 : F1 / Recall / Precision vs Seuil ──────
seuils_vals    = [r[0] for r in resultats]
f1_vals        = [r[1] for r in resultats]
recall_vals    = [r[2] for r in resultats]
precision_vals = [r[3] for r in resultats]

plt.figure(figsize=(10, 5))
plt.plot(seuils_vals, f1_vals,        label="F1 Score",   linewidth=2)
plt.plot(seuils_vals, recall_vals,    label="Recall",     linewidth=2)
plt.plot(seuils_vals, precision_vals, label="Precision",  linewidth=2)
plt.axvline(x=meilleur_seuil, color="red", linestyle="--",
            label=f"Meilleur seuil ({meilleur_seuil:.2f})")
plt.title("F1 / Recall / Precision selon le seuil")
plt.xlabel("Seuil")
plt.ylabel("Score")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, "courbe_seuil.png"))
plt.show()
print("✅ Graphiques sauvegardés dans output/")
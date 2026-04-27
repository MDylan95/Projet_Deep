import os
import shutil
from config import DATASET_PATH

print("[INFO] Réorganisation du dataset...")

output_base = "dataset_split"

for split in ["train", "val", "test"]:
    for label in ["0", "1"]:
        os.makedirs(os.path.join(output_base, split, label), exist_ok=True)

# Collecter tous les chemins
all_images = []
for patient_id in os.listdir(DATASET_PATH):
    chemin_patient = os.path.join(DATASET_PATH, patient_id)
    if not os.path.isdir(chemin_patient):
        continue
    for label in ["0", "1"]:
        chemin_classe = os.path.join(chemin_patient, label)
        if not os.path.exists(chemin_classe):
            continue
        for nom_image in os.listdir(chemin_classe):
            all_images.append((os.path.join(chemin_classe, nom_image), label))

import random
random.seed(42)
random.shuffle(all_images)

total = len(all_images)
n_test  = int(total * 0.20)
n_val   = int(total * 0.10)
n_train = total - n_test - n_val

splits = (
    [("train", p, l) for p, l in all_images[:n_train]] +
    [("val",   p, l) for p, l in all_images[n_train:n_train+n_val]] +
    [("test",  p, l) for p, l in all_images[n_train+n_val:]]
)

for i, (split, src, label) in enumerate(splits):
    nom = os.path.basename(src)
    dst = os.path.join(output_base, split, label, nom)
    shutil.copy2(src, dst)
    if i % 10000 == 0:
        print(f"  → {i}/{total} images copiées...")

print("✅ Dataset réorganisé dans dataset_split/")
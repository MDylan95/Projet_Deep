import os

# Chemin vers le dataset
DATASET_PATH = "dataset/IDC_regular_ps50_idx5"  # Assurez-vous que ce chemin est correct et que le dossier existe

# Chemin vers le dossier de sortie
OUTPUT_PATH = "output"

# Paramètres des images
IMAGE_SIZE = (48, 48)  # On redimensionne légèrement pour CancerNet

# Paramètres d'entraînement
TEST_SIZE    = 0.20   # 20% pour le test
VAL_SIZE     = 0.125  # 12.5% du train pour la validation (= 10% du total)
BATCH_SIZE   = 32
EPOCHS       = 40
LEARNING_RATE = 1e-3

# Classes
CLASSES = ["Non cancéreux (0)", "Cancéreux (1)"]
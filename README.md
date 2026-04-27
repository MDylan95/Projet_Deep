# 🔬 CancerNet — Classification du Cancer du Sein

> Projet Deep Learning | KAKOU BOKA | Avril 2026

Système de classification automatique d'images histopathologiques du sein basé sur un CNN (Convolutional Neural Network) entraîné sur le dataset IDC.

---

## 📊 Résultats obtenus

| Métrique | Résultat |
|---|---|
| Accuracy globale | **87%** |
| Recall (Cancer) | **80.37%** ✅ |
| F1 Score (Cancer) | **0.77** |
| Précision (Cancer) | **74.25%** |
| Score AUC | **0.82** |
| Faux Négatifs réduits | **-80%** (15 658 → 3 085) |

---

## 📁 Structure du projet

```
CancerNet/
│
├── dataset/                    ← Dataset IDC brut (à télécharger)
├── dataset_split/              ← Dataset réorganisé par train/val/test
│   ├── train/
│   │   ├── 0/                  ← Images saines d'entraînement
│   │   └── 1/                  ← Images cancéreuses d'entraînement
│   ├── val/
│   └── test/
│
├── output/                     ← Résultats générés automatiquement
│   ├── cancernet_best.keras    ← Meilleur modèle sauvegardé
│   ├── cancernet_rapide.keras  ← Modèle final
│   ├── matrice_optimisee.png   ← Matrice de confusion
│   ├── courbe_seuil.png        ← Courbe F1/Recall/Precision
│   └── courbes_rapide.png      ← Courbes d'entraînement
│
├── config.py                   ← Paramètres globaux
├── cancernet.py                ← Architecture du modèle
├── load_data.py                ← Générateurs de données
├── reorganiser_dataset.py      ← Division du dataset (1 seule fois)
├── train_rapide.py             ← Entraînement
├── evaluer.py                  ← Évaluation complète
└── optimiser_seuil.py          ← Optimisation du seuil de décision
```

---

## ⚙️ Installation

### Prérequis

- Python 3.9+
- VS Code (recommandé)
- ~6 Go d'espace disque libre

### 1. Cloner le projet et créer l'environnement virtuel

```bash
git clone <url-du-repo>
cd CancerNet
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac
```

### 2. Installer les dépendances

```bash
pip install tensorflow keras opencv-python numpy matplotlib scikit-learn imbalanced-learn seaborn imblearn
```

### 3. Télécharger le dataset

- Aller sur [Kaggle — Breast Histopathology Images](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images)
- Télécharger et extraire dans le dossier `dataset/`
- Structure attendue : `dataset/<patient_id>/0/*.png` et `dataset/<patient_id>/1/*.png`

---

## 🚀 Utilisation

### Étape 1 — Réorganiser le dataset *(une seule fois)*

```bash
python reorganiser_dataset.py
```

Crée automatiquement `dataset_split/train`, `dataset_split/val`, `dataset_split/test`.

### Étape 2 — Entraîner le modèle

```bash
python train_rapide.py
```

Durée estimée : ~6h sur CPU (20 époques, 15 000 images/époque).

### Étape 3 — Évaluer le modèle

```bash
python evaluer.py
```

### Étape 4 — Optimiser le seuil de décision

```bash
python optimiser_seuil.py
```

---

## 🧠 Architecture CancerNet

```
Input (48×48×3)
│
├── Bloc 1 : Conv2D(32) → BN → Conv2D(32) → BN → MaxPool → Dropout(0.25)
├── Bloc 2 : Conv2D(64) → BN → Conv2D(64) → BN → MaxPool → Dropout(0.25)
├── Bloc 3 : Conv2D(128) → BN → Conv2D(128) → BN → MaxPool → Dropout(0.25)
│
├── Flatten
├── Dense(256) → BN → Dropout(0.5)
│
└── Dense(1) → Sigmoid  →  [0 = Sain | 1 = Cancéreux]
```

**~1.2 million de paramètres**

---

## 📈 Matrice de confusion finale (seuil = 0.70)

```
                   Prédit : Sain    Prédit : Cancéreux
Réel : Sain          35 412 ✅            4 380
Réel : Cancéreux      3 085 ⚠️           12 627 ✅
```

- **Vrais Positifs (TP)** : 12 627 cancers correctement détectés
- **Faux Négatifs (FN)** : 3 085 cancers manqués (réduit de 80% vs départ)

---

## 🔧 Configuration (`config.py`)

```python
DATASET_PATH   = "dataset"
OUTPUT_PATH    = "output"
IMAGE_SIZE     = (48, 48)
TEST_SIZE      = 0.20
VAL_SIZE       = 0.125
BATCH_SIZE     = 32
EPOCHS         = 40
LEARNING_RATE  = 3e-4
```

---

## 📦 Dépendances principales

| Bibliothèque | Version | Usage |
|---|---|---|
| TensorFlow/Keras | ≥ 2.11 | Modèle Deep Learning |
| OpenCV | ≥ 4.5 | Chargement des images |
| NumPy | ≥ 1.21 | Manipulation des tableaux |
| Scikit-learn | ≥ 1.0 | Métriques et split |
| Matplotlib | ≥ 3.4 | Visualisation |
| Seaborn | ≥ 0.11 | Matrice de confusion |
| imbalanced-learn | ≥ 0.9 | Gestion du déséquilibre |

---

## 🎯 Pistes d'amélioration

- [ ] Entraîner sur le dataset complet (sans limitation de `steps_per_epoch`)
- [ ] Utiliser le Transfer Learning (EfficientNetB0, ResNet50)
- [ ] Augmenter le nombre d'époques à 40-50
- [ ] Déployer via une API Flask/FastAPI
- [ ] Interface graphique pour tester de nouvelles images

---

## 📚 Références

- [Breast Histopathology Images — Kaggle](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images)
- Janowczyk A., Madabhushi A. (2016). *Deep learning for digital pathology image analysis*
- Rosebrock A. — *CancerNet: Breast Histology Cancer Classification with Deep Learning*
- [TensorFlow Documentation](https://www.tensorflow.org)
- [Scikit-learn Documentation](https://scikit-learn.org)

---

## 👤 Auteur

**KAKOU BOKA** — Projet Deep Learning, Avril 2026

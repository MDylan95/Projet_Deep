from flask import Flask, request, jsonify, render_template
import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Charger le modèle au démarrage
print("[INFO] Chargement du modèle CancerNet...")
MODEL = load_model(os.path.join("output", "cancernet_best.keras"))
SEUIL = 0.70
IMAGE_SIZE = (48, 48)
print("[INFO] Modèle prêt !")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predire", methods=["POST"])
def predire():
    if "image" not in request.files:
        return jsonify({"erreur": "Aucune image reçue"}), 400

    fichier = request.files["image"]
    contenu = fichier.read()

    # Décoder l'image
    tableau = np.frombuffer(contenu, np.uint8)
    image   = cv2.imdecode(tableau, cv2.IMREAD_COLOR)

    if image is None:
        return jsonify({"erreur": "Image invalide"}), 400

    # Prétraitement
    image = cv2.resize(image, IMAGE_SIZE)
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)  # (1, 48, 48, 3)

    # Prédiction
    probabilite = float(MODEL.predict(image, verbose=0)[0][0])
    classe      = 1 if probabilite >= SEUIL else 0
    confiance   = probabilite if classe == 1 else (1 - probabilite)

    return jsonify({
        "classe"      : classe,
        "label"       : "Cancéreux (IDC)" if classe == 1 else "Non cancéreux",
        "probabilite" : round(probabilite * 100, 2),
        "confiance"   : round(confiance * 100, 2),
        "seuil"       : SEUIL
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.model_selection import train_test_split

from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Concatenate

# =========================
# CHEMINS
# =========================
project_root = "C:/Users/revek/Documents/TP_ML_Cancer_Poumon"
data_path = os.path.join(project_root, "data", "tabular", "patients_cancer_poumon.csv")
tabular_model_path = os.path.join(project_root, "saved_models", "best_tabular_model.pkl")
save_model_path = os.path.join(project_root, "saved_models")
save_figures_path = os.path.join(project_root, "reports", "figures")

os.makedirs(save_model_path, exist_ok=True)
os.makedirs(save_figures_path, exist_ok=True)

# =========================
# CHARGEMENT DES DONNEES
# =========================
df = pd.read_csv(data_path)

print("===== APERÇU DU DATASET =====")
print(df.head())

# chemin absolu des images
df["full_image_path"] = df["image_path"].apply(
    lambda x: os.path.join(project_root, "data", "images", x)
)

# =========================
# CHARGEMENT DU MODELE TABULAIRE
# =========================
tabular_model = joblib.load(tabular_model_path)

# mêmes colonnes que celles utilisées dans train_tabular.py
tabular_columns = [
    "age",
    "sexe_masculin",
    "presence_nodule",
    "subtilite_nodule",
    "taille_nodule_px",
    "x_nodule_norm",
    "y_nodule_norm",
    "tabagisme_paquets_annee",
    "toux_chronique",
    "dyspnee",
    "douleur_thoracique",
    "perte_poids",
    "antecedent_familial"
]

X_tab = df[tabular_columns].copy()

# probabilités du modèle tabulaire
tabular_proba = tabular_model.predict_proba(X_tab)

print("\n===== EXEMPLE DE PROBABILITES TABULAIRES =====")
print(tabular_proba[:5])

# =========================
# CHARGEMENT DES IMAGES
# =========================
img_height = 224
img_width = 224

images = []

for path in df["full_image_path"]:
    img = Image.open(path).convert("L")
    img = img.resize((img_width, img_height))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=-1)
    images.append(img_array)

X_images = np.array(images, dtype=np.float32)
X_tabular_proba = np.array(tabular_proba, dtype=np.float32)
y = df["cancer_image"].values.astype(np.float32)

print("\n===== DIMENSIONS DES DONNEES =====")
print("Images :", X_images.shape)
print("Probabilités tabulaires :", X_tabular_proba.shape)
print("Cible :", y.shape)

# =========================
# SPLIT TRAIN / VAL / TEST
# =========================
indices = np.arange(len(df))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=y
)

train_idx, val_idx = train_test_split(
    train_idx,
    test_size=0.2,
    random_state=42,
    stratify=y[train_idx]
)

X_img_train = X_images[train_idx]
X_img_val = X_images[val_idx]
X_img_test = X_images[test_idx]

X_tab_train = X_tabular_proba[train_idx]
X_tab_val = X_tabular_proba[val_idx]
X_tab_test = X_tabular_proba[test_idx]

y_train = y[train_idx]
y_val = y[val_idx]
y_test = y[test_idx]

print("\n===== DIMENSIONS DES SPLITS =====")
print("Train images :", X_img_train.shape)
print("Validation images :", X_img_val.shape)
print("Test images :", X_img_test.shape)

print("Train tabular :", X_tab_train.shape)
print("Validation tabular :", X_tab_val.shape)
print("Test tabular :", X_tab_test.shape)

# =========================
# MODELE MULTIMODAL
# =========================

# Branche image
image_input = Input(shape=(img_height, img_width, 1), name="image_input")

x = Conv2D(32, (3, 3), activation="relu")(image_input)
x = MaxPooling2D((2, 2))(x)

x = Conv2D(64, (3, 3), activation="relu")(x)
x = MaxPooling2D((2, 2))(x)

x = Conv2D(128, (3, 3), activation="relu")(x)
x = MaxPooling2D((2, 2))(x)

x = Flatten()(x)
x = Dense(64, activation="relu")(x)
x = Dropout(0.3)(x)

# Branche tabulaire (probabilités du modèle 1)
tabular_input = Input(shape=(3,), name="tabular_input")

t = Dense(16, activation="relu")(tabular_input)
t = Dense(8, activation="relu")(t)

# Fusion
combined = Concatenate()([x, t])
z = Dense(64, activation="relu")(combined)
z = Dropout(0.3)(z)
output = Dense(1, activation="sigmoid")(z)

model = Model(inputs=[image_input, tabular_input], outputs=output)

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\n===== RESUME DU MODELE MULTIMODAL =====")
model.summary()

# =========================
# ENTRAINEMENT
# =========================
history = model.fit(
    [X_img_train, X_tab_train],
    y_train,
    validation_data=([X_img_val, X_tab_val], y_val),
    epochs=10,
    batch_size=16,
    verbose=1
)

# =========================
# EVALUATION
# =========================
test_loss, test_accuracy = model.evaluate(
    [X_img_test, X_tab_test],
    y_test,
    verbose=1
)

print("\n===== RESULTATS TEST =====")
print("Test Loss :", test_loss)
print("Test Accuracy :", test_accuracy)

# =========================
# COURBES D'APPRENTISSAGE
# =========================
plt.figure()
plt.plot(history.history["loss"], label="loss_train")
plt.plot(history.history["val_loss"], label="loss_validation")
plt.title("Évolution de la loss - modèle multimodal")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_figures_path, "multimodal_loss.png"))
plt.show()

plt.figure()
plt.plot(history.history["accuracy"], label="accuracy_train")
plt.plot(history.history["val_accuracy"], label="accuracy_validation")
plt.title("Évolution de l'accuracy - modèle multimodal")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_figures_path, "multimodal_accuracy.png"))
plt.show()

# =========================
# SAUVEGARDE DU MODELE
# =========================
model.save(os.path.join(save_model_path, "multimodal_model.keras"))

print("\nModèle sauvegardé dans :")
print(os.path.join(save_model_path, "multimodal_model.keras"))
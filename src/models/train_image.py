import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =========================
# CHEMINS
# =========================
data_path = "C:/Users/revek/Documents/TP_ML_Cancer_Poumon/data/tabular/patients_cancer_poumon.csv"
project_root = "C:/Users/revek/Documents/TP_ML_Cancer_Poumon"
save_model_path = "C:/Users/revek/Documents/TP_ML_Cancer_Poumon/saved_models"
save_figures_path = "C:/Users/revek/Documents/TP_ML_Cancer_Poumon/reports/figures"

os.makedirs(save_model_path, exist_ok=True)
os.makedirs(save_figures_path, exist_ok=True)

# =========================
# CHARGEMENT DES DONNEES
# =========================
df = pd.read_csv(data_path)

# chemin absolu des images
df["full_image_path"] = df["image_path"].apply(
    lambda x: os.path.join(project_root, "data", "images", x)
)

# cible en texte pour flow_from_dataframe
df["cancer_image_str"] = df["cancer_image"].astype(str)

print("===== APERÇU =====")
print(df[["patient_id", "full_image_path", "cancer_image"]].head())

print("\n===== DISTRIBUTION DE LA CIBLE =====")
print(df["cancer_image"].value_counts())

# =========================
# SPLIT TRAIN / VAL / TEST
# =========================
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["cancer_image"]
)

train_df, val_df = train_test_split(
    train_df,
    test_size=0.2,
    random_state=42,
    stratify=train_df["cancer_image"]
)

print("\n===== DIMENSIONS =====")
print("Train :", train_df.shape)
print("Validation :", val_df.shape)
print("Test :", test_df.shape)

# =========================
# GENERATEURS
# =========================
img_height = 224
img_width = 224
batch_size = 16

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col="full_image_path",
    y_col="cancer_image_str",
    target_size=(img_height, img_width),
    color_mode="grayscale",
    class_mode="binary",
    batch_size=batch_size,
    shuffle=True
)

val_generator = test_datagen.flow_from_dataframe(
    dataframe=val_df,
    x_col="full_image_path",
    y_col="cancer_image_str",
    target_size=(img_height, img_width),
    color_mode="grayscale",
    class_mode="binary",
    batch_size=batch_size,
    shuffle=False
)

test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_df,
    x_col="full_image_path",
    y_col="cancer_image_str",
    target_size=(img_height, img_width),
    color_mode="grayscale",
    class_mode="binary",
    batch_size=batch_size,
    shuffle=False
)

# =========================
# MODELE CNN
# =========================
model = models.Sequential([
    layers.Input(shape=(img_height, img_width, 1)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\n===== RESUME DU MODELE =====")
model.summary()

# =========================
# ENTRAINEMENT
# =========================
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=10
)

# =========================
# EVALUATION
# =========================
test_loss, test_accuracy = model.evaluate(test_generator)

print("\n===== RESULTATS TEST =====")
print("Test Loss :", test_loss)
print("Test Accuracy :", test_accuracy)

# =========================
# COURBES D'APPRENTISSAGE
# =========================
plt.figure()
plt.plot(history.history["loss"], label="loss_train")
plt.plot(history.history["val_loss"], label="loss_validation")
plt.title("Évolution de la loss - modèle image seul")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_figures_path, "cnn_image_loss.png"))
plt.show()

plt.figure()
plt.plot(history.history["accuracy"], label="accuracy_train")
plt.plot(history.history["val_accuracy"], label="accuracy_validation")
plt.title("Évolution de l'accuracy - modèle image seul")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_figures_path, "cnn_image_accuracy.png"))
plt.show()

# =========================
# SAUVEGARDE DU MODELE
# =========================
model.save(os.path.join(save_model_path, "image_only_cnn.h5"))

print("\nModèle sauvegardé dans :")
print(os.path.join(save_model_path, "image_only_cnn.h5"))
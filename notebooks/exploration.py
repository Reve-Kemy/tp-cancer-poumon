import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from PIL import Image

sns.set(style="whitegrid")

# =========================
# CHEMINS
# =========================
data_path = "C:/Users/revek/Documents/TP_ML_Cancer_Poumon/data/tabular/patients_cancer_poumon.csv"
save_path = "C:/Users/revek/Documents/TP_ML_Cancer_Poumon/reports/figures"

os.makedirs(save_path, exist_ok=True)

# =========================
# CHARGEMENT
# =========================
df = pd.read_csv(data_path)

# =========================
# EXPLORATION
# =========================
print("===== APERÇU =====")
print(df.head())

print("\n===== DIMENSIONS =====")
print(df.shape)

print("\n===== INFORMATIONS =====")
df.info()

print("\n===== STATISTIQUES =====")
print(df.describe())

print("\n===== VALEURS MANQUANTES =====")
print(df.isnull().sum())

print("\n===== DISTRIBUTION DES CLASSES =====")
print(df["risque_malignite"].value_counts())

# =========================
# VISUALISATIONS (3 demandées)
# =========================

# 1. Distribution cible
plt.figure()
sns.countplot(x="risque_malignite", data=df)
plt.title("Distribution du risque de malignité")
plt.tight_layout()
plt.savefig(f"{save_path}/risque_malignite.png")
plt.show()

# 2. Distribution âge
plt.figure()
sns.histplot(df["age"], kde=True)
plt.title("Distribution de l'âge")
plt.tight_layout()
plt.savefig(f"{save_path}/age_distribution.png")
plt.show()

# 3. Corrélations
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm")
plt.title("Matrice de corrélation")
plt.tight_layout()
plt.savefig(f"{save_path}/correlation_matrix.png")
plt.show()

# =========================
# AFFICHAGE DES IMAGES
# =========================
base_image_path = "C:/Users/revek/Documents/TP_ML_Cancer_Poumon/data/images/jsrt_subset"

classes = ["sain", "benin", "malin"]

plt.figure(figsize=(10,4))

for i, classe in enumerate(classes):
    classe_path = os.path.join(base_image_path, classe)
    image_name = os.listdir(classe_path)[0]
    image_path = os.path.join(classe_path, image_name)

    img = Image.open(image_path)

    plt.subplot(1, 3, i+1)
    plt.imshow(img, cmap="gray")
    plt.title(classe)
    plt.axis("off")

plt.tight_layout()
plt.savefig(f"{save_path}/images_exemples.png")
plt.show()
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, classification_report

# =========================
# CHEMINS
# =========================
data_path = "C:/Users/revek/Documents/TP_ML_Cancer_Poumon/data/tabular/patients_cancer_poumon.csv"
save_path = "C:/Users/revek/Documents/TP_ML_Cancer_Poumon/saved_models"

os.makedirs(save_path, exist_ok=True)

# =========================
# CHARGEMENT DES DONNEES
# =========================
df = pd.read_csv(data_path)

# =========================
# NETTOYAGE
# =========================
# Suppression des colonnes inutiles ou à risque de fuite d'information
df = df.drop(columns=[
    "patient_id",
    "classe_jsrt_source",
    "diagnostic_source",
    "image_path",
    "cancer_image",
    "spo2"
])

# =========================
# ANALYSE DE CORRELATION
# =========================
print("===== CORRELATION AVEC LA CIBLE =====")
print(df.corr(numeric_only=True)["risque_malignite"].sort_values(ascending=False))

# =========================
# VARIABLES
# =========================
X = df.drop("risque_malignite", axis=1)
y = df["risque_malignite"]

print("\n===== APERÇU DES VARIABLES D'ENTRÉE =====")
print(X.head())

print("\n===== DISTRIBUTION DE LA CIBLE =====")
print(y.value_counts())

# =========================
# TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n===== DIMENSIONS =====")
print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)
print("y_train :", y_train.shape)
print("y_test  :", y_test.shape)

# =========================
# MODELES
# =========================
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42))
    ]),
    "Random Forest": Pipeline([
        ("model", RandomForestClassifier(random_state=42))
    ]),
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier())
    ]),
    "Gradient Boosting": Pipeline([
        ("model", GradientBoostingClassifier(random_state=42))
    ])
}

# =========================
# ENTRAINEMENT + EVALUATION
# =========================
best_model = None
best_model_name = None
best_accuracy = 0

for name, pipeline in models.items():
    print("\n" + "=" * 40)
    print("Modèle :", name)
    print("=" * 40)

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    print("Accuracy :", acc)
    print("\nClassification Report :")
    print(classification_report(y_test, y_pred))

    y_proba = pipeline.predict_proba(X_test)
    print("Exemple de probabilités (3 premières lignes) :")
    print(y_proba[:3])

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = pipeline
        best_model_name = name

# =========================
# SAUVEGARDE DU MEILLEUR MODELE
# =========================
print("\n" + "=" * 40)
print("MEILLEUR MODELE :", best_model_name)
print("MEILLEURE ACCURACY :", best_accuracy)
print("=" * 40)

joblib.dump(best_model, os.path.join(save_path, "best_tabular_model.pkl"))

print("\nModèle sauvegardé dans :")
print(os.path.join(save_path, "best_tabular_model.pkl"))
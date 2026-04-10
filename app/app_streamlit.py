import os
import streamlit as st
import numpy as np
import joblib

# =========================
# CONFIG PAGE
# =========================
st.set_page_config(page_title="Cancer Pulmonaire", layout="centered")

st.title("🩺 Prédiction Cancer Pulmonaire")
st.write("Entrez les données du patient pour obtenir une prédiction")

# =========================
# CHEMINS
# =========================
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(project_root, "saved_models", "best_tabular_model.pkl")

# =========================
# CHARGEMENT MODELE
# =========================
@st.cache_resource
def load_model():
    return joblib.load(model_path)

try:
    model = load_model()
except Exception as e:
    st.error(f"Erreur lors du chargement du modèle : {e}")
    st.stop()

# =========================
# FORMULAIRE
# =========================
age = st.slider("Âge", 20, 90, 60)
sexe = st.selectbox("Sexe (1 = Homme, 0 = Femme)", [0, 1])

presence_nodule = st.selectbox("Présence de nodule", [0, 1])
subtilite = st.slider("Subtilité du nodule", 1, 5, 3)
taille = st.slider("Taille du nodule", 0, 1, 1)

x_norm = st.slider("Position X normalisée", 0.0, 1.0, 0.5)
y_norm = st.slider("Position Y normalisée", 0.0, 1.0, 0.5)

tabac = st.slider("Tabagisme (paquets/année)", 0.0, 50.0, 10.0)

toux = st.selectbox("Toux chronique", [0, 1])
dyspnee = st.selectbox("Dyspnée", [0, 1])
douleur = st.selectbox("Douleur thoracique", [0, 1])
perte_poids = st.selectbox("Perte de poids", [0, 1])

antecedent = st.selectbox("Antécédent familial", [0, 1])

# =========================
# PREDICTION
# =========================
if st.button("🔍 Prédire"):
    X = np.array([[
        age,
        sexe,
        presence_nodule,
        subtilite,
        taille,
        x_norm,
        y_norm,
        tabac,
        toux,
        dyspnee,
        douleur,
        perte_poids,
        antecedent
    ]])

    try:
        proba = model.predict_proba(X)[0]
        prediction = model.predict(X)[0]

        st.subheader("Résultat")

        if prediction == 0:
            st.success("🟢 Risque faible")
        elif prediction == 1:
            st.warning("🟡 Risque modéré")
        else:
            st.error("🔴 Risque élevé")

        st.write("Probabilités :")
        st.write({
            "Classe 0": float(proba[0]),
            "Classe 1": float(proba[1]),
            "Classe 2": float(proba[2])
        })

    except Exception as e:
        st.error(f"Erreur pendant la prédiction : {e}")
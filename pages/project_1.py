import streamlit as st
from streamlit_drawable_canvas import st_canvas
import numpy as np
from tensorflow.keras.models import load_model
import cv2
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import get_model_path
from ui import configure_page, page_footer

configure_page("Reconnaissance de chiffres", "🔢")
st.title("Reconnaissance de chiffres manuscrits")
st.markdown(
    "Dessinez un seul chiffre de **0 à 9**. Le modèle transforme votre tracé "
    "en image 28 × 28 avant de calculer sa prédiction."
)

# Chargement du modèle avec gestion d'erreurs améliorée
@st.cache_resource
def load_keras_model():
    try:
        model_path = get_model_path('project_1.keras')
        if not model_path.exists():
            st.warning(f"Modèle MNIST introuvable : `{model_path.name}`")
            st.info("Assurez-vous que le fichier 'project_1.keras' est dans le dossier 'models'")
            return None

        model = load_model(str(model_path))
        return model
    except Exception as e:
        st.error(f"❌ Erreur lors du chargement du modèle : {str(e)}")
        return None

model = load_keras_model()

# Prétraitement de l'image
def preprocess_image(image_array):
    """Preprocess the drawn image for MNIST model."""
    try:
        # Convertir l'image en niveaux de gris
        gray_image = cv2.cvtColor(image_array, cv2.COLOR_RGBA2GRAY)

        # Binarisation de l'image
        _, binary_image = cv2.threshold(gray_image, 128, 255, cv2.THRESH_BINARY_INV)

        # Trouver les contours
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            # Trouver le plus grand contour (supposé être le chiffre)
            max_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(max_contour)

            # Extraire le chiffre
            digit = binary_image[y:y+h, x:x+w]

            # Ajouter une bordure pour centrer le chiffre
            aspect_ratio = h / w
            if aspect_ratio > 1:
                # Plus haut que large
                new_w = int(h * 1.2)
                new_h = new_w
            else:
                # Plus large que haut
                new_h = int(w * 1.2)
                new_w = new_h

            side = max(new_w, new_h)
            top = (side - h) // 2
            bottom = side - h - top
            left = (side - w) // 2
            right = side - w - left

            padded_digit = cv2.copyMakeBorder(digit, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

            # Redimensionner l'image à 28x28 pixels
            resized_image = cv2.resize(padded_digit, (28, 28), interpolation=cv2.INTER_AREA)
        else:
            return None

        # Normaliser les valeurs des pixels
        normalized_image = resized_image.astype('float32') / 255.0

        # Ajouter les dimensions pour correspondre à l'entrée du modèle
        return normalized_image.reshape(1, 28, 28, 1)
    except Exception as e:
        st.error(f"❌ Erreur lors du prétraitement: {str(e)}")
        return None

# Prédiction
def predict_digit(image_tensor):
    """Predict the digit from the image tensor."""
    if model is not None and image_tensor is not None:
        try:
            predictions = model.predict(image_tensor, verbose=0)
            predicted_digit = np.argmax(predictions[0])
            confidence = np.max(predictions[0])
            return predicted_digit, confidence, predictions[0]
        except Exception as e:
            st.error(f"❌ Erreur lors de la prédiction: {str(e)}")
            return None, None, None
    return None, None, None

# Interface utilisateur
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🎨 Zone de dessin")
    st.caption("Gardez le chiffre au centre et tracez-le sans lever le pinceau si possible.")
    if "canvas_version" not in st.session_state:
        st.session_state.canvas_version = 0
    stroke_width = st.slider("Épaisseur du trait", 5, 20, 10)
    if st.button("Effacer le dessin", use_container_width=True):
        st.session_state.canvas_version += 1

    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=stroke_width,
        stroke_color="#000000",
        background_color="#FFFFFF",
        height=300,
        width=300,
        drawing_mode="freedraw",
        key=f"mnist_canvas_{st.session_state.canvas_version}",
    )

image_tensor = (
    preprocess_image(canvas_result.image_data)
    if canvas_result.image_data is not None
    else None
)
all_predictions = None

with col2:
    st.subheader("📊 Résultat")

    if image_tensor is not None:
        predicted_digit, confidence, all_predictions = predict_digit(image_tensor)

        if predicted_digit is not None:
            st.metric("Prédiction", str(predicted_digit), f"{confidence:.1%} de confiance")
            st.progress(float(np.clip(confidence, 0, 1)))
            if confidence < 0.5:
                st.info("Confiance limitée : essayez un tracé plus grand et plus net.")
            st.caption("Autres hypothèses")
            top_digits = np.argsort(all_predictions)[-3:][::-1]
            hypothesis_columns = st.columns(3)
            for column, digit in zip(hypothesis_columns, top_digits):
                column.metric(str(digit), f"{all_predictions[digit]:.1%}")
        else:
            st.info("Le modèle n'est pas disponible pour le moment.")
    elif canvas_result.image_data is None:
        st.info("Tracez un chiffre dans la zone à gauche pour commencer.")
    else:
        st.info("Aucun tracé détecté. Dessinez un chiffre, puis réessayez.")

with st.expander("Comment le dessin est-il traité ?"):
    st.write(
        "Le tracé est converti en niveaux de gris, isolé de son arrière-plan, "
        "centré puis redimensionné au format 28 × 28 attendu par MNIST."
    )
    if image_tensor is not None:
        st.subheader("Aperçu de l'image donnée au modèle")
        col1, col2 = st.columns(2)
        with col1:
            st.image(canvas_result.image_data, caption="Image originale", width=200)
        with col2:
            st.image(image_tensor.reshape(28, 28), caption="Image normalisée", width=200)

page_footer()
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import numpy as np
from tensorflow.keras.models import load_model
import cv2
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import get_model_path, model_exists

st.set_page_config(page_title="MNIST - Reconnaissance de Chiffres", layout="wide")
st.title("🔢 Reconnaissance de chiffres manuscrits")
st.write("Dessinez un chiffre dans la zone ci-dessous et l'IA essaiera de le reconnaître!")

# Chargement du modèle avec gestion d'erreurs améliorée
@st.cache_resource
def load_keras_model():
    try:
        model_path = get_model_path('project_1.keras')
        if not model_path.exists():
            st.error(f"❌ Modèle non trouvé: {model_path}")
            st.info("Assurez-vous que le fichier 'project_1.keras' est dans le dossier 'models'")
            return None

        model = load_model(str(model_path))
        st.success("✓ Modèle chargé avec succès!")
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
            # Si aucun contour n'est trouvé, retourner une image vide
            resized_image = np.zeros((28, 28), dtype=np.uint8)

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
    st.write("Dessinez un chiffre (0-9) dans la zone ci-dessous.")

    # Paramètres du canvas
    stroke_width = st.slider("Épaisseur du pinceau", 5, 20, 10)
    stroke_color = "#000000"

    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=stroke_width,
        stroke_color=stroke_color,
        background_color="#FFFFFF",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )

with col2:
    st.subheader("📊 Résultat")

    if canvas_result.image_data is not None:
        image_tensor = preprocess_image(canvas_result.image_data)
        predicted_digit, confidence, all_predictions = predict_digit(image_tensor)

        if predicted_digit is not None:
            if confidence < 0.2:
                st.warning("⚠️ Confiance très faible. Veuillez dessiner plus clairement.")
            else:
                st.success(f'✓ Chiffre prédit : **{predicted_digit}**', icon="✅")
                st.metric("Confiance", f"{confidence:.2%}")

                if confidence < 0.7:
                    st.info("💡 Conseil: La confiance est modérée. Essayez de dessiner plus clairement.")
        else:
            st.info("En attente de prédiction...")
    else:
        st.info("👆 Dessinez un chiffre pour commencer!")

# Affichage de l'image prétraitée
st.markdown("---")
st.subheader("🔍 Visualisation du prétraitement")

if canvas_result.image_data is not None:
    preprocessed = preprocess_image(canvas_result.image_data)
    if preprocessed is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.image(canvas_result.image_data, caption="Image originale", width=200)
        with col2:
            st.image(preprocessed.reshape(28, 28), caption="Image normalisée (28x28)", width=200)

        # Show confidence for all digits
        if 'all_predictions' in locals() and all_predictions is not None:
            st.markdown("**Confiance pour chaque chiffre:**")
            cols = st.columns(5)
            for i in range(10):
                col_idx = i % 5
                with cols[col_idx]:
                    st.metric(f"Chiffre {i}", f"{all_predictions[i]:.2%}")
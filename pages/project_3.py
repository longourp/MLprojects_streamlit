import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from mediapipe import solutions
from tensorflow import keras

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_model_path
from ui import configure_page, page_footer


configure_page("Expressions faciales", "🙂")
st.title("Comparer deux expressions")
st.markdown(
    "Fournissez une photo neutre et une photo expressive prises dans des "
    "conditions similaires. Le modèle compare le déplacement des repères "
    "faciaux ; il s'agit d'une démonstration expérimentale, pas d'un diagnostic."
)

EXPRESSION_LABELS = {
    0: ("Joie", "🙂"),
    1: ("Peur", "😨"),
    2: ("Surprise", "😮"),
    3: ("Colère", "😠"),
    4: ("Dégoût", "🤢"),
    5: ("Tristesse", "😢"),
}


@st.cache_resource
def load_keras_model():
    model_path = get_model_path("face_expression_detection.h5")
    if not model_path.is_file():
        return None
    model = keras.models.load_model(str(model_path), compile=False)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_face_mesh():
    return solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    )


@st.cache_data
def extract_contours_landmarks(landmarks):
    contour_indices = np.unique(
        np.array(list(solutions.face_mesh.FACEMESH_CONTOURS)).flatten()
    )
    contour_indices = contour_indices[contour_indices < len(landmarks)]
    return landmarks[contour_indices]


def process_image(image, face_mesh):
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)
    if not results.multi_face_landmarks:
        return None, None

    landmarks = np.array(
        [
            (landmark.x, landmark.y, landmark.z)
            for landmark in results.multi_face_landmarks[0].landmark
        ],
        dtype=np.float32,
    )
    annotated_image = rgb_image.copy()
    height, width = rgb_image.shape[:2]
    points = np.round(landmarks[:, :2] * (width, height)).astype(int)
    for x, y in points:
        cv2.circle(annotated_image, (x, y), 2, (0, 180, 90), -1)
    return landmarks, annotated_image


def predict_expression(model, neutral_landmarks, expression_landmarks):
    movements = extract_contours_landmarks(expression_landmarks - neutral_landmarks)
    result = model.predict((movements * 1000).reshape(1, -1), verbose=0)
    predicted_class = int(np.argmax(result[0]))
    return predicted_class, float(result[0][predicted_class])


def plot_vector_visualization(vectors):
    vectors = vectors[:, :2]
    sample_count = min(len(vectors), max(1, int(len(vectors) * 0.7)))
    sampled = vectors[np.random.default_rng(42).choice(len(vectors), sample_count, replace=False)]

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.quiver(
        np.zeros(sample_count),
        np.zeros(sample_count),
        sampled[:, 0],
        sampled[:, 1],
        angles="xy",
        scale_units="xy",
        scale=1,
        color="#2563eb",
        alpha=0.55,
    )
    limit = max(float(np.max(np.abs(sampled))), 1e-3) * 1.15
    axis.set(xlim=(-limit, limit), ylim=(-limit, limit))
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_title("Déplacement des repères faciaux")
    axis.set_xlabel("Horizontal")
    axis.set_ylabel("Vertical")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    return figure


def main(model, face_mesh):
    source = st.radio(
        "Source des photos",
        ("Caméra", "Téléverser des photos"),
        horizontal=True,
    )
    neutral_column, expression_column = st.columns(2)
    with neutral_column:
        neutral_photo = (
            st.camera_input("Expression neutre", key="neutral_camera")
            if source == "Caméra"
            else st.file_uploader(
                "Photo neutre",
                type=["jpg", "jpeg", "png"],
                key="neutral_upload",
            )
        )
    with expression_column:
        expression_photo = (
            st.camera_input("Expression émotionnelle", key="expression_camera")
            if source == "Caméra"
            else st.file_uploader(
                "Photo expressive",
                type=["jpg", "jpeg", "png"],
                key="expression_upload",
            )
        )

    if neutral_photo is None or expression_photo is None:
        st.info("Ajoutez les deux photos pour lancer la comparaison.")
        return

    neutral_image = cv2.imdecode(
        np.frombuffer(neutral_photo.getvalue(), np.uint8),
        cv2.IMREAD_COLOR,
    )
    expression_image = cv2.imdecode(
        np.frombuffer(expression_photo.getvalue(), np.uint8),
        cv2.IMREAD_COLOR,
    )
    if neutral_image is None or expression_image is None:
        st.error("Une photo n'a pas pu être lue. Utilisez un fichier JPG ou PNG valide.")
        return

    try:
        with st.spinner("Analyse des repères faciaux…"):
            neutral_landmarks, neutral_preview = process_image(neutral_image, face_mesh)
            expression_landmarks, expression_preview = process_image(
                expression_image,
                face_mesh,
            )
    except Exception as error:
        st.error(f"L'analyse des photos a échoué : {error}")
        return

    if neutral_landmarks is None or expression_landmarks is None:
        st.warning(
            "Aucun visage détecté dans l'une des photos. Essayez un visage de face, "
            "bien éclairé et entièrement visible."
        )
        return

    st.subheader("Repères détectés")
    previews = st.columns(2)
    previews[0].image(neutral_preview, caption="Expression neutre", use_column_width=True)
    previews[1].image(
        expression_preview,
        caption="Expression émotionnelle",
        use_column_width=True,
    )

    try:
        predicted_class, confidence = predict_expression(
            model,
            neutral_landmarks,
            expression_landmarks,
        )
    except Exception as error:
        st.error(f"La prédiction a échoué : {error}")
        return

    if predicted_class not in EXPRESSION_LABELS:
        st.error("Le modèle a retourné une classe inconnue.")
        return

    label, emoji = EXPRESSION_LABELS[predicted_class]
    result_column, confidence_column = st.columns(2)
    result_column.metric("Expression estimée", f"{label} {emoji}")
    confidence_column.metric("Confiance du modèle", f"{confidence:.1%}")
    st.progress(float(np.clip(confidence, 0, 1)))
    if confidence < 0.4:
        st.info("La confiance est faible ; interprétez cette estimation avec prudence.")

    with st.expander("Voir comment les repères ont bougé"):
        movement_vectors = extract_contours_landmarks(
            expression_landmarks - neutral_landmarks
        )
        figure = plot_vector_visualization(movement_vectors)
        st.pyplot(figure, use_container_width=True)
        plt.close(figure)
        st.caption(
            "Chaque flèche représente le déplacement d'un repère entre les deux photos. "
            "Les changements de pose et d'éclairage peuvent influencer le résultat."
        )


try:
    emotion_model = load_keras_model()
    if emotion_model is None:
        face_mesh = None
    else:
        if "face_mesh" not in st.session_state:
            st.session_state.face_mesh = load_face_mesh()
        face_mesh = st.session_state.face_mesh
except Exception as error:
    emotion_model = None
    face_mesh = None
    st.error(f"Impossible d'initialiser la détection faciale : {error}")

if emotion_model is None:
    st.warning(
        "Le modèle `face_expression_detection.h5` est absent du dossier `models`. "
        "La page reste consultable, mais la prédiction est désactivée."
    )
elif face_mesh is None:
    st.warning("MediaPipe n'a pas pu démarrer ; vérifiez l'installation des dépendances.")
else:
    main(emotion_model, face_mesh)

with st.expander("À propos du modèle et de ses limites"):
    st.write(
        "Ce modèle éducatif a été développé pendant une semaine Challenge à "
        "l'IMT Nord Europe. Il est sensible à la pose, à l'éclairage et aux "
        "données d'entraînement ; ses prédictions ne doivent pas être interprétées "
        "comme une mesure fiable de l'état émotionnel d'une personne."
    )

page_footer()

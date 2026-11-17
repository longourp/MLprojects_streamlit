import streamlit as st
from PIL import Image
from ultralytics import YOLO
import hashlib
import numpy as np
import cv2
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import get_image_path, get_model_path
from ui import configure_page, page_footer

configure_page("Détection d'objets", "🎯")

def main():
    st.title("Détecter des objets dans une image")
    st.markdown(
        "Choisissez une image, ajustez le seuil de confiance, puis lancez "
        "l'analyse. Les images téléversées restent dans cette session."
    )

    # Ajout d'une explication technique concise sur YOLO
    with st.expander("📚 À propos de YOLO"):
        st.markdown("""
### YOLO : Un bond en avant pour la vision par ordinateur

YOLO (*You Only Look Once*), introduit en 2015. Contrairement aux anciennes méthodes comme R-CNN (Region Based Convolutional Neural Networks), qui analysaient des portions d'image, YOLO utilise un réseau de neurones convolutifs pour examiner l'image entière en une seule passe : il ne regarde l'image qu'une seule fois. Résultat : une détection rapide et précise, idéale pour le temps réel.

#### Impact et performances
- **Vitesse** : YOLOv1 atteignait 45 FPS en 2015, avec une précision compétitive.
- **Aujourd'hui** : YOLOv8, la dernière version, peut atteindre **160 FPS** et offre une précision (mAP) allant jusqu’à **57.9%** sur le COCO dataset.

Grâce à ces avancées, YOLOv8 est largement utilisé dans des applications comme la surveillance, la conduite autonome et l’analyse vidéo en temps réel.
        """)

    st.markdown("Déposez une image contenant des objets pour voir si YOLOv8 les détecte.")

    # Conteneur principal pour aligner les colonnes
    main_container = st.container()

    with main_container:
        col1, col2 = st.columns(2)

        with col1:
            # Variables d'état de session
            if "model" not in st.session_state:
                st.session_state["model"] = None
            if "analyzed_image" not in st.session_state:
                st.session_state["analyzed_image"] = None
            if "current_image_id" not in st.session_state:
                st.session_state["current_image_id"] = None
            if "current_image" not in st.session_state:
                st.session_state["current_image"] = None
            if "class_counts" not in st.session_state:
                st.session_state["class_counts"] = {}
            if "analysis_key" not in st.session_state:
                st.session_state["analysis_key"] = None

            @st.cache_resource
            def load_model():
                try:
                    model_path = get_model_path("yolov8n.pt")
                    if model_path.exists():
                        st.info("✓ Modèle YOLOv8n trouvé localement")
                        return YOLO(str(model_path))
                    else:
                        st.info("⏳ Téléchargement du modèle YOLOv8n...")
                        return YOLO("yolov8n.pt")
                except Exception as e:
                    st.error(f"❌ Erreur lors du chargement du modèle : {str(e)}")
                    return None

            # Chargement initial du modèle
            if st.session_state["model"] is None:
                st.session_state["model"] = load_model()

            st.subheader("📁 Sélection d'image")

            # Options de sélection d'image
            option = st.radio(
                "Choisissez une option",
                ("📤 Télécharger une photo", "🖼️ Utiliser une photo par défaut")
            )

            try:
                display_size = (300, 300)
                image = None
                image_id = None

                if option == "📤 Télécharger une photo":
                    uploaded_file = st.file_uploader("Choisissez une photo", type=["jpg", "jpeg", "png"])
                    if uploaded_file is not None:
                        image_bytes = uploaded_file.getvalue()
                        image_id = hashlib.sha256(image_bytes).hexdigest()
                        image = Image.open(uploaded_file).convert("RGB")
                else:
                    default_image_path = get_image_path("default_yolo.jpg")
                    if default_image_path.exists():
                        image_id = str(default_image_path.resolve())
                        image = Image.open(default_image_path).convert("RGB")
                    else:
                        st.warning("⚠️ Image par défaut non trouvée. Veuillez télécharger une image.")

                if image_id != st.session_state["current_image_id"]:
                    st.session_state["current_image_id"] = image_id
                    st.session_state["current_image"] = (
                        cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                        if image is not None
                        else None
                    )
                    st.session_state["analyzed_image"] = None
                    st.session_state["class_counts"] = {}
                    st.session_state["analysis_key"] = None

                if image:
                    image_copy = image.copy()
                    image_copy.thumbnail(display_size, Image.Resampling.LANCZOS)
                    st.image(image_copy, caption='📸 Image source', use_column_width=True)

            except Exception as e:
                st.error(f"❌ Erreur lors du traitement de l'image : {str(e)}")
                return

        with col2:
            st.subheader("🔍 Résultat d'analyse")
            result_container = st.container()
            confidence_threshold = st.slider(
                "Seuil de confiance",
                min_value=0.05,
                max_value=0.95,
                value=0.25,
                step=0.05,
                help="Augmentez le seuil pour ignorer les détections moins certaines.",
            )
            analysis_key = (
                f"{st.session_state['current_image_id']}:{confidence_threshold:.2f}"
            )
            if st.session_state["analysis_key"] != analysis_key:
                st.session_state["analysis_key"] = analysis_key
                st.session_state["analyzed_image"] = None
                st.session_state["class_counts"] = {}

            # Placer le bouton en haut de la colonne
            if st.session_state["current_image"] is not None and result_container.button("🚀 Analyser l'image"):
                if st.session_state["model"] is None:
                    result_container.error("❌ Le modèle n'a pas pu être chargé.")
                    return

                with st.spinner("⏳ Analyse en cours..."):
                    try:
                        results = st.session_state["model"](
                            st.session_state["current_image"],
                            conf=confidence_threshold,
                            verbose=False,
                        )
                        result_image = results[0].plot()
                        result_image_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)

                        pil_image = Image.fromarray(result_image_rgb)
                        pil_image.thumbnail(display_size, Image.Resampling.LANCZOS)

                        st.session_state["analyzed_image"] = np.array(pil_image)

                        # Afficher les objets détectés
                        boxes = results[0].boxes
                        class_counts = {}
                        for box in boxes:
                            class_id = int(box.cls.item())
                            class_name = results[0].names[class_id]
                            class_counts[class_name] = class_counts.get(class_name, 0) + 1

                        st.session_state["class_counts"] = class_counts

                    except Exception as e:
                        result_container.error(f"❌ Erreur lors de l'analyse: {str(e)}")
                        return

            # Afficher l'image et les résultats
            if st.session_state["analyzed_image"] is not None:
                result_container.image(st.session_state["analyzed_image"],
                                      caption='🎯 Résultat de l\'analyse',
                                      use_column_width=True)

                if st.session_state["class_counts"]:
                    result_container.subheader("📊 Objets détectés :")
                    result_container.metric(
                        "Nombre total",
                        sum(st.session_state["class_counts"].values()),
                    )
                    for obj, count in sorted(st.session_state["class_counts"].items()):
                        result_container.write(f"✓ **{obj}**: {count}")
                else:
                    result_container.info("ℹ️ Aucun objet détecté dans cette image.")
            else:
                result_container.info("👈 Sélectionnez une image et cliquez sur 'Analyser'")

    # Information supplémentaire
    st.markdown("---")
    st.markdown("""
    ### 💡 Conseils pour de meilleurs résultats
    - Utilisez des images en bonne résolution
    - Assurez-vous que les objets sont clairement visibles
    - Testez avec différents types d'images pour explorer les capacités du modèle

    ### 🏷️ Classes détectables
    YOLOv8n peut détecter 80 classes différentes (COCO dataset), incluant:
    - Personnes, animaux, véhicules
    - Objets du quotidien, mobilier, etc.
    """)

if __name__ == "__main__":
    main()

page_footer()
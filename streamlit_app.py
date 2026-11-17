import streamlit as st
from PIL import Image
import os
from config import PROJECT_ROOT

# Configuration de la page
st.set_page_config(
    page_title="Mon Portfolio ML",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better visuals
st.markdown("""
<style>
    .main {
        padding-top: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .project-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 1rem;
        padding: 1.5rem;
        margin: 1rem 0;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .explore-time {
        font-weight: bold;
        display: inline-block;
        padding: 0.5rem 1rem;
        border-radius: 0.5rem;
        background-color: rgba(255, 255, 255, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# Titre principal
st.title("🎯 Portfolio ML - Projets Innovants")

# Description with better formatting
st.markdown("""
### Bienvenue! 👋
Découvrez une collection de projets de machine learning et deep learning. Cliquez sur une carte pour explorer.

#### Temps d'exploration estimés:
- 🟢 **Fast** = 1-2 min pour explorer (fun et rapide!)
- 🟠 **Medium** = 3-6 min (modèles plus complexes)
- 🔴 **Long** = >10 min (projets avancés nécessitant concentration)
""")
# Liste de projets avec exploration time ajoutée
projects = [
    {
        "title": "Reconnaître des chiffres écrit",
        "description": "Le fameux 'Hello world' du deep learning, la reconnaissance des chiffres manuscrits est un classique. Ici, j'intégre le modèle dans une application web.",
        "image": "assets/images/mnist_p1.png",
        "page": "project_1",
        "explore_time": "Fast"
    },
    {
        "title": "Ségrégation spontannée",
        "description": "Dans les années 1970, Thomas Schelling, économiste américain, énonce qu'une préférence pour le choix de ses voisins sur un critère arbitraire conduit à une ségrégation totale bien que cette ségrégation ne corresponde pas aux préférences individuelles. En 2024, a-t-il toujours raison ?",
        "image": "assets/images/parabole_p2.png",
        "page": "project_2",
        "explore_time": "Long"
    },
    {
        "title": "Reconnaissance d'émotion",
        "description": "Les ordinateurs sont-ils capables de comprendre nos émotions ? Non, mais ils peuvent les détecter",
        "image": "assets/images/FER.png",
        "page": "project_3",
        "explore_time": "Medium"
    },
    {
        "title": "Analyse d'image avec YOLOv8",
        "description": "Découvrez comment YOLOv8, un modèle de détection d'objets, peut être utilisé pour analyser des images en temps réel.",
        "image": "assets/images/YOLO.png",
        "page": "project_4",
        "explore_time": "Fast"
    },
    {
        "title": "Prédiction de Séries Temporelles",
        "description": "Explorez la puissance de NeuralProphet pour prédire l'évolution de séries temporelles. Déposez vos données pour tester le modèle.",
        "image": "assets/images/neural_prophet.png",
        "page": "project_5",
        "explore_time": "Fast"
    }
]

# Fonction de génération des couleurs
def get_color_label(explore_time):
    if explore_time == "Fast":
        return "🟢 Fast"
    elif explore_time == "Medium":
        return "🟠 Medium"
    elif explore_time == "Long":
        return "🔴 Long"

# Modification de la fonction project_card
def project_card(title, description, image, page, explore_time):
    """Display a project card with image, title, and description."""
    with st.container():
        col1, col2 = st.columns([1, 2])
        with col1:
            try:
                # Use config paths for safer image loading
                image_path = PROJECT_ROOT / image if not os.path.isabs(image) else image
                if os.path.exists(image_path):
                    img = Image.open(image_path)
                    aspect_ratio = img.size[1] / img.size[0]
                    standard_width = 300
                    standard_height = int(standard_width * aspect_ratio)
                    st.image(str(image_path), width=standard_width)
                else:
                    st.warning(f"⚠️ Image non trouvée: {image}")
            except Exception as e:
                st.error(f"❌ Erreur lors du chargement de l'image: {str(e)}")

        with col2:
            # Ajouter l'indicateur de couleur à côté du titre
            color_badge = get_color_label(explore_time)
            st.subheader(f"{title}")
            st.markdown(f"**{color_badge}**")
            st.write(description)
            if st.button("🚀 Explorer le projet", key=f"btn_{page}"):
                st.switch_page(f"pages/{page}.py")
        st.markdown("---")

# Affichage des projets
for project in projects:
    project_card(**project)

# Instructions pour la configuration des fichiers
if not os.path.exists("pages"):
    st.error("""
    ❌ **Erreur de configuration**

    Pour que ce portfolio fonctionne correctement, assurez-vous de :
    1. ✓ Créer un dossier 'pages' dans le même répertoire que ce script
    2. ✓ Créer les fichiers de projet :
       - project_1.py
       - project_2.py
       - project_3.py
       - project_4.py
       - project_5.py
    3. ✓ Les placer dans le dossier 'pages'
    4. ✓ Vérifier que vos images sont bien dans le dossier 'assets/images'
    """)
else:
    # Afficher les fichiers de projet manquants
    required_files = [
        "project_1.py", "project_2.py", "project_3.py",
        "project_4.py", "project_5.py"
    ]
    missing_files = []
    for file in required_files:
        if not os.path.exists(f"pages/{file}"):
            missing_files.append(file)

    if missing_files:
        st.warning(f"⚠️ Fichiers manquants: {', '.join(missing_files)}")

# Display footer with version info
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: gray; font-size: 0.9rem;">
    <p>Portfolio ML © 2024 | Créé avec Streamlit</p>
</div>
""", unsafe_allow_html=True)
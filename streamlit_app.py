import streamlit as st

from config import get_image_path
from ui import configure_page, page_footer


configure_page("Accueil", "🎯")

PROJECTS = [
    {
        "title": "Reconnaissance de chiffres",
        "description": "Dessinez un chiffre et observez le prétraitement ainsi que les prédictions d'un modèle MNIST.",
        "image": "mnist_p1.png",
        "page": "project_1.py",
        "duration": "2 min",
        "level": "Débutant",
        "category": "Vision",
    },
    {
        "title": "Ségrégation de Schelling",
        "description": "Modifiez les préférences et la densité pour explorer comment des choix individuels produisent des motifs collectifs.",
        "image": "parabole_p2.png",
        "page": "project_2.py",
        "duration": "5 min",
        "level": "Interactif",
        "category": "Simulation",
    },
    {
        "title": "Expressions faciales",
        "description": "Comparez une expression neutre à une expression émotionnelle à partir de repères faciaux.",
        "image": "FER.png",
        "page": "project_3.py",
        "duration": "4 min",
        "level": "Intermédiaire",
        "category": "Vision",
    },
    {
        "title": "Détection d'objets YOLO",
        "description": "Téléversez une image, ajustez le seuil de confiance et explorez les objets détectés.",
        "image": "YOLO.png",
        "page": "project_4.py",
        "duration": "2 min",
        "level": "Débutant",
        "category": "Vision",
    },
    {
        "title": "Prévision de séries temporelles",
        "description": "Générez une série ou importez vos données, puis entraînez NeuralProphet et exportez les prévisions.",
        "image": "neural_prophet.png",
        "page": "project_5.py",
        "duration": "5 min",
        "level": "Intermédiaire",
        "category": "Prévision",
    },
]

st.title("Des idées de ML, à explorer")
st.markdown(
    "Un petit laboratoire de projets interactifs : dessinez, simulez, analysez "
    "et comparez les résultats, avec une explication à chaque étape."
)

metric_columns = st.columns(3)
metric_columns[0].metric("Projets", len(PROJECTS))
metric_columns[1].metric("Thèmes", len({project["category"] for project in PROJECTS}))
metric_columns[2].metric("Démo", "Interactive")

st.subheader("Choisissez une expérience")
search_column, category_column = st.columns([2, 1])
with search_column:
    search_term = st.text_input(
        "Rechercher un projet",
        placeholder="Ex. image, simulation, prévision",
        label_visibility="collapsed",
    )
with category_column:
    categories = ["Tous les thèmes"] + sorted(
        {project["category"] for project in PROJECTS}
    )
    selected_category = st.selectbox(
        "Thème",
        categories,
        label_visibility="collapsed",
    )

filtered_projects = [
    project
    for project in PROJECTS
    if (
        selected_category == "Tous les thèmes"
        or project["category"] == selected_category
    )
    and search_term.casefold()
    in f"{project['title']} {project['description']}".casefold()
]

if not filtered_projects:
    st.info("Aucun projet ne correspond à cette recherche. Essayez un autre mot-clé.")
else:
    for start in range(0, len(filtered_projects), 2):
        project_columns = st.columns(2)
        for column, project in zip(project_columns, filtered_projects[start : start + 2]):
            with column:
                with st.container(border=True):
                    image_path = get_image_path(project["image"])
                    if image_path.is_file():
                        try:
                            st.image(str(image_path), use_column_width=True)
                        except Exception:
                            st.caption("Aperçu indisponible")
                    else:
                        st.caption("Aperçu indisponible")
                    st.subheader(project["title"])
                    st.write(project["description"])
                    st.caption(
                        f"{project['category']} · {project['level']} · "
                        f"Environ {project['duration']}"
                    )
                    st.page_link(
                        f"pages/{project['page']}",
                        label="Explorer le projet",
                        icon="➡️",
                        use_container_width=True,
                    )

page_footer()

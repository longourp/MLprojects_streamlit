import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_image_path
from schelling_model import Population, create_map_insatisfaction
from ui import configure_page, page_footer


configure_page("Ségrégation de Schelling", "🌍")
st.title("Quand de petites préférences changent une ville")
st.markdown(
    "Explorez le modèle de Thomas Schelling : même une préférence modérée "
    "pour des voisins semblables peut faire apparaître une ségrégation à "
    "l'échelle du quartier."
)

with st.expander("Comprendre le modèle"):
    st.markdown(
        """
        Chaque case est occupée par un agent de type A ou B, ou reste vide.
        Un agent déménage lorsque la part de voisins d'un autre type dépasse
        le seuil choisi. Les voisins sont calculés avec un bord torique : les
        bords opposés de la grille se touchent.

        **Insatisfaction** = voisins occupés d'un autre type ÷ tous les voisins occupés.
        """
    )
    pdf_path = get_image_path("MCOT_43352_27154.pdf")
    if pdf_path.is_file():
        st.download_button(
            "Télécharger l'abstract et la bibliographie",
            data=pdf_path.read_bytes(),
            file_name=pdf_path.name,
            mime="application/pdf",
        )

if "population" not in st.session_state:
    st.session_state.population = None
if "simulation_summary" not in st.session_state:
    st.session_state.simulation_summary = None

st.subheader("1. Configurez votre ville")
settings = st.columns(3)
grid_size = settings[0].slider("Taille de la grille", 10, 60, 25, step=5)
empty_ratio = settings[1].slider("Cases vides", 0.05, 0.50, 0.20, step=0.05)
seed = settings[2].number_input("Graine aléatoire", 0, 999999, 42)

if st.button("Générer une ville", type="primary"):
    st.session_state.population = Population(
        grid_size,
        1 / 3,
        empty_ratio,
        seed=int(seed),
    )
    st.session_state.simulation_summary = None
    st.session_state.dissatisfaction_threshold = 1 / 3

population = st.session_state.population
if population is None:
    st.info("Choisissez vos paramètres, puis générez une ville pour commencer.")
else:
    st.subheader("2. Définissez les préférences")
    threshold = st.slider(
        "Un agent déménage si la proportion de voisins différents dépasse ce seuil",
        0.0,
        1.0,
        value=float(st.session_state.dissatisfaction_threshold),
        step=0.01,
        key="dissatisfaction_threshold",
        help="Un seuil élevé signifie que les agents tolèrent plus de voisins différents.",
    )
    population.dissatisfaction_threshold = threshold
    population.map_insatisfaction = create_map_insatisfaction(population.map_pop)
    if (
        st.session_state.simulation_summary is not None
        and st.session_state.simulation_summary["threshold"] != threshold
    ):
        st.session_state.simulation_summary = None

    occupied = population.map_pop != 0
    occupied_count = int(np.count_nonzero(occupied))
    unsatisfied_before = int(
        np.count_nonzero(
            occupied & (population.map_insatisfaction > threshold)
        )
    )

    st.subheader("3. Explorez le résultat")
    controls = st.columns([1, 2])
    iterations = controls[0].number_input(
        "Déplacements maximum",
        min_value=1,
        max_value=5000,
        value=500,
        step=100,
    )
    if controls[1].button("Lancer la simulation", type="primary"):
        progress = st.progress(0)
        completed = population.simulate(int(iterations), progress)
        unsatisfied_after = int(
            np.count_nonzero(
                (population.map_pop != 0)
                & (population.map_insatisfaction > threshold)
            )
        )
        fully_similar = int(
            np.count_nonzero(
                (population.map_pop != 0)
                & (population.map_insatisfaction == 0)
            )
        )
        st.session_state.simulation_summary = {
            "completed": completed,
            "threshold": threshold,
            "unsatisfied_before": unsatisfied_before / occupied_count,
            "unsatisfied_after": unsatisfied_after / occupied_count,
            "fully_similar": fully_similar / occupied_count,
        }

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.heatmap(
        population.map_pop,
        ax=axes[0],
        cmap=sns.color_palette(["#f1f5f9", "#60a5fa", "#fb923c"], as_cmap=True),
        vmin=0,
        vmax=2,
        cbar=False,
        xticklabels=False,
        yticklabels=False,
    )
    axes[0].set_title("Population · A / B / vide")
    sns.heatmap(
        population.map_insatisfaction,
        ax=axes[1],
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        cbar=True,
        xticklabels=False,
        yticklabels=False,
    )
    axes[1].set_title("Insatisfaction")
    figure.tight_layout()
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)

    summary = st.session_state.simulation_summary
    if summary is not None:
        metrics = st.columns(4)
        metrics[0].metric("Déplacements", summary["completed"])
        metrics[1].metric("Insatisfaits avant", f"{summary['unsatisfied_before']:.1%}")
        metrics[2].metric("Insatisfaits après", f"{summary['unsatisfied_after']:.1%}")
        metrics[3].metric("Voisins tous similaires", f"{summary['fully_similar']:.1%}")
        st.caption(
            "Les préférences individuelles ne demandent pas une ville totalement "
            "homogène : les motifs collectifs émergent des déplacements locaux."
        )

page_footer()

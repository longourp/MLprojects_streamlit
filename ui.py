"""Shared presentation helpers for the portfolio pages."""

import streamlit as st


def configure_page(title, icon):
    st.set_page_config(
        page_title=f"{title} | Portfolio ML",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
            [data-testid="stAppViewContainer"] .main .block-container {
                max-width: 1180px;
                padding-top: 2rem;
                padding-bottom: 3rem;
            }
            [data-testid="stMetric"] {
                background: var(--secondary-background-color);
                border: 1px solid rgba(128, 128, 128, 0.18);
                border-radius: 0.8rem;
                padding: 1rem;
            }
            .stButton > button, .stDownloadButton > button {
                border-radius: 0.6rem;
                min-height: 2.6rem;
                font-weight: 600;
            }
            div[data-testid="stAlert"] {
                border-radius: 0.7rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with st.sidebar:
        st.markdown("### 🧪 Portfolio ML")
        st.caption("Projets interactifs de machine learning")
        if title != "Accueil":
            st.caption("Utilisez la navigation pour explorer les autres projets.")


def page_header(title, description):
    st.title(title)
    if description:
        st.markdown(description)


def page_footer():
    st.divider()
    st.caption("Portfolio ML · Démonstrations éducatives, pas des outils de production.")

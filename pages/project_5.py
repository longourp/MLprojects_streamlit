import hashlib
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from timeseries_data import (
    generate_data,
    prepare_uploaded_data,
    resample_series,
)
from ui import configure_page, page_footer


configure_page("Prévision de séries temporelles", "📈")


def make_predictions(dataframe, periods, frequency, epochs):
    try:
        from neuralprophet import NeuralProphet
    except Exception as error:
        raise RuntimeError(
            "NeuralProphet ne peut pas être chargé. Vérifiez les dépendances "
            f"du modèle : {error}"
        ) from error

    model = NeuralProphet()
    model.fit(dataframe, freq=frequency, epochs=epochs)
    future = model.make_future_dataframe(dataframe, periods=periods)
    return model.predict(future)


def plot_timeseries(dataframe, forecast=None, periods=0):
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=dataframe["ds"],
            y=dataframe["y"],
            mode="lines",
            name="Données observées",
            line={"color": "#2563eb", "width": 2},
        )
    )
    if forecast is not None:
        future = forecast[["ds", "yhat1"]].tail(periods)
        connector = pd.DataFrame(
            {"ds": [dataframe["ds"].iloc[-1]], "yhat1": [dataframe["y"].iloc[-1]]}
        )
        future = pd.concat([connector, future], ignore_index=True)
        figure.add_trace(
            go.Scatter(
                x=future["ds"],
                y=future["yhat1"],
                mode="lines+markers",
                name="Prévision",
                line={"color": "#f97316", "width": 2, "dash": "dash"},
            )
        )
    figure.update_layout(
        xaxis_title="Date",
        yaxis_title="Valeur",
        hovermode="x unified",
        template="plotly_white",
        height=440,
        legend={"orientation": "h", "y": 1.08},
        margin={"t": 40, "r": 20, "b": 30, "l": 20},
    )
    return figure


def main():
    st.title("Explorer et prévoir une série")
    st.markdown(
        "Utilisez l'exemple reproductible ou importez un CSV/XLSX. Les colonnes "
        "sont normalisées et vérifiées avant l'entraînement."
    )

    source = st.radio(
        "Source des données",
        ("Exemple", "Importer un fichier"),
        horizontal=True,
    )
    dataframe = None

    if source == "Exemple":
        example_columns = st.columns(2)
        num_days = example_columns[0].slider(
            "Nombre de jours d'exemple",
            180,
            2000,
            700,
            step=20,
        )
        seed = example_columns[1].number_input(
            "Graine de génération",
            min_value=0,
            max_value=999999,
            value=42,
        )
        example_key = (num_days, int(seed))
        if st.session_state.get("example_key") != example_key:
            st.session_state.example_key = example_key
            st.session_state.example_data = generate_data(num_days, int(seed))
        dataframe = st.session_state.example_data
    else:
        uploaded_file = st.file_uploader(
            "Fichier de données",
            type=["csv", "xlsx"],
            help="Choisissez un fichier tabulaire contenant une date et une valeur numérique.",
        )
        if uploaded_file is not None:
            try:
                raw_data = (
                    pd.read_csv(uploaded_file)
                    if uploaded_file.name.lower().endswith(".csv")
                    else pd.read_excel(uploaded_file)
                )
                if len(raw_data.columns) < 2:
                    st.error("Le fichier doit contenir au moins deux colonnes.")
                else:
                    date_column = st.selectbox("Colonne de dates", raw_data.columns)
                    value_columns = [
                        column for column in raw_data.columns if column != date_column
                    ]
                    value_column = st.selectbox("Colonne de valeurs", value_columns)
                    (
                        dataframe,
                        invalid_rows,
                        duplicate_count,
                    ) = prepare_uploaded_data(
                        raw_data,
                        date_column,
                        value_column,
                    )
                    if invalid_rows:
                        st.warning(
                            f"{invalid_rows} ligne(s) invalide(s) ont été ignorées."
                        )
                    if duplicate_count:
                        st.info(
                            f"{duplicate_count} date(s) en double ont été regroupées "
                            "par moyenne."
                        )
            except ValueError as error:
                st.error(str(error))
            except Exception as error:
                st.error(f"Impossible de lire ce fichier : {error}")

    if dataframe is None:
        if source == "Importer un fichier":
            st.info("Importez un fichier et sélectionnez ses colonnes pour continuer.")
        page_footer()
        return

    st.subheader("Fréquence de la série")
    frequency_options = {
        "Quotidienne": "D",
        "Hebdomadaire": "W",
        "Mensuelle": "MS",
    }
    frequency_label = st.selectbox(
        "Fréquence cible",
        list(frequency_options),
        help="Les valeurs sont regroupées par moyenne à la fréquence choisie.",
    )
    try:
        dataframe = resample_series(dataframe, frequency_options[frequency_label])
    except ValueError as error:
        st.warning(str(error))
        page_footer()
        return

    st.subheader("Aperçu des données")
    summary_columns = st.columns(3)
    summary_columns[0].metric("Observations", len(dataframe))
    summary_columns[1].metric("Début", dataframe["ds"].min().strftime("%Y-%m-%d"))
    summary_columns[2].metric("Fin", dataframe["ds"].max().strftime("%Y-%m-%d"))
    st.dataframe(dataframe.head(8), use_container_width=True, hide_index=True)
    st.plotly_chart(plot_timeseries(dataframe), use_container_width=True)

    st.subheader("Paramètres de prévision")
    controls = st.columns(2)
    maximum_periods = {
        "Quotidienne": 365,
        "Hebdomadaire": 104,
        "Mensuelle": 36,
    }[frequency_label]
    periods = controls[0].slider(
        "Périodes à prévoir",
        7,
        maximum_periods,
        7 + (min(60, maximum_periods) - 7) // 7 * 7,
        step=7,
    )
    epochs = controls[1].slider("Cycles d'entraînement", 10, 200, 50, step=10)

    data_hash = hashlib.sha256(
        pd.util.hash_pandas_object(dataframe, index=True).values.tobytes()
    ).hexdigest()
    forecast_key = (
        data_hash,
        frequency_options[frequency_label],
        periods,
        epochs,
    )
    if st.session_state.get("forecast_key") != forecast_key:
        st.session_state.forecast_key = forecast_key
        st.session_state.forecast = None

    if st.button("Calculer la prévision", type="primary"):
        try:
            with st.spinner("Entraînement et calcul en cours…"):
                st.session_state.forecast = make_predictions(
                    dataframe,
                    periods,
                    frequency_options[frequency_label],
                    epochs,
                )
        except Exception as error:
            st.session_state.forecast = None
            st.error(f"Le calcul a échoué : {error}")

    forecast = st.session_state.get("forecast")
    if forecast is not None:
        future = forecast[["ds", "yhat1"]].tail(periods).copy()
        st.subheader("Résultats")
        st.plotly_chart(
            plot_timeseries(dataframe, forecast, periods),
            use_container_width=True,
        )
        st.dataframe(future, use_container_width=True, hide_index=True)
        st.download_button(
            "Télécharger les prévisions en CSV",
            data=future.to_csv(index=False).encode("utf-8"),
            file_name="previsions.csv",
            mime="text/csv",
        )
    else:
        st.caption("Aucune prévision calculée pour ces paramètres.")

    page_footer()


if __name__ == "__main__":
    main()

import streamlit as st
import pandas as pd
import numpy as np
from neuralprophet import NeuralProphet
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

st.set_page_config(page_title="Prédiction de Séries Temporelles", layout="wide")

# Paramètres pour la génération de données
start_date = datetime(2024, 10, 10)

def generate_data(num_days):
    """Génère des données d'exportation avec tendance, saisonnalité et bruit"""
    base_export = 1000
    trend = 0.1
    seasonality = 0.2
    noise = 0.05

    dates = [start_date + timedelta(days=i) for i in range(num_days)]
    exports = []
    for date in dates:
        t = (date - start_date).days
        trend_component = trend * t
        seasonal_component = seasonality * np.sin(2 * np.pi * t / 365)
        noise_component = noise * np.random.randn()
        export = base_export + trend_component + seasonal_component * base_export + noise_component * base_export
        exports.append(max(0, int(export)))

    return pd.DataFrame({'ds': dates, 'y': exports})

def plot_timeseries(df):
    """Affiche un graphique de la série temporelle"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['ds'], y=df['y'], mode='lines', name='Données', line=dict(color='#1f77b4')))
    fig.update_layout(
        title='📈 Série temporelle originale',
        xaxis_title='Date',
        yaxis_title='Valeur',
        hovermode='x unified',
        template='plotly_white'
    )
    st.plotly_chart(fig, use_container_width=True)

def make_predictions(df, n_forecasts):
    """Fait des prédictions avec NeuralProphet"""
    try:
        model = NeuralProphet()
        with st.spinner("⏳ Entraînement du modèle..."):
            model.fit(df, freq='D', epochs=100)

        future = model.make_future_dataframe(df, periods=n_forecasts)
        with st.spinner("⏳ Génération des prédictions..."):
            forecast = model.predict(future)

        return forecast, model
    except Exception as e:
        st.error(f"❌ Erreur lors de la prédiction: {str(e)}")
        return None, None

def plot_forecast(df, forecast):
    """Affiche les prédictions par rapport aux données réelles"""
    fig = go.Figure()

    # Données réelles
    fig.add_trace(go.Scatter(
        x=df['ds'],
        y=df['y'],
        name='Données réelles',
        mode='lines',
        line=dict(color='#1f77b4', width=2)
    ))

    # Prédictions
    fig.add_trace(go.Scatter(
        x=forecast['ds'],
        y=forecast['yhat1'],
        name='Prédictions',
        mode='lines',
        line=dict(color='#ff7f0e', width=2, dash='dash')
    ))

    fig.update_layout(
        title='📊 Prédictions vs Données réelles',
        xaxis_title='Date',
        yaxis_title='Valeur',
        hovermode='x unified',
        template='plotly_white',
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)

def main():
    st.title("📉 Prédiction de Séries Temporelles avec NeuralProphet")

    st.markdown("""
    Ce modèle utilise NeuralProphet, un modèle de deep learning basé sur les réseaux de neurones récurrents (RNN),
    pour prédire l'évolution future d'une série temporelle.
    """)

    if 'export_data' not in st.session_state:
        st.session_state['export_data'] = None
    if 'generated_data' not in st.session_state:
        st.session_state['generated_data'] = None

    # Choix de la source des données
    st.subheader("📁 Source des données")
    data_option = st.radio("Choisissez une source de données", ("Utiliser des données générées", "Télécharger vos propres données"))

    df = None

    if data_option == "Télécharger vos propres données":
        uploaded_file = st.file_uploader("Choisissez un fichier CSV ou XLSX", type=["csv", "xlsx"])
        if uploaded_file is not None:
            try:
                # Charger le fichier selon son extension
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                elif uploaded_file.name.endswith('.xlsx'):
                    df = pd.read_excel(uploaded_file)

                st.success("✓ Données chargées avec succès!")

                # Sélection des colonnes
                col1, col2 = st.columns(2)
                with col1:
                    date_col = st.selectbox("Sélectionnez la colonne de date", df.columns)
                with col2:
                    value_col = st.selectbox("Sélectionnez la colonne de valeurs", [col for col in df.columns if col != date_col])

                df = df[[date_col, value_col]].rename(columns={date_col: 'ds', value_col: 'y'})
                df['ds'] = pd.to_datetime(df['ds'])
                df = df.sort_values('ds').reset_index(drop=True)
                st.session_state['export_data'] = df
            except Exception as e:
                st.error(f"❌ Erreur lors du chargement du fichier : {str(e)}")

    else:
        # Génération de données synthétiques
        st.info("💡 Données générées avec tendance, saisonnalité et bruit")
        num_days = st.slider("Nombre de jours à générer", 100, 2000, 1400, step=100)

        if st.session_state['generated_data'] is None or len(st.session_state['generated_data']) != num_days:
            st.session_state['generated_data'] = generate_data(num_days)
        df = st.session_state['generated_data']

    # Affichage des données
    if df is not None:
        st.subheader("📊 Aperçu des données")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.dataframe(df.head(10), use_container_width=True)
        with col2:
            st.metric("Nombre d'observations", len(df))
            st.metric("Plage de dates", f"{df['ds'].min().date()} à {df['ds'].max().date()}")

        plot_timeseries(df)

        # Prédictions
        st.subheader("🔮 Configuration des prédictions")
        col1, col2 = st.columns(2)

        with col1:
            max_forecasts = max(7, min(1100, len(df)))
            n_forecasts = st.slider(
                "Nombre de jours à prédire",
                7,
                max_forecasts,
                min(100, max_forecasts),
            )

        with col2:
            if st.button("🚀 Faire les prédictions", use_container_width=True):
                forecast, model = make_predictions(df, n_forecasts)

                if forecast is not None:
                    st.success("✓ Prédictions calculées avec succès!")
                    plot_forecast(df, forecast)

                    # Statistiques
                    st.subheader("📈 Statistiques des prédictions")
                    col1, col2, col3 = st.columns(3)

                    pred_values = forecast['yhat1']
                    col1.metric("Valeur moyenne prédite", f"{pred_values.mean():.2f}")
                    col2.metric("Valeur maximale prédite", f"{pred_values.max():.2f}")
                    col3.metric("Valeur minimale prédite", f"{pred_values.min():.2f}")

                    # Option de téléchargement
                    st.subheader("💾 Télécharger les résultats")
                    csv = forecast[['ds', 'yhat1']].to_csv(index=False)
                    st.download_button(
                        label="📥 Télécharger les prédictions (CSV)",
                        data=csv,
                        file_name="predictions.csv",
                        mime="text/csv",
                        key='download-csv'
                    )

                    # Afficher les prédictions détaillées
                    with st.expander("📋 Voir toutes les prédictions"):
                        st.dataframe(forecast[['ds', 'yhat1']].tail(n_forecasts), use_container_width=True)
    else:
        st.info("👆 Chargez ou générez des données pour commencer")

if __name__ == "__main__":
    main()
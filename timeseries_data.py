"""Data preparation helpers for the forecasting demonstration."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def generate_data(num_days, seed=42):
    """Create reproducible daily sample data with trend and seasonality."""
    rng = np.random.default_rng(seed)
    start_date = datetime(2024, 10, 10)
    dates = [start_date + timedelta(days=index) for index in range(num_days)]
    elapsed = np.arange(num_days)
    seasonal = 0.2 * np.sin(2 * np.pi * elapsed / 365)
    noise = 0.05 * rng.standard_normal(num_days)
    values = 1000 + 0.1 * elapsed + 1000 * (seasonal + noise)
    return pd.DataFrame({"ds": dates, "y": np.maximum(0, values).astype(int)})


def prepare_uploaded_data(dataframe, date_column, value_column):
    """Normalize user-selected columns to NeuralProphet's ds/y schema."""
    normalized = dataframe[[date_column, value_column]].rename(
        columns={date_column: "ds", value_column: "y"}
    )
    normalized["ds"] = pd.to_datetime(normalized["ds"], errors="coerce")
    normalized["y"] = pd.to_numeric(normalized["y"], errors="coerce")
    invalid_rows = int(normalized[["ds", "y"]].isna().any(axis=1).sum())
    normalized = normalized.dropna(subset=["ds", "y"]).sort_values("ds")
    duplicate_count = int(normalized["ds"].duplicated().sum())
    if duplicate_count:
        normalized = normalized.groupby("ds", as_index=False)["y"].mean()
    normalized = normalized.reset_index(drop=True)
    if len(normalized) < 7:
        raise ValueError("Il faut au moins 7 observations valides pour entraîner le modèle.")
    return normalized, invalid_rows, duplicate_count


def resample_series(dataframe, frequency):
    """Aggregate values to a regular cadence for model training and plotting."""
    resampled = (
        dataframe.set_index("ds")["y"]
        .resample(frequency)
        .mean()
        .dropna()
        .rename("y")
        .reset_index()
    )
    if len(resampled) < 7:
        raise ValueError(
            "Cette fréquence laisse moins de 7 périodes. Choisissez une "
            "fréquence plus fine ou fournissez une série plus longue."
        )
    return resampled

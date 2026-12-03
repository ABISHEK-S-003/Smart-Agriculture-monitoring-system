"""Reusable data preparation and anomaly detection helpers."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class InvalidDatasetError(ValueError):
    """Raised when a dataset cannot be used for anomaly detection."""


def prepare_feature_matrix(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Convert selected features to finite numeric values and remove constants."""
    if df is None or df.empty:
        raise InvalidDatasetError("The dataset has no rows.")
    if len(df) < 2:
        raise InvalidDatasetError("At least two records are required for detection.")
    if not feature_cols:
        raise InvalidDatasetError("Select at least one measurement feature.")
    missing_columns = [column for column in feature_cols if column not in df.columns]
    if missing_columns:
        raise InvalidDatasetError(
            "Selected columns are missing from the dataset: " + ", ".join(missing_columns)
        )

    values = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)
    for column in values.columns:
        median = values[column].median()
        values[column] = values[column].fillna(0 if pd.isna(median) else median)

    varying_columns = values.columns[values.nunique(dropna=False) > 1].tolist()
    if not varying_columns:
        raise InvalidDatasetError(
            "All selected measurements are constant or unusable. Select at least one column with varying numeric values."
        )
    return values[varying_columns]


def calculate_z_scores(values: pd.DataFrame) -> pd.DataFrame:
    """Return absolute population-standard-deviation Z-scores, matching detection."""
    means = values.mean()
    stds = values.std(ddof=0).replace(0, np.nan)
    return ((values - means) / stds).abs().replace([np.inf, -np.inf], np.nan).fillna(0)


def run_statistical_detector(
    df: pd.DataFrame, feature_cols: list[str], threshold: float = 2.0
):
    values = prepare_feature_matrix(df, feature_cols)
    z_scores = calculate_z_scores(values)
    labels = np.where((z_scores >= threshold).any(axis=1), -1, 1)
    scores = -z_scores.max(axis=1).to_numpy()
    return labels, scores, z_scores


def calculate_threshold_sensitivity(
    df: pd.DataFrame, feature_cols: list[str]
) -> pd.DataFrame:
    """Summarize statistical detector results at thresholds 1.0 through 3.0."""
    thresholds = np.round(np.linspace(1.0, 3.0, 21), 1)
    rows = []
    for threshold in thresholds:
        labels, _, _ = run_statistical_detector(
            df, feature_cols, threshold=float(threshold)
        )
        anomaly_count = int(np.count_nonzero(labels == -1))
        record_count = len(labels)
        rows.append(
            {
                "Threshold": float(threshold),
                "Normal Count": record_count - anomaly_count,
                "Anomaly Count": anomaly_count,
                "Anomaly Percentage (%)": anomaly_count / record_count * 100,
            }
        )
    return pd.DataFrame(rows)


def run_isolation_forest(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_estimators: int,
    contamination: float,
    random_state: int,
):
    values = prepare_feature_matrix(df, feature_cols)
    scaled = StandardScaler().fit_transform(values)
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
    )
    labels = model.fit_predict(scaled)
    scores = model.decision_function(scaled)

    if scaled.shape[1] >= 2:
        pca = PCA(n_components=2, random_state=random_state)
        coordinates = pca.fit_transform(scaled)
        explained_var = pca.explained_variance_ratio_
    else:
        coordinates = np.column_stack([scaled[:, 0], np.zeros(scaled.shape[0])])
        explained_var = np.array([1.0, 0.0])
    return labels, scores, coordinates, explained_var

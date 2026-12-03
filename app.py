"""
Anomaly Detection using Isolation Forest — Streamlit App
==========================================================
A simple, interactive web app that wraps the modeling pipeline from
`data_preprocessing_and_model_training.ipynb`:

    load data -> standardize features -> Isolation Forest -> PCA visualization

Run with:
    streamlit run app.py
"""

import io
import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from anomaly_detection import (
    InvalidDatasetError,
    calculate_threshold_sensitivity,
    calculate_z_scores,
    prepare_feature_matrix,
    run_isolation_forest,
    run_statistical_detector,
)

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Anomaly Detection | Isolation Forest",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Light styling
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .block-container {padding-top: 2rem;}
        h1, h2, h3 {font-weight: 700;}
        div[data-testid="stMetric"] {
            background-color: rgba(120, 120, 120, 0.08);
            border-radius: 12px;
            padding: 14px 16px;
            border: 1px solid rgba(120, 120, 120, 0.15);
        }
        .stTabs [data-baseweb="tab-list"] {gap: 6px;}
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 8px 16px;
        }
        footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("🌱 AI-Based Smart Agriculture Monitoring System")
st.caption(
    "A demonstration that analyzes agricultural measurements for unusual "
    "patterns. The included agricultural records are simulated and do not "
    "represent real-world farm validation."
)

# --------------------------------------------------------------------------
# Sidebar — configuration
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    uploaded_file = st.file_uploader("Upload a CSV dataset", type=["csv"])

    use_sample = False
    if uploaded_file is None:
        use_sample = st.checkbox("Use a generated sample dataset instead", value=False)

    st.subheader("Model Hyperparameters")
    n_estimators = st.slider("n_estimators", min_value=50, max_value=500, value=200, step=10)
    contamination = st.slider(
        "contamination (expected outlier fraction)",
        min_value=0.01,
        max_value=0.50,
        value=0.036,
        step=0.001,
        format="%.3f",
    )
    random_state = st.number_input("random_state", value=42, step=1)

    st.markdown("---")
    st.caption(
        "💡 **contamination** is your best estimate of the proportion of "
        "anomalies in the data. Lower it if you expect very few outliers."
    )

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def make_sample_dataset(n_samples: int = 800, n_features: int = 6, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic numeric dataset with a small injected anomaly cluster."""
    rng = np.random.default_rng(seed)
    normal = rng.normal(loc=0.0, scale=1.0, size=(int(n_samples * 0.95), n_features))
    anomalies = rng.normal(loc=6.0, scale=1.5, size=(n_samples - normal.shape[0], n_features))
    data = np.vstack([normal, anomalies])
    rng.shuffle(data)
    cols = [f"feature_{i + 1}" for i in range(n_features)]
    return pd.DataFrame(data, columns=cols)


@st.cache_data(show_spinner=False)
def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)
# --------------------------------------------------------------------------
# Load agricultural data
# --------------------------------------------------------------------------
AGRICULTURE_DATASET = "Smart_Farming_Crop_Yield_2024.csv"

try:
    if uploaded_file is not None:
        df = load_csv(uploaded_file)
        data_source = uploaded_file.name
    elif use_sample:
        df = make_sample_dataset()
        data_source = "Generated synthetic sample (800 records)"
    else:
        df = load_csv(AGRICULTURE_DATASET)
        data_source = "Smart Farming Agricultural Dataset (simulated)"
except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Could not read the selected CSV: {error}")
    st.stop()

if df is None or df.empty:
    st.error("The selected dataset is empty. Choose a CSV file with at least two records.")
    st.stop()

# --------------------------------------------------------------------------
# Agricultural Feature Selection
# --------------------------------------------------------------------------
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
non_numeric_cols = [c for c in df.columns if c not in numeric_cols]

# Agricultural measurements suitable for anomaly detection
preferred_features = [
    "soil_moisture_%",
    "soil_pH",
    "temperature_C",
    "rainfall_mm",
    "humidity_%",
    "sunlight_hours",
    "pesticide_usage_ml",
    "NDVI_index",
]

available_features = (
    numeric_cols
    if use_sample or not any(c in numeric_cols for c in preferred_features)
    else [c for c in preferred_features if c in numeric_cols]
)

with st.sidebar:
    st.markdown("---")
    st.subheader("🌱 Agricultural Features")

    if available_features:
        selected_features = st.multiselect(
            "Select measurements for anomaly detection",
            options=available_features,
            default=available_features,
        )
    else:
        selected_features = []

    st.caption("Identifiers, dates, and text fields are excluded from modeling.")

feature_cols = selected_features

if not feature_cols:
    st.warning("Select at least one agricultural measurement in the sidebar.")
    st.stop()

try:
    prepared_features = prepare_feature_matrix(df, feature_cols)
except InvalidDatasetError as error:
    st.error(str(error))
    st.stop()

if len(df) < 2:
    st.error("At least two records are required for detection.")
    st.stop()
removed_features = [column for column in feature_cols if column not in prepared_features.columns]
if removed_features:
    st.warning("Constant or unusable measurements are ignored: " + ", ".join(removed_features))


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
tab_overview, tab_results, tab_viz, tab_export = st.tabs(
    ["📁 Data Overview", "🚨 Detection Results", "📊 Visualization", "⬇️ Export"]
)

# ---- Tab 1: Data Overview -------------------------------------------------
with tab_overview:
    st.subheader(f"Dataset preview — `{data_source}`")
    st.dataframe(df.head(10), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Features used", f"{len(feature_cols):,}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Missing values**")
        nulls = df.isnull().sum()
        numeric_infinities = df.select_dtypes(include=np.number).isin([np.inf, -np.inf]).sum()
        nulls = nulls.add(numeric_infinities, fill_value=0).astype(int)
        nulls = nulls[nulls > 0]
        if nulls.empty:
            st.success("No missing or infinite values detected ✅")
        else:
            st.dataframe(nulls.rename("missing_or_infinite_count"), use_container_width=True)
    with col_b:
        st.markdown("**Statistical summary**")
        st.dataframe(df[feature_cols].describe().T, use_container_width=True)

    if non_numeric_cols:
        st.caption(f"Non-numeric columns ignored from modeling: {', '.join(non_numeric_cols)}")

# ---- Run model --------------------------------------------------------------
run = st.button("🚀 Run Anomaly Detection", type="primary", use_container_width=True)
compare_methods = st.checkbox(
    "Compare Isolation Forest with Statistical Detection",
    value=True,
)
statistical_threshold = st.slider(
    "Statistical anomaly threshold (Z-score)",
    min_value=1.0,
    max_value=3.0,
    value=2.0,
    step=0.1,
    help="Lower thresholds flag more records for statistical investigation.",
)

if "results" not in st.session_state:
    st.session_state.results = None

dataset_hash = hashlib.sha256(
    pd.util.hash_pandas_object(df, index=True).values.tobytes()
    + "|".join(map(str, df.columns)).encode("utf-8")
).hexdigest()
run_signature = (
    dataset_hash,
    tuple(feature_cols),
    int(n_estimators),
    float(contamination),
    int(random_state),
    bool(compare_methods),
    float(statistical_threshold) if compare_methods else None,
)
if st.session_state.get("results_signature") != run_signature:
    st.session_state.results = None
    st.session_state.statistical_results = None
    st.session_state.results_signature = None

if run:
    try:
        with st.spinner("Running agricultural anomaly detection..."):
            labels, scores, coords, explained_var = run_isolation_forest(
                df, feature_cols, n_estimators, contamination, random_state
            )

            st.session_state.results = {
                "labels": labels,
                "scores": scores,
                "coords": coords,
                "explained_var": explained_var,
            }

            if compare_methods:
                statistical_labels, statistical_scores, z_scores = (
                    run_statistical_detector(
                        df,
                        feature_cols,
                        threshold=statistical_threshold,
                    )
                )
                st.session_state.statistical_results = {
                    "labels": statistical_labels,
                    "scores": statistical_scores,
                    "z_scores": z_scores,
                }
            else:
                st.session_state.statistical_results = None
            st.session_state.results_signature = run_signature
        st.toast("Detection complete!", icon="✅")
    except (InvalidDatasetError, ValueError) as error:
        st.session_state.results = None
        st.session_state.statistical_results = None
        st.session_state.results_signature = None
        st.error(f"Detection could not be run: {error}")

results = st.session_state.results

# --------------------------------------------------------------------------
# Compare anomaly detection methods
# --------------------------------------------------------------------------
statistical_results = st.session_state.get("statistical_results")

if statistical_results is not None:
    st.markdown("---")
    st.header("📊 Detection Method Comparison")

    isolation_labels = results["labels"]
    statistical_labels = statistical_results["labels"]
    if len(statistical_labels) != len(isolation_labels):
        st.error("The two methods produced results for different record counts. Run detection again.")
        st.stop()

    isolation_anomalies = int(np.sum(isolation_labels == -1))
    statistical_anomalies = int(np.sum(statistical_labels == -1))

    both_detected = int(np.sum((isolation_labels == -1) & (statistical_labels == -1)))
    only_isolation = int(np.sum((isolation_labels == -1) & (statistical_labels == 1)))
    only_statistical = int(np.sum((isolation_labels == 1) & (statistical_labels == -1)))
    both_normal = int(np.sum((isolation_labels == 1) & (statistical_labels == 1)))
    total_records = len(isolation_labels)

    col1, col2, col3 = st.columns(3)

    col1.metric("Isolation Forest Anomalies", isolation_anomalies)
    col2.metric("Statistical Anomalies", statistical_anomalies)
    col3.metric("Detected by Both", both_detected)

    comparison_df = pd.DataFrame({
        "Detection Method": [
            "Isolation Forest",
            "Statistical Detection",
        ],
        "Normal Records": [
            int(np.sum(isolation_labels == 1)),
            int(np.sum(statistical_labels == 1)),
        ],
        "Anomalies": [
            isolation_anomalies,
            statistical_anomalies,
        ],
    })

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True,
    )

    agreement = np.mean(isolation_labels == statistical_labels) * 100

    st.metric("Prediction Agreement", f"{agreement:.2f}%")

    st.markdown("### 🔎 Where the Methods Differ")

    st.write(f"**Only Isolation Forest flagged:** {only_isolation} records")
    st.write(f"**Only Statistical Detection flagged:** {only_statistical} records")

    st.caption(
        "The methods use different detection rules, so their predictions "
        "may differ. Agreement measures how often their classifications "
        "match; it does not establish which method is more accurate."
    )
    st.markdown("### 📋 Detection Agreement Analysis")

    agreement_df = pd.DataFrame({
        "Classification Group": [
            "Both detect anomaly",
            "Isolation Forest only",
            "Statistical detector only",
            "Both classify as normal",
        ],
        "Number of Records": [
            both_detected,
            only_isolation,
            only_statistical,
            both_normal,
        ],
        "Percentage": [
            both_detected / total_records * 100,
            only_isolation / total_records * 100,
            only_statistical / total_records * 100,
            both_normal / total_records * 100,
        ],
    })

    agreement_df["Percentage"] = agreement_df["Percentage"].map(
        lambda value: f"{value:.2f}%"
    )

    st.dataframe(
        agreement_df,
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "These groups describe agreement between the two detectors. "
        "They are not a true confusion matrix because verified anomaly "
        "labels are not available."
    )

if results is not None:
    st.markdown("---")
    st.subheader("📈 Statistical Threshold Sensitivity Analysis")
    try:
        sensitivity_df = calculate_threshold_sensitivity(df, feature_cols)
    except InvalidDatasetError as error:
        st.warning(f"Sensitivity analysis is unavailable: {error}")
    else:
        sensitivity_fig = px.line(
            sensitivity_df,
            x="Threshold",
            y="Anomaly Count",
            markers=True,
            title="Effect of Statistical Threshold on Anomaly Count",
            labels={
                "Threshold": "Absolute Z-score Threshold",
                "Anomaly Count": "Detected Anomalies",
            },
        )
        sensitivity_fig.update_layout(height=400)
        st.plotly_chart(sensitivity_fig, use_container_width=True)
        st.dataframe(
            sensitivity_df.round(2),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "This analysis shows how the detector's flag count changes across "
            "thresholds for the current dataset and selected features. It does "
            "not measure accuracy or identify the best threshold; verified "
            "ground-truth labels are not available."
        )

# ---- Tab 2: Detection Results -----------------------------------------------
with tab_results:
    if results is None:
        st.info("Click **🚀 Run Anomaly Detection** above to see results here.")
    else:
        labels = results["labels"]
        scores = results["scores"]
        n_outliers = int(np.sum(labels == -1))
        n_normal = int(np.sum(labels == 1))

        c1, c2, c3 = st.columns(3)
        c1.metric("Normal points", f"{n_normal:,}")
        c2.metric("Detected anomalies", f"{n_outliers:,}")
        c3.metric("Anomaly rate", f"{n_outliers / len(labels):.2%}")

        st.markdown("**Anomaly score distribution**")
        st.caption("More negative scores indicate stronger anomalies.")
        score_fig = px.histogram(
            x=scores,
            nbins=40,
            labels={"x": "Anomaly score"},
            color=(labels == -1),
            color_discrete_map={True: "#EF553B", False: "#636EFA"},
        )
        score_fig.update_layout(showlegend=False, height=350, margin=dict(t=10, b=10))
        st.plotly_chart(score_fig, use_container_width=True)
        st.markdown("---")
        st.subheader("🚨 Detected Agricultural Anomalies")

        anomaly_df = df.loc[labels == -1].copy()
        anomaly_df["Anomaly Score"] = scores[labels == -1]

        st.caption(
            "These records were flagged by Isolation Forest because "
            "their selected measurements appear unusual in this dataset."
        )

        st.dataframe(
            anomaly_df.sort_values("Anomaly Score"),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            label="⬇️ Download Anomaly Records",
            data=anomaly_df.to_csv(index=False),
            file_name="agricultural_anomalies.csv",
            mime="text/csv",
        )
        st.markdown("---")
        st.subheader("🔎 Investigate an Agricultural Anomaly")

        if anomaly_df.empty:
            st.success("No anomalies were detected with the current settings.")
        else:
            anomaly_indices = anomaly_df.index.tolist()

            selected_index = st.selectbox(
                "Select a flagged agricultural record",
                options=anomaly_indices,
                format_func=lambda idx: (
                    f"Record {idx + 1}"
                    + (
                        f" | Farm: {df.loc[idx, 'farm_id']}"
                        if "farm_id" in df.columns
                        else ""
                    )
                ),
            )

            selected_record = df.loc[selected_index]

            st.markdown("### 📋 Selected Record")
            st.dataframe(
                selected_record.astype("string").to_frame(name="Value"),
                use_container_width=True,
            )

            st.markdown("### 📊 Why Was This Record Flagged?")

            explanation_values = prepared_features
            explanation_z = calculate_z_scores(explanation_values)
            feature_comparison = pd.DataFrame({
                "Measurement": explanation_values.columns,
                "Value Used for Detection": explanation_values.loc[selected_index].to_numpy(),
                "Dataset Mean": explanation_values.mean().to_numpy(),
                "Dataset Median": explanation_values.median().to_numpy(),
                "Population Standard Deviation": explanation_values.std(ddof=0).to_numpy(),
                "Absolute Z-score": explanation_z.loc[selected_index].to_numpy(),
            })
            feature_comparison["Difference from Median"] = (
                feature_comparison["Value Used for Detection"] - feature_comparison["Dataset Median"]
            )
            deviation = feature_comparison["Absolute Z-score"]

            feature_comparison["Interpretation"] = np.select(
                [
                    deviation >= 2,
                    deviation >= 1,
                ],
                [
                    "🔴 Strong deviation (Z ≥ 2)",
                    "🟠 Moderate deviation (1 ≤ Z < 2)",
                ],
                default="🟢 Small deviation",
            )
            feature_comparison["Meets statistical threshold"] = (
                deviation >= statistical_threshold
            ) if compare_methods else (deviation >= 2.0)
            feature_comparison = feature_comparison.sort_values(
                "Absolute Z-score",
                ascending=False,
                na_position="last",
            )

            st.dataframe(
                feature_comparison.round(3),
                use_container_width=True,
                hide_index=True,
            )
            st.markdown("### 📈 Selected Anomaly vs Typical Values")

            chart_df = feature_comparison[
                ["Measurement", "Value Used for Detection", "Dataset Median"]
            ].melt(
                id_vars="Measurement",
                var_name="Value Type",
                value_name="Value",
            )

            comparison_fig = px.bar(
                chart_df,
                x="Measurement",
                y="Value",
                color="Value Type",
                barmode="group",
                title="Selected Measurements Compared with Dataset Medians",
                labels={
                    "Measurement": "Agricultural Measurement",
                    "Value": "Recorded Value",
                    "Value Type": "Comparison",
                },
                color_discrete_map={
                    "Value Used for Detection": "#EF553B",
                    "Dataset Median": "#636EFA",
                },
            )

            comparison_fig.update_layout(
                height=450,
                xaxis_tickangle=-35,
                margin=dict(t=60, b=100),
            )

            st.plotly_chart(
                comparison_fig,
                use_container_width=True,
            )

            st.caption(
                "The absolute Z-score uses the same dataset mean and population standard "
                "deviation as the statistical detector. The threshold column shows whether "
                "each feature alone meets the configured cutoff. Strong deviation means Z ≥ 2; "
                "moderate deviation means 1 ≤ Z < 2. The chart compares values with medians. "
                "Isolation Forest can flag "
                "unusual combinations even when individual measurements show small "
                "deviations. These results support investigation and do not diagnose "
                "crop disease."
            )

# ---- Tab 3: Visualization ---------------------------------------------------
with tab_viz:
    if results is None:
        st.info("Run the model first to view the PCA visualization.")
    else:
        coords = results["coords"]
        labels = results["labels"]
        var = results["explained_var"]

        plot_df = pd.DataFrame(coords, columns=["PC1", "PC2"])
        plot_df["Prediction"] = np.where(labels == -1, "Anomaly", "Normal")

        fig = px.scatter(
            plot_df,
            x="PC1",
            y="PC2",
            color="Prediction",
            color_discrete_map={"Normal": "#636EFA", "Anomaly": "#EF553B"},
            opacity=0.75,
            title="Isolation Forest results projected via PCA",
        )
        fig.update_traces(marker=dict(size=8, line=dict(width=0.5, color="white")))
        fig.update_layout(height=520, legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            f"PC1 explains {var[0]:.1%} of variance · PC2 explains {var[1]:.1%} of variance "
            f"(total: {sum(var):.1%}). This projection is for interpretation only and does not affect training."
        )

# ---- Tab 4: Export -----------------------------------------------------------
with tab_export:
    if results is None:
        st.info("Run the model first to export results.")
    else:
        export_df = df.copy()
        export_df["anomaly_score"] = results["scores"]
        export_df["prediction"] = np.where(results["labels"] == -1, "Anomaly", "Normal")

        st.dataframe(export_df.head(20), use_container_width=True)

        buffer = io.StringIO()
        export_df.to_csv(buffer, index=False)
        st.download_button(
            label="⬇️ Download results as CSV",
            data=buffer.getvalue(),
            file_name="anomaly_detection_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

# --------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------
st.markdown("---")
st.caption("Built with Streamlit, scikit-learn & Plotly · Isolation Forest anomaly detection demo")

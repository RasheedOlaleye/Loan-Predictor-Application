import json
from pathlib import Path

import pandas as pd
import streamlit as st

from sidebar import sidebar

sidebar()

st.title("📈 MLflow Experiment Dashboard")

st.markdown(
    "View the results of hyperparameter optimization and model training."
)

st.divider()

# ==========================================
# Top Metrics
# ==========================================

metrics_file = Path("reports/best_metrics.json")
params_file = Path("reports/best_parameters.json")

col1, col2 = st.columns(2)

with col1:

    if metrics_file.exists():

        metrics = json.loads(metrics_file.read_text())

        st.metric(
            "Best Accuracy",
            f"{metrics['accuracy']:.2%}",
        )

    else:

        st.warning("best_metrics.json not found.")

with col2:

    if params_file.exists():

        params = json.loads(params_file.read_text())

        st.metric(
            "Parameters",
            len(params),
        )

    else:

        st.warning("best_parameters.json not found.")

st.divider()

# ==========================================
# Best Parameters
# ==========================================

st.subheader("🏆 Best Hyperparameters")

if params_file.exists():

    params = json.loads(params_file.read_text())

    parameter_df = pd.DataFrame(
        {
            "Parameter": params.keys(),
            "Value": params.values(),
        }
    )

    st.dataframe(
        parameter_df,
        use_container_width=True,
        hide_index=True,
    )

else:

    st.warning("No parameter file found.")

st.divider()

# ==========================================
# Experiment History
# ==========================================

st.subheader("🧪 Experiment Results")

results_file = Path("reports/experiment_results.csv")

if results_file.exists():

    df = pd.read_csv(results_file)

    st.dataframe(
        df,
        use_container_width=True,
    )

else:

    st.warning("experiment_results.csv not found.")

st.divider()

# ==========================================
# Feature Importance
# ==========================================

st.subheader("📊 Feature Importance")

feature_plot = Path("reports/feature_importance.png")

if feature_plot.exists():

    st.image(
        str(feature_plot),
        use_container_width=True,
    )

else:

    st.warning("feature_importance.png not found.")

st.divider()

# ==========================================
# Confusion Matrix
# ==========================================

st.subheader("🎯 Confusion Matrix")

confusion = Path("reports/confusion_matrix.png")

if confusion.exists():

    st.image(
        str(confusion),
        use_container_width=True,
    )

else:

    st.warning("confusion_matrix.png not found.")

st.divider()

# ==========================================
# Classification Report
# ==========================================

st.subheader("📄 Classification Report")

report = Path("reports/classification_report.txt")

if report.exists():

    st.code(
        report.read_text(),
        language="text",
    )

else:

    st.warning("classification_report.txt not found.")
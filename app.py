"""Streamlit interface for the wine quality project.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from wine_quality.config.manager import ConfigurationManager
from wine_quality.pipeline.inference import WineFeatures, artifacts_available, predict
from wine_quality.utils.io import load_json

st.set_page_config(page_title="Wine Quality Predictor", page_icon="🍷", layout="wide")

# (min, max, default, step) per feature, used to build sensible input widgets.
FEATURE_RANGES = {
    "fixed_acidity": (4.0, 16.0, 8.3, 0.1),
    "volatile_acidity": (0.1, 1.6, 0.53, 0.01),
    "citric_acid": (0.0, 1.0, 0.27, 0.01),
    "residual_sugar": (0.5, 16.0, 2.5, 0.1),
    "chlorides": (0.01, 0.62, 0.09, 0.001),
    "free_sulfur_dioxide": (1.0, 72.0, 15.9, 1.0),
    "total_sulfur_dioxide": (6.0, 289.0, 46.5, 1.0),
    "density": (0.99, 1.01, 0.997, 0.0001),
    "pH": (2.7, 4.1, 3.31, 0.01),
    "sulphates": (0.3, 2.1, 0.66, 0.01),
    "alcohol": (8.0, 15.0, 10.4, 0.1),
}

FEATURE_LABELS = {
    "fixed_acidity": "Fixed Acidity",
    "volatile_acidity": "Volatile Acidity",
    "citric_acid": "Citric Acid",
    "residual_sugar": "Residual Sugar",
    "chlorides": "Chlorides",
    "free_sulfur_dioxide": "Free Sulfur Dioxide",
    "total_sulfur_dioxide": "Total Sulfur Dioxide",
    "density": "Density",
    "pH": "pH",
    "sulphates": "Sulphates",
    "alcohol": "Alcohol",
}


def render_missing_artifacts_notice() -> None:
    st.warning(
        "No trained model found yet. Run the training pipeline first:\n\n"
        "```\npython -m wine_quality.pipeline.training_pipeline\n```",
        icon="⚠️",
    )


def render_predict_tab() -> None:
    st.subheader("Predict a wine's quality score")
    st.caption("Enter the physicochemical properties of a red wine sample to predict its quality (0-10).")

    values = {}
    columns = st.columns(3)
    for i, (field, (lo, hi, default, step)) in enumerate(FEATURE_RANGES.items()):
        with columns[i % 3]:
            values[field] = st.number_input(
                FEATURE_LABELS[field], min_value=lo, max_value=hi, value=default, step=step
            )

    if st.button("Predict quality", type="primary", use_container_width=True):
        features = WineFeatures(**values)
        prediction = predict(features)

        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Predicted Quality", f"{prediction:.2f}")
        c2.metric("Rounded Score", round(prediction))


def render_insights_tab() -> None:
    st.subheader("Model insights")

    config_manager = ConfigurationManager()
    eval_config = config_manager.get_model_evaluation_config()

    metrics = load_json(eval_config.metric_file_name)
    m1, m2, m3 = st.columns(3)
    m1.metric("RMSE", f"{metrics['rmse']:.3f}")
    m2.metric("MAE", f"{metrics['mae']:.3f}")
    m3.metric("R²", f"{metrics['r2']:.3f}")

    st.markdown("#### Model parameters")
    st.json(config_manager.params.elastic_net.model_dump())

    from wine_quality.utils.io import load_object

    model = load_object(eval_config.model_path)
    feature_order = [col for col in config_manager.schema.columns if col != config_manager.schema.target_column]

    st.markdown("#### Feature coefficients (ElasticNet)")
    st.caption("How strongly each feature pulls the predicted quality up or down, holding others fixed.")
    coef_df = pd.DataFrame({"feature": feature_order, "coefficient": model.coef_}).sort_values(
        "coefficient", key=abs, ascending=False
    )
    fig = px.bar(coef_df, x="coefficient", y="feature", orientation="h", height=420)
    st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    st.title("🍷 Wine Quality Predictor")
    st.caption("ElasticNet regression over physicochemical wine properties, served through Streamlit.")

    if not artifacts_available():
        render_missing_artifacts_notice()
        return

    predict_tab, insights_tab = st.tabs(["Predict", "Insights"])
    with predict_tab:
        render_predict_tab()
    with insights_tab:
        render_insights_tab()


if __name__ == "__main__":
    main()

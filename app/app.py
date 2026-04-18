from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.features.engineering import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.models.predict import load_model, predict
from src.utils.explain import get_importance

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide",
)

st.title("🏠 House Price Prediction")
st.markdown(
    "Build accurate home price forecasts with a production-ready ML pipeline, explainable insights, and clean UI."
)

with st.sidebar:
    st.header("Model Info")
    st.write("- Multiple estimators trained")
    st.write("- Cross-validation and hyperparameter tuning")
    st.write("- Explainable feature importances")
    st.write("- API endpoint available at `/predict`")

model = None
try:
    model = load_model()
except Exception as exc:
    st.error(f"Unable to load model: {exc}")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Property details")
    sqft_living = st.number_input("Living area (sqft)", min_value=200.0, max_value=10000.0, value=1500.0)
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=0.5, max_value=10.0, value=2.0)
    floors = st.selectbox("Floors", options=[1.0, 1.5, 2.0, 2.5, 3.0], index=2)
    condition = st.slider("Condition", 1, 5, 3)
    grade = st.slider("Grade", 1, 13, 7)
    yr_built = st.slider("Year built", 1900, 2025, 2005)

with col2:
    st.subheader("Location & context")
    zipcode = st.selectbox("Zip code", options=[98101, 98102, 98103], index=0)
    latitude = st.number_input("Latitude", value=47.61, format="%.5f")
    longitude = st.number_input("Longitude", value=-122.33, format="%.5f")
    st.markdown("---")
    st.markdown("**How to use**")
    st.write("Adjust the home details and press Predict to see the estimated price and the most important features.")

input_payload = {
    "sqft_living": sqft_living,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "floors": floors,
    "condition": condition,
    "grade": grade,
    "yr_built": yr_built,
    "latitude": latitude,
    "longitude": longitude,
    "zipcode": zipcode,
}

if st.button("Predict"):
    if model is not None:
        try:
            predicted_price = predict(input_payload)
            st.success(f"Estimated Price: ${predicted_price:,.2f}")

            st.subheader("Feature importance")
            importance = get_importance(model, NUMERIC_FEATURES, CATEGORICAL_FEATURES)
            if importance:
                importance_series = sorted(importance.items(), key=lambda item: item[1], reverse=True)
                importance_df = {
                    "feature": [item[0] for item in importance_series],
                    "importance": [item[1] for item in importance_series],
                }
                st.bar_chart({row[0]: row[1] for row in importance_series[:8]})
            else:
                st.info("Model explainability is not available for this estimator.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
    else:
        st.error("Model is unavailable. Train the pipeline using `python src/train_model.py`.")

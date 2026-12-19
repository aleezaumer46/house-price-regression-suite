"""Local Streamlit dashboard for House Price Regression comparison."""

import json
import joblib
import pandas as pd
import streamlit as st

from house_price_models import ASSETS_DIR, METRICS_PATH, MODEL_PATH, MULTIPLE_FEATURES

st.set_page_config(page_title="House Price Regression Suite", page_icon="🏠", layout="wide")


def main() -> None:
    st.title("House Price Prediction — Regression Comparison")
    st.caption("Compares Simple Linear, Multiple Linear, and Polynomial Regression (deg 2 & 3) on Ames Housing data.")

    if not METRICS_PATH.exists() or not MODEL_PATH.exists():
        st.warning("Run `python house_price_models.py` first to generate artifacts.")
        return

    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    models = m["models"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Multiple Linear R²", f"{models['multiple_linear']['r2']:.4f}")
    c2.metric("Poly (deg=3) R²", f"{models['polynomial_deg3']['r2']:.4f}")
    c3.metric("Simple Linear R²", f"{models['simple_linear']['r2']:.4f}")
    c4.metric("Top Feature", m["top_correlated_feature"])

    st.subheader("Predict House SalePrice (Multiple Linear Model)")
    col1, col2, col3 = st.columns(3)
    with col1:
        qual = st.slider("Overall Quality (1-10)", 1, 10, 7)
        area = st.number_input("Living Area (GrLivArea sq ft)", 400, 4500, 1750, step=50)
    with col2:
        garage = st.slider("Garage Cars", 0, 4, 2)
        bsmt = st.number_input("Total Basement (sq ft)", 0, 3500, 950, step=50)
    with col3:
        baths = st.slider("Full Bathrooms", 0, 4, 2)
        year = st.number_input("Year Built", 1880, 2025, 2003, step=1)

    if st.button("Predict SalePrice", type="primary"):
        bundle = joblib.load(MODEL_PATH)
        row = pd.DataFrame(
            [{
                "OverallQual": qual,
                "GrLivArea": area,
                "GarageCars": garage,
                "TotalBsmtSF": bsmt,
                "FullBath": baths,
                "YearBuilt": year,
            }],
            columns=MULTIPLE_FEATURES,
        )
        pred = max(0.0, float(bundle["multi_model"].predict(row)[0]))
        st.success(f"Estimated SalePrice: **${pred:,.2f}**")

    p1, p2 = st.columns(2)
    if (ASSETS_DIR / "model_benchmark.png").exists():
        p1.image(str(ASSETS_DIR / "model_benchmark.png"), caption="Test R² Benchmark")
    if (ASSETS_DIR / "polynomial_comparison.png").exists():
        p2.image(str(ASSETS_DIR / "polynomial_comparison.png"), caption="Linear vs Polynomial Curves")
    if (ASSETS_DIR / "correlation_top_features.png").exists():
        st.image(str(ASSETS_DIR / "correlation_top_features.png"), caption="Top Correlations", width=720)


if __name__ == "__main__":
    main()

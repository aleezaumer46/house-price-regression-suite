"""Tests for Ames House Price Regression models and Streamlit app."""

from streamlit.testing.v1 import AppTest

from house_price_models import load_and_clean_housing_data, train_housing_models


def test_housing_cleaning_and_model_hierarchy():
    df = load_and_clean_housing_data()
    assert len(df) == 1458
    assert not df.isna().any().any()

    summary = train_housing_models(save_artifacts=False)
    models = summary["models"]
    assert models["multiple_linear"]["r2"] > models["simple_linear"]["r2"]
    assert models["multiple_linear"]["r2"] > 0.75
    assert models["polynomial_deg3"]["r2"] >= models["simple_linear"]["r2"]


def test_streamlit_app_predicts():
    at = AppTest.from_file("app.py").run(timeout=15)
    assert not at.exception
    btn = next(b for b in at.button if "Predict SalePrice" in b.label)
    btn.click().run(timeout=15)
    assert not at.exception
    assert any("Estimated SalePrice" in s.value for s in at.success)

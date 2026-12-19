"""House Price Prediction comparing Simple, Multiple, and Polynomial Regression."""

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "train (1).csv"
MODEL_PATH = PROJECT_ROOT / "house_price_models.pkl"
METRICS_PATH = PROJECT_ROOT / "metrics_summary.json"
ASSETS_DIR = PROJECT_ROOT / "assets"

MULTIPLE_FEATURES = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "YearBuilt",
]


def load_and_clean_housing_data(csv_path: Path | str = DATASET_PATH) -> pd.DataFrame:
    """Load Ames housing CSV, impute numeric medians/categorical modes, and trim extreme area outliers."""
    df = pd.read_csv(csv_path).copy()
    # Keep core numeric & key columns cleanly imputed
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include=["object", "string", "category"]).columns:
        if df[col].isna().any():
            df[col] = df[col].fillna("None")

    # Standard Ames Housing outlier filter (2 large-area low-price outliers > 4000 sq ft)
    if "GrLivArea" in df.columns and "SalePrice" in df.columns:
        df = df[~((df["GrLivArea"] > 4000) & (df["SalePrice"] < 300000))].reset_index(drop=True)
    return df


def _eval_regression(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "mse": round(float(mean_squared_error(y_true, y_pred)), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def train_housing_models(
    csv_path: Path | str = DATASET_PATH,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Train Simple, Multiple, and Polynomial (deg 2 & 3) Regression models and generate charts."""
    df = load_and_clean_housing_data(csv_path)
    num_df = df.select_dtypes(include=[np.number])
    corrs = num_df.corr()["SalePrice"].drop("SalePrice", errors="ignore").drop("Id", errors="ignore")
    top_feature = str(corrs.abs().idxmax())

    y = df["SalePrice"]
    X_full = df[MULTIPLE_FEATURES]
    X_train_m, X_test_m, y_train, y_test = train_test_split(X_full, y, test_size=0.2, random_state=42)

    X_train_s = X_train_m[[top_feature]]
    X_test_s = X_test_m[[top_feature]]

    simple_model = LinearRegression().fit(X_train_s, y_train)
    multi_model = LinearRegression().fit(X_train_m, y_train)
    poly2_model = Pipeline(
        [("poly", PolynomialFeatures(degree=2, include_bias=False)), ("reg", LinearRegression())]
    ).fit(X_train_s, y_train)
    poly3_model = Pipeline(
        [("poly", PolynomialFeatures(degree=3, include_bias=False)), ("reg", LinearRegression())]
    ).fit(X_train_s, y_train)

    results = {
        "simple_linear": _eval_regression(y_test, simple_model.predict(X_test_s)),
        "multiple_linear": _eval_regression(y_test, multi_model.predict(X_test_m)),
        "polynomial_deg2": _eval_regression(y_test, poly2_model.predict(X_test_s)),
        "polynomial_deg3": _eval_regression(y_test, poly3_model.predict(X_test_s)),
    }

    summary = {
        "rows_cleaned": int(len(df)),
        "top_correlated_feature": top_feature,
        "top_correlation": round(float(corrs[top_feature]), 4),
        "multiple_features": MULTIPLE_FEATURES,
        "multiple_coefficients": {c: round(float(w), 2) for c, w in zip(MULTIPLE_FEATURES, multi_model.coef_)},
        "models": results,
        "top_10_correlations": {str(k): round(float(v), 4) for k, v in corrs.sort_values(ascending=False).head(10).items()},
    }

    if save_artifacts:
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "simple_model": simple_model,
                "multi_model": multi_model,
                "poly2_model": poly2_model,
                "poly3_model": poly3_model,
                "top_feature": top_feature,
                "multiple_features": MULTIPLE_FEATURES,
            },
            MODEL_PATH,
            compress=3,
        )
        METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # 1. Top correlated features bar chart
        top_corr_items = corrs.sort_values(ascending=False).head(8)
        fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=150)
        ax.barh(top_corr_items.index[::-1], top_corr_items.values[::-1], color="#0284c7")
        ax.set_title("Top Numeric Features Correlated with SalePrice")
        ax.set_xlabel("Pearson Correlation")
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(ASSETS_DIR / "correlation_top_features.png")
        plt.close(fig)

        # 2. Linear vs Poly-2 vs Poly-3 curve on top feature
        grid_vals = np.linspace(float(df[top_feature].min()), float(df[top_feature].max()), 200)
        grid_df = pd.DataFrame({top_feature: grid_vals})
        fig, ax = plt.subplots(figsize=(8.2, 4.5), dpi=150)
        ax.scatter(df[top_feature], y, alpha=0.3, s=20, color="#64748b", label="Actual Houses")
        ax.plot(grid_vals, simple_model.predict(grid_df), "--", color="#ef4444", lw=2.0, label="Simple Linear")
        ax.plot(grid_vals, poly2_model.predict(grid_df), "-", color="#2563eb", lw=2.2, label="Polynomial (deg=2)")
        ax.plot(grid_vals, poly3_model.predict(grid_df), "-", color="#059669", lw=2.2, label="Polynomial (deg=3)")
        ax.set_title(f"House SalePrice vs {top_feature}: Linear vs Polynomial")
        ax.set_xlabel(top_feature)
        ax.set_ylabel("SalePrice ($)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(ASSETS_DIR / "polynomial_comparison.png")
        plt.close(fig)

        # 3. R² benchmark bar chart across all 4 models
        fig, ax = plt.subplots(figsize=(7.8, 4.2), dpi=150)
        names = ["Simple Linear", "Multiple Linear", "Poly (deg=2)", "Poly (deg=3)"]
        r2_vals = [
            results["simple_linear"]["r2"],
            results["multiple_linear"]["r2"],
            results["polynomial_deg2"]["r2"],
            results["polynomial_deg3"]["r2"],
        ]
        bars = ax.bar(names, r2_vals, color=["#64748b", "#059669", "#2563eb", "#7c3aed"])
        ax.set_ylim(0, 1.0)
        ax.set_title("House Price Regression Comparison (Test R² Score)")
        for bar, val in zip(bars, r2_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.4f}", ha="center", fontweight="bold")
        fig.tight_layout()
        fig.savefig(ASSETS_DIR / "model_benchmark.png")
        plt.close(fig)

    return summary


if __name__ == "__main__":
    print(json.dumps(train_housing_models(save_artifacts=True), indent=2))

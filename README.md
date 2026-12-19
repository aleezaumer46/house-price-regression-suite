# House Price Prediction (Regression Comparison Suite)

A regression comparison project on the Ames Housing dataset (`train (1).csv`, `1,458` cleaned records) comparing **Simple Linear**, **Multiple Linear**, and **Polynomial Regression (degrees 2 & 3)**.

## Visual Benchmarks

![Model Benchmark](assets/model_benchmark.png)
![Polynomial Comparison](assets/polynomial_comparison.png)
![Top Correlations](assets/correlation_top_features.png)

## Hold-Out Test Metrics (80/20 Split)

| Model | Features | MAE | R² Score |
| :--- | :--- | :---: | :---: |
| Simple Linear Regression | `OverallQual` | `$31,130.11` | `0.7010` |
| Polynomial Regression (`deg=2`) | `OverallQual` | `$28,568.02` | `0.7383` |
| Polynomial Regression (`deg=3`) | `OverallQual` | `$28,258.29` | `0.7456` |
| **Multiple Linear Regression** | 6 structural/quality features | **`$24,361.23`** | **`0.8166`** |

## Running Locally

```bash
pip install -r requirements.txt
python house_price_models.py
streamlit run app.py
pytest -v
```

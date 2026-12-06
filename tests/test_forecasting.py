import pandas as pd
import numpy as np
from src.forecasting import prepare_series, inventory_recommendation, evaluate_model

def test_prepare_series_fills_missing_days():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-01", "2025-01-03"]),
        "sales": [10, 14]
    })
    result = prepare_series(df)
    assert len(result) == 3
    assert result.isna().sum() == 0

def test_inventory_recommendation():
    stock, reorder = inventory_recommendation([10, 10, 10], 5, 2)
    assert stock == 70
    assert reorder == 70

def test_evaluation_returns_metrics():
    result = evaluate_model(pd.Series(np.arange(1, 80, dtype=float)))
    assert "mae" in result and "rmse" in result and "mape" in result

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

def load_data(path):
    df = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "product", "sales"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
    df = df.dropna(subset=["date", "product", "sales"])
    df["sales"] = df["sales"].clip(lower=0)
    return df.sort_values(["product", "date"])

def prepare_series(product_df):
    daily = (product_df.groupby("date", as_index=True)["sales"].sum()
             .sort_index().asfreq("D"))
    daily = daily.interpolate(method="time").ffill().bfill()
    return daily.astype(float)

def _make_sequences(values, lookback=14):
    X, y = [], []
    for i in range(lookback, len(values)):
        X.append(values[i-lookback:i, 0])
        y.append(values[i, 0])
    return np.asarray(X), np.asarray(y)

def _naive_forecast(series, horizon):
    # Robust fallback for machines without TensorFlow: repeats recent weekly pattern.
    vals = np.asarray(series, dtype=float)
    window = vals[-min(14, len(vals)):]
    if len(window) == 0:
        return np.zeros(horizon)
    base = np.resize(window, horizon)
    trend = np.linspace(0, (np.mean(window[-7:]) - np.mean(window[:7])) * 0.15, horizon)
    return np.maximum(0, base + trend)

def train_and_forecast(series, horizon):
    values = series.values.reshape(-1, 1)
    if len(values) < 45:
        return _naive_forecast(series, horizon), "weekly-pattern baseline (short history)"
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)
    lookback = 14
    X, y = _make_sequences(scaled, lookback)
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping
        model = Sequential([
            LSTM(32, input_shape=(lookback, 1), return_sequences=True),
            Dropout(0.15),
            LSTM(16),
            Dense(1)
        ])
        model.compile(optimizer="adam", loss="mse")
        model.fit(X.reshape(-1, lookback, 1), y, epochs=18, batch_size=16,
                  validation_split=0.1, callbacks=[EarlyStopping(patience=3, restore_best_weights=True)],
                  verbose=0, shuffle=False)
        window = scaled[-lookback:].reshape(1, lookback, 1)
        predictions = []
        for _ in range(horizon):
            pred = float(model.predict(window, verbose=0)[0, 0])
            predictions.append(pred)
            window = np.concatenate([window[:, 1:, :], np.array([[[pred]]])], axis=1)
        result = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()
        return np.maximum(0, result), "LSTM neural network"
    except (ImportError, ModuleNotFoundError):
        return _naive_forecast(series, horizon), "weekly-pattern baseline (TensorFlow unavailable)"

def evaluate_model(series):
    values = np.asarray(series, dtype=float)
    test_size = min(14, max(7, len(values)//5))
    if len(values) <= test_size + 14:
        return {"mae": 0.0, "rmse": 0.0, "mape": None}
    train, actual = values[:-test_size], values[-test_size:]
    pred = _naive_forecast(train, test_size)
    mae = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    nonzero = actual != 0
    mape = float(np.mean(np.abs((actual[nonzero] - pred[nonzero]) / actual[nonzero])) * 100) if nonzero.any() else None
    return {"mae": float(mae), "rmse": float(rmse), "mape": mape}

def inventory_recommendation(forecast, lead_time, safety_days):
    daily = np.asarray(forecast, dtype=float)
    avg = float(np.mean(daily)) if len(daily) else 0.0
    recommended = int(np.ceil(avg * (lead_time + safety_days)))
    reorder_point = int(np.ceil(avg * lead_time + avg * safety_days))
    return recommended, reorder_point

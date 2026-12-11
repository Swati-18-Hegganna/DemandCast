# DemandCast – Multi-Horizon Demand Forecasting & Inventory Intelligence

A beginner-friendly Python project that analyzes historical daily sales, forecasts future demand, estimates inventory needs, and displays results in an interactive Streamlit dashboard.

## Features
- Historical sales dataset with multiple products
- Data cleaning, missing-date handling, and preprocessing
- Multi-horizon demand forecasts (7–60 days)
- LSTM forecasting model using TensorFlow/Keras
- Weekly-pattern baseline fallback if TensorFlow is unavailable
- Interactive sales and forecast charts
- Suggested stock and reorder-point calculations
- MAE, RMSE, and MAPE evaluation metrics

## Folder structure
```text
DemandCast/
├── app.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
├── data/
│   └── historical_sales.csv
├── src/
│   ├── __init__.py
│   └── forecasting.py
└── tests/
    └── test_forecasting.py
```

## Setup (Windows PowerShell, VS Code terminal)
1. Extract the ZIP file.
2. Open the `DemandCast` folder in VS Code.
3. Create a virtual environment:
   ```powershell
   py -m venv .venv
   ```
4. Activate it:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate again.
5. Install dependencies:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. Start the dashboard:
   ```powershell
   streamlit run app.py
   ```
7. Open the local URL printed in the terminal (normally `http://localhost:8501`).

> TensorFlow installation can take time and requires a compatible Python version. If TensorFlow is unavailable, the application uses its documented weekly-pattern baseline so the dashboard can still run. The model label in the dashboard identifies which approach was used.

## Dataset
`data/historical_sales.csv` is a synthetic demonstration dataset generated for this project. It contains daily sales for several sample products. Replace it with a properly licensed real dataset for a real deployment. Required columns: `date`, `product`, `sales`.

## Run tests
```powershell
python -m pytest
```

## Important note
This is an educational forecasting prototype, not a guaranteed purchasing system. Forecasts are estimates and should be checked against promotions, holidays, supplier delays, and business context.

## Live Demo
https://demandcast-kjegil8flcercjxndrulck.streamlit.app/

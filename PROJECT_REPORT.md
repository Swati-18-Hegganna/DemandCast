# Project Report: DemandCast

## 1. Introduction
Retailers need to estimate future product demand to plan stock levels. Too much inventory can increase holding costs, while too little can cause missed sales. DemandCast is a forecasting and inventory-intelligence prototype that uses historical daily sales to estimate upcoming demand.

## 2. Problem statement
Manual demand estimation can be inconsistent and may not reveal trends in historical sales. A simple, accessible system is needed to clean sales history, forecast demand over a selected horizon, visualize the estimate, and provide a basic stock-planning suggestion.

## 3. Objectives
1. Prepare and analyze historical daily sales data.
2. Forecast demand for a user-selected future horizon using an LSTM time-series model.
3. Present forecast accuracy and inventory planning indicators in an interactive dashboard.

## 4. Technology stack
- Python: application logic
- Pandas and NumPy: data processing
- TensorFlow/Keras: LSTM model
- Scikit-learn: scaling and evaluation metrics
- Matplotlib: charts
- Streamlit: interactive web dashboard

## 5. Methodology
1. Load historical sales data.
2. Validate required columns and remove invalid records.
3. Sort sales chronologically and fill missing daily observations.
4. Scale the time series and create fixed-length sequences.
5. Train an LSTM network and recursively forecast the requested horizon.
6. Estimate stock for supplier lead time plus safety days.
7. Evaluate historical predictions using MAE, RMSE, and MAPE.
8. Display results in the dashboard.

## 6. System architecture
```text
Historical CSV
     |
     v
Data validation and preprocessing
     |
     v
Time-series sequence creation
     |
     v
LSTM forecasting model
     |
     +------> Future demand forecast
     |                 |
     v                 v
Evaluation metrics   Inventory calculation
     |                 |
     +--------+--------+
              |
              v
       Streamlit dashboard
```

## 7. Main modules
- Data module: stores sample daily sales.
- Preprocessing module: validates, sorts, and fills the time series.
- Forecasting module: trains LSTM and generates future estimates.
- Inventory module: calculates suggested stock and reorder point.
- Dashboard module: displays charts, settings, metrics, and tabular output.

## 8. Evaluation
The prototype reports:
- MAE: average absolute prediction error.
- RMSE: square-root of average squared prediction error; gives more weight to larger errors.
- MAPE: average percentage error for non-zero actual values.

The current evaluation uses a chronological holdout and a simple baseline to provide a transparent reference. For a formal study, compare LSTM and baseline on the same holdout and report the exact experiment settings.

## 9. Expected outcomes
- A clean historical sales view.
- A forecast for the selected number of days.
- Visual comparison of recent sales and future demand.
- Suggested inventory quantity and reorder point.
- Forecast evaluation metrics.

## 10. Limitations and future enhancement
The included dataset is synthetic, and the prototype does not yet incorporate price, promotions, holidays, weather, or supplier uncertainty. Future work can use a verified real dataset, add external variables, compare several forecasting models, and include product-level stock-on-hand data.

## 11. Conclusion
DemandCast demonstrates an end-to-end demand forecasting workflow, from historical data preparation to an interactive forecast and inventory-planning dashboard. It provides a foundation for further experimentation with real retail data.

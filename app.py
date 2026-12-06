
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="DemandCast",
    page_icon="📊",
    layout="wide"
)

st.title("📊 DemandCast")
st.subheader("AI-Based Demand Forecasting & Inventory Intelligence")

st.divider()

# --------------------------------
# LOAD DATASET
# --------------------------------

DATA_PATH = Path(__file__).parent / "data" / "historical_sales.csv"

try:
    df = pd.read_csv(DATA_PATH)

    required_columns = {"date", "product", "sales"}

    if not required_columns.issubset(df.columns):
        st.error("Dataset must contain date, product and sales columns.")
        st.stop()

    df["date"] = pd.to_datetime(df["date"])
    df["product"] = df["product"].astype(str)
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
    df = df.dropna(subset=["date", "product", "sales"])

except FileNotFoundError:
    st.error("historical_sales.csv not found inside the data folder.")
    st.stop()

except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# --------------------------------
# PRODUCT SEARCH
# --------------------------------

st.header("🔍 Search and Select Product")

products = sorted(df["product"].unique().tolist())

search_text = st.text_input(
    "Search product",
    placeholder="Type Laptop, Tea, Rice, Mobile Phone..."
)

if search_text.strip():
    matching_products = [
        p for p in products
        if search_text.lower() in p.lower()
    ]
else:
    matching_products = products

if not matching_products:
    st.warning("No matching products found.")
    st.stop()

selected_product = st.selectbox(
    "Choose your product",
    matching_products
)

product_data = df[
    df["product"] == selected_product
].copy()

product_data = product_data.sort_values("date")

# --------------------------------
# DATE RANGE FILTER
# --------------------------------

st.divider()
st.header("📅 Date Range Filter")

min_date = product_data["date"].min().date()
max_date = product_data["date"].max().date()

selected_dates = st.date_input(
    "Select sales date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:

    start_date, end_date = selected_dates

    if start_date > end_date:
        st.error("Start date cannot be after end date.")
        st.stop()

    product_data = product_data[
        (product_data["date"].dt.date >= start_date) &
        (product_data["date"].dt.date <= end_date)
    ].copy()

elif isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 1:
    st.info("Please select both start and end dates.")
    st.stop()

if product_data.empty:
    st.warning("No sales data available for this date range.")
    st.stop()

# --------------------------------
# PRODUCT INFORMATION
# --------------------------------

st.divider()
st.header(f"📦 Sales Overview: {selected_product}")

col1, col2, col3, col4 = st.columns(4)

total_sales = product_data["sales"].sum()
average_sales = product_data["sales"].mean()
highest_sales = product_data["sales"].max()
lowest_sales = product_data["sales"].min()

col1.metric("Total Sales", f"{total_sales:,.0f}")
col2.metric("Average Daily Sales", f"{average_sales:,.2f}")
col3.metric("Highest Sales", f"{highest_sales:,.0f}")
col4.metric("Lowest Sales", f"{lowest_sales:,.0f}")

# --------------------------------
# BUSINESS SALES ANALYSIS
# --------------------------------

st.divider()
st.header("📊 Business Sales Analysis")

# Monthly sales analysis for selected product
st.subheader("📅 Monthly Sales Analysis")

monthly_data = (
    product_data
    .set_index("date")["sales"]
    .resample("ME")
    .sum()
    .reset_index()
)

monthly_data.columns = ["Month", "Total Sales"]

if not monthly_data.empty:

    fig_month, ax_month = plt.subplots(figsize=(12, 4))

    ax_month.bar(
        monthly_data["Month"].dt.strftime("%b %Y"),
        monthly_data["Total Sales"]
    )

    ax_month.set_title(
        f"Monthly Sales - {selected_product}"
    )
    ax_month.set_xlabel("Month")
    ax_month.set_ylabel("Total Sales")
    ax_month.tick_params(axis="x", rotation=45)
    ax_month.grid(axis="y")

    st.pyplot(fig_month)
    plt.close(fig_month)

    st.dataframe(
        monthly_data,
        use_container_width=True,
        hide_index=True
    )

# Year-wise sales comparison
st.subheader("📆 Year-wise Sales Comparison")

yearly_data = (
    product_data
    .groupby(product_data["date"].dt.year)["sales"]
    .sum()
    .reset_index()
)

yearly_data.columns = ["Year", "Total Sales"]

fig_year, ax_year = plt.subplots(figsize=(10, 4))

ax_year.bar(
    yearly_data["Year"].astype(str),
    yearly_data["Total Sales"]
)

ax_year.set_title(
    f"Year-wise Sales - {selected_product}"
)
ax_year.set_xlabel("Year")
ax_year.set_ylabel("Total Sales")
ax_year.grid(axis="y")

st.pyplot(fig_year)
plt.close(fig_year)

st.dataframe(
    yearly_data,
    use_container_width=True,
    hide_index=True
)

# Best and lowest selling products
st.divider()
st.subheader("🏆 Product Performance Analysis")

product_ranking = (
    df.groupby("product")["sales"]
    .sum()
    .sort_values(ascending=False)
)

best_product = product_ranking.index[0]
lowest_product = product_ranking.index[-1]

col1, col2 = st.columns(2)

col1.metric(
    "🏆 Best-selling Product",
    best_product,
    f"{product_ranking.iloc[0]:,.0f} units"
)

col2.metric(
    "📉 Lowest-selling Product",
    lowest_product,
    f"{product_ranking.iloc[-1]:,.0f} units"
)

st.subheader("All Products Sales Ranking")

ranking_df = product_ranking.reset_index()
ranking_df.columns = ["Product", "Total Sales"]

st.dataframe(
    ranking_df,
    use_container_width=True,
    hide_index=True
)

# --------------------------------
# HISTORICAL SALES CHART
# --------------------------------

st.divider()
st.header("📈 Historical Sales Analysis")

fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(
    product_data["date"],
    product_data["sales"],
    marker=".",
    label="Daily Sales"
)

ax.set_xlabel("Date")
ax.set_ylabel("Sales Units")
ax.set_title(f"Sales History - {selected_product}")
ax.grid(True)
ax.legend()

st.pyplot(fig)
plt.close(fig)

# --------------------------------
# 7-DAY FORECAST
# --------------------------------

st.divider()
st.header("🔮 7-Day Demand Forecast")

daily_sales = product_data.sort_values("date")["sales"].tail(7)

if len(daily_sales) > 0:

    forecast_value = daily_sales.mean()

    last_date = product_data["date"].max()

    forecast_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=7,
        freq="D"
    )

    forecast_df = pd.DataFrame({
        "Date": forecast_dates,
        "Predicted Sales": [
            round(forecast_value, 2)
        ] * 7
    })

    st.dataframe(
        forecast_df,
        use_container_width=True,
        hide_index=True
    )

    fig2, ax2 = plt.subplots(figsize=(12, 4))

    ax2.plot(
        forecast_df["Date"],
        forecast_df["Predicted Sales"],
        marker="o",
        label="Predicted Sales"
    )

    ax2.set_title(f"7-Day Forecast - {selected_product}")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Predicted Sales")
    ax2.grid(True)
    ax2.legend()

    st.pyplot(fig2)
    plt.close(fig2)

    st.info(
        "Forecast method: Average of the latest 7 available daily sales records. "
        "This is a baseline forecast, not an LSTM prediction."
    )

# --------------------------------
# FORECAST ACCURACY EVALUATION
# --------------------------------

st.divider()
st.header("🎯 Forecast Accuracy Evaluation")

evaluation_data = product_data.sort_values("date").copy()

if len(evaluation_data) >= 14:

    # Use the last 7 days as test data
    training_data = evaluation_data.iloc[:-7]
    actual_data = evaluation_data.iloc[-7:]

    # Predict using the average of the previous 7 days
    predicted_value = training_data["sales"].tail(7).mean()

    actual_values = actual_data["sales"].to_numpy()
    predicted_values = [predicted_value] * len(actual_values)

    errors = actual_values - predicted_values

    # Mean Absolute Error
    mae = abs(errors).mean()

    # Root Mean Squared Error
    rmse = (errors ** 2).mean() ** 0.5

    # Mean Absolute Percentage Error
    nonzero_actual = actual_values != 0

    if nonzero_actual.any():
        mape = (
            abs(errors[nonzero_actual] /
                actual_values[nonzero_actual]).mean()
        ) * 100
    else:
        mape = None

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{mae:.2f}")
    col2.metric("RMSE", f"{rmse:.2f}")

    if mape is not None:
        col3.metric("MAPE", f"{mape:.2f}%")
    else:
        col3.metric("MAPE", "Not available")

    st.write("### Actual vs Predicted Sales")

    comparison_df = pd.DataFrame({
        "Date": actual_data["date"].values,
        "Actual Sales": actual_values,
        "Predicted Sales": predicted_values
    })

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Evaluation uses the last 7 selected days as test data "
        "and the previous 7 days to calculate the baseline prediction."
    )

else:
    st.warning(
        "At least 14 days of sales data are required "
        "to evaluate forecast accuracy."
    )

# --------------------------------
# INVENTORY RECOMMENDATION
# --------------------------------

st.divider()
st.header("📦 Inventory Recommendation")

if len(daily_sales) > 0:

    recommended_stock = round(forecast_value * 7)

    st.metric(
        "Suggested Stock for Next 7 Days",
        f"{recommended_stock} units"
    )

    st.caption(
        "This is an estimated demand quantity, not a live stock-level alert."
    )

# --------------------------------
# INVENTORY ALERT SYSTEM
# --------------------------------

st.subheader("🚨 Inventory Stock Alert")

current_stock = st.number_input(
    "Enter Current Available Stock",
    min_value=0,
    value=100,
    step=10
)

required_stock = recommended_stock

col1, col2 = st.columns(2)

col1.metric("Current Available Stock", current_stock)
col2.metric("Expected 7-Day Demand", required_stock)

if current_stock < required_stock:
    shortage = required_stock - current_stock

    st.error(
        f"⚠️ Low Stock Alert! You need approximately "
        f"{shortage} more units of {selected_product}."
    )

elif current_stock <= required_stock * 1.2:
    st.warning(
        f"Stock is getting low for {selected_product}. "
        "Consider restocking soon."
    )

else:
    st.success(
        f"Stock level is sufficient for {selected_product}."
    )

st.write(
    f"Suggested replenishment: "
    f"{max(0, required_stock - current_stock)} units"
)

# --------------------------------
# PRODUCT COMPARISON DASHBOARD
# --------------------------------

st.divider()
st.header("📊 Product Comparison Dashboard")

st.write("Compare the sales performance of multiple products.")

comparison_products = st.multiselect(
    "Select products to compare",
    options=products,
    default=[selected_product]
)

if comparison_products:

    comparison_data = df[
        df["product"].isin(comparison_products)
    ].copy()

    # Apply selected date range
    if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
        comparison_data = comparison_data[
            (comparison_data["date"].dt.date >= start_date) &
            (comparison_data["date"].dt.date <= end_date)
        ]

    comparison_summary = (
        comparison_data.groupby("product")["sales"]
        .agg(["sum", "mean", "max"])
        .reset_index()
    )

    comparison_summary.columns = [
        "Product",
        "Total Sales",
        "Average Daily Sales",
        "Highest Daily Sales"
    ]

    st.subheader("Product Sales Comparison")

    st.dataframe(
        comparison_summary,
        use_container_width=True,
        hide_index=True
    )

    # Comparison chart
    fig_compare, ax_compare = plt.subplots(figsize=(11, 5))

    ax_compare.bar(
        comparison_summary["Product"],
        comparison_summary["Total Sales"]
    )

    ax_compare.set_title("Total Sales Comparison")
    ax_compare.set_xlabel("Products")
    ax_compare.set_ylabel("Total Sales")
    ax_compare.tick_params(axis="x", rotation=30)
    ax_compare.grid(axis="y")

    st.pyplot(fig_compare)
    plt.close(fig_compare)

else:
    st.info("Select at least one product to compare.")

# --------------------------------
# DOWNLOAD REPORT
# --------------------------------

st.divider()
st.header("📥 Download Sales Report")

report = product_data.copy()

csv_data = report.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Sales Report (CSV)",
    data=csv_data,
    file_name=f"{selected_product}_sales_report.csv",
    mime="text/csv"
)

forecast_csv = forecast_df.to_csv(index=False).encode("utf-8") if len(daily_sales) > 0 else None

if forecast_csv is not None:
    st.download_button(
        label="Download Forecast Report (CSV)",
        data=forecast_csv,
        file_name=f"{selected_product}_forecast_report.csv",
        mime="text/csv"
    )

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "DemandCast | Demand Forecasting & Inventory Intelligence"
)

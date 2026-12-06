
import pandas as pd
import numpy as np
from pathlib import Path

# Generate reproducible sample data
np.random.seed(42)

# 50 products
products = [
    "Laptop", "Mobile Phone", "Headphones", "Keyboard", "Mouse",
    "Monitor", "Printer", "Tablet", "Smart Watch", "Speaker",
    "USB Cable", "Power Bank", "Webcam", "Router", "SSD",
    "Hard Disk", "Microphone", "Camera", "Charger", "Earbuds",
    "Office Chair", "Desk Lamp", "Water Bottle", "Backpack", "Notebook",
    "Pen", "Calculator", "Shoes", "T-Shirt", "Jeans",
    "Jacket", "Socks", "Cap", "Watch", "Sunglasses",
    "Rice", "Cooking Oil", "Sugar", "Coffee", "Tea",
    "Biscuits", "Milk", "Juice", "Soap", "Shampoo",
    "Toothpaste", "Detergent", "Towel", "Pillow", "Bedsheet"
]

# One year of sample sales
dates = pd.date_range(
    start="2000-01-01",
    end="2026-12-31",
    freq="D"
)

records = []

for product in products:
    base_sales = np.random.randint(20, 100)

    for day, date in enumerate(dates):
        weekly_effect = 10 * np.sin(2 * np.pi * day / 7)
        random_effect = np.random.normal(0, 8)

        sales = max(
            0,
            int(base_sales + weekly_effect + random_effect)
        )

        records.append({
            "date": date,
            "product": product,
            "sales": sales
        })

# Create DataFrame
df = pd.DataFrame(records)

# Save in the project's data folder
project_folder = Path(__file__).resolve().parent.parent
data_folder = project_folder / "data"
data_folder.mkdir(parents=True, exist_ok=True)

output_file = data_folder / "historical_sales.csv"
df.to_csv(output_file, index=False)

print("Dataset generated successfully!")
print("Total products:", df["product"].nunique())
print("Total records:", len(df))
print("Saved at:", output_file)

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "Dataset Files" / "Data.csv"

df = pd.read_csv(DATA_PATH)

target_column = "TARGET(PRICE_IN_LACS)"
labeled_prices = df[target_column].dropna()

print(df.head())
print("Dataset shape:", df.shape)
print(df.dtypes)
print(df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())
print(df.describe(include="all"))

print("Rows with known prices:", len(labeled_prices))
print("Rows with missing prices:", df[target_column].isna().sum())
print(labeled_prices.describe())

labeled_prices.hist(bins=50)
plt.title("Distribution of Property Prices")
plt.xlabel("Price (in lacs)")
plt.ylabel("Number of listings")
plt.show()
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


# 1. Load the dataset
project_dir = Path(__file__).resolve().parent.parent
data_path = project_dir / 'Dataset Files' / 'Data.csv'

df = pd.read_csv(data_path)

target_column = "TARGET(PRICE_IN_LACS)"

if target_column not in df.columns:
    raise ValueError(
        f"Target column '{target_column}' was not found. "
        f"Available columns: {df.columns.tolist()}"
    )


# 2. Clean the dataset
df = df.drop_duplicates().copy()
df = df.dropna(subset=[target_column]).copy()
df = df[df[target_column] > 0].copy()

print("First five rows:")
print(df.head())

print("\nDataset shape:", df.shape)
print("\nColumn names and data types:")
print(df.dtypes)

print("\nMissing values in each column:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nSummary statistics:")
print(df.describe(include="all"))

print("\nProperty price statistics:")
print(df[target_column].describe())


# 3. Visualize the data
numeric_columns = df.select_dtypes(include="number").columns.tolist()
categorical_columns = df.select_dtypes(
    exclude="number"
).columns.tolist()


# 3a. Histograms for numeric columns
if numeric_columns:
    df[numeric_columns].hist(
        figsize=(14, 10),
        bins=30,
        edgecolor="black",
    )
    plt.suptitle("Distributions of Numeric Features")
    plt.tight_layout()
    plt.show()


# 3b. Box plots for numeric columns
for column in numeric_columns:
    if column == "UNDER_CONSTRUCTION":
        continue

    plt.figure(figsize=(8, 4))
    plt.boxplot(df[column].dropna(), vert=False)
    plt.title(f"Box Plot: {column}")
    plt.xlabel(column)
    plt.tight_layout()
    plt.show()


# 3c. Bar chart for the UNDER_CONSTRUCTION column
if "UNDER_CONSTRUCTION" in df.columns:
    construction_counts = (
        df["UNDER_CONSTRUCTION"]
        .value_counts()
        .sort_index()
    )

    construction_counts.plot(
        kind="bar",
        figsize=(7, 5),
        color="steelblue",
        title="Property Listings by Construction Status",
    )
    plt.xlabel("Under construction (0 = No, 1 = Yes)")
    plt.ylabel("Number of listings")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()


# 3d. Bar chart: average price by the first categorical column
if categorical_columns:
    category_column = categorical_columns[0]

    average_price = (
        df.groupby(category_column, dropna=False)[target_column]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    average_price.plot(
        kind="bar",
        figsize=(10, 5),
        color="steelblue",
    )
    plt.title(
        f"Average Property Price by {category_column} (Top 10)"
    )
    plt.ylabel("Average price (lacs)")
    plt.xlabel(category_column)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()
else:
    print("\nNo categorical columns available for the bar chart.")


# 3e. Scatter plot: price against the SQUARE_FT feature
if "SQUARE_FT" in df.columns:
    feature_column = "SQUARE_FT"

    plt.figure(figsize=(7, 5))
    plt.scatter(
        df[feature_column],
        df[target_column],
        alpha=0.5,
    )
    plt.xlabel(feature_column)
    plt.ylabel("Price (lacs)")
    plt.title(f"Property Price vs. {feature_column}")
    plt.tight_layout()
    plt.show()
else:
    print("\nThe SQUARE_FT column is not available for the scatter plot.")


# 3f. Correlation heatmap for numeric columns
if len(numeric_columns) >= 2:
    correlation = df[numeric_columns].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    heatmap = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_xticklabels(correlation.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(correlation.columns)))
    ax.set_yticklabels(correlation.columns)

    # Show correlation values in each cell
    for row in range(len(correlation.columns)):
        for column in range(len(correlation.columns)):
            ax.text(
                column,
                row,
                f"{correlation.iloc[row, column]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
            )

    fig.colorbar(heatmap, ax=ax, label="Correlation")
    ax.set_title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()
else:
    print("\nNot enough numeric columns to create a correlation heatmap.")


# 4. Select features and target
# Add identifier or target-leakage columns here if they exist.
# Example: columns_to_exclude = ["ID", "PRICE_PER_SQFT"]
columns_to_exclude = []

feature_columns = [
    column
    for column in df.columns
    if column != target_column
    and column not in columns_to_exclude
]

X = df[feature_columns]
y = df[target_column]

print("\nFeature columns:")
print(X.columns.tolist())


# 5. Split the data before fitting preprocessing steps
# The test set is held out for final evaluation.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)


# 6. Identify numerical and categorical columns from training data
numerical_columns = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_feature_columns = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("\nNumerical columns:")
print(numerical_columns)

print("\nCategorical columns:")
print(categorical_feature_columns)


# 7. Create a fresh preprocessor for each pipeline
def make_preprocessor():
    numerical_preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_preprocessor, numerical_columns),
            (
                "categorical",
                categorical_preprocessor,
                categorical_feature_columns,
            ),
        ]
    )


# 8. Define candidate models
models = {
    "Dummy Baseline": DummyRegressor(strategy="mean"),
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    ),
}


# 9. Compare models using cross-validation on training data
cv_results = []

for model_name, model in models.items():
    print(f"\nCross-validating: {model_name}")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("model", model),
        ]
    )

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        n_jobs=-1,
    )

    # Scikit-learn returns negative MAE and RMSE because it maximizes scores.
    mae_scores = -scores["test_mae"]
    rmse_scores = -scores["test_rmse"]
    r2_scores = scores["test_r2"]

    cv_results.append(
        {
            "Model": model_name,
            "CV MAE": mae_scores.mean(),
            "CV MAE SD": mae_scores.std(),
            "CV RMSE": rmse_scores.mean(),
            "CV RMSE SD": rmse_scores.std(),
            "CV R2": r2_scores.mean(),
            "CV R2 SD": r2_scores.std(),
        }
    )

cv_results_df = pd.DataFrame(cv_results).sort_values("CV MAE")

print("\nCross-validation results (mean and standard deviation):")
print(cv_results_df.to_string(index=False))


# 10. Select the best model based on cross-validation MAE
best_model_name = cv_results_df.iloc[0]["Model"]
best_model = models[best_model_name]

print(f"\nSelected model: {best_model_name}")


# 11. Train the selected model on the full training set
best_pipeline = Pipeline(
    steps=[
        ("preprocessor", make_preprocessor()),
        ("model", clone(best_model)),
    ]
)

best_pipeline.fit(X_train, y_train)


# 12. Evaluate once on the held-out test set
test_predictions = best_pipeline.predict(X_test)

test_mae = mean_absolute_error(y_test, test_predictions)
test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
test_r2 = r2_score(y_test, test_predictions)

print("\nFinal test-set results:")
print(f"Selected model: {best_model_name}")
print(f"MAE:  {test_mae:.2f} lacs")
print(f"RMSE: {test_rmse:.2f} lacs")
print(f"R2:   {test_r2:.3f}")
print(
    f"\nOn average, predictions differ from actual prices "
    f"by about {test_mae:.2f} lacs (MAE)."
)


# 13. Plot cross-validation MAE comparison
mae_plot_data = cv_results_df.set_index("Model")

ax = mae_plot_data["CV MAE"].plot(
    kind="bar",
    yerr=mae_plot_data["CV MAE SD"],
    capsize=4,
    figsize=(10, 5),
    title="Cross-Validation MAE by Model (mean and standard deviation)",
    color="darkorange",
)

ax.set_ylabel("Mean Absolute Error (lacs)")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.show()


# 14. Plot cross-validation RMSE comparison
rmse_plot_data = cv_results_df.set_index("Model")

ax = rmse_plot_data["CV RMSE"].plot(
    kind="bar",
    yerr=rmse_plot_data["CV RMSE SD"],
    capsize=4,
    figsize=(10, 5),
    title="Cross-Validation RMSE by Model (mean and standard deviation)",
    color="steelblue",
)

ax.set_ylabel("Root Mean Squared Error (lacs)")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.show()


# 15. Plot cross-validation R2 comparison
r2_plot_data = cv_results_df.set_index("Model")

ax = r2_plot_data["CV R2"].plot(
    kind="bar",
    yerr=r2_plot_data["CV R2 SD"],
    capsize=4,
    figsize=(10, 5),
    title="Cross-Validation R2 by Model (mean and standard deviation)",
    color="seagreen",
)

ax.set_ylabel("R2 score")
ax.axhline(0, color="black", linewidth=1)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.show()


# 16. Plot actual prices against predicted prices
plt.figure(figsize=(7, 6))
plt.scatter(y_test, test_predictions, alpha=0.5)

low = min(y_test.min(), test_predictions.min())
high = max(y_test.max(), test_predictions.max())

plt.plot(
    [low, high],
    [low, high],
    "r--",
    label="Perfect prediction",
)

plt.xlabel("Actual price (lacs)")
plt.ylabel("Predicted price (lacs)")
plt.title(f"Actual vs. Predicted Prices: {best_model_name}")
plt.legend()
plt.tight_layout()
plt.show()


# 17. Plot prediction errors (residuals)
residuals = y_test - test_predictions

plt.figure(figsize=(7, 5))
plt.scatter(test_predictions, residuals, alpha=0.5)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted price (lacs)")
plt.ylabel("Error: actual minus predicted (lacs)")
plt.title("Prediction Errors")
plt.tight_layout()
plt.show()


# 18. Save the selected, fitted pipeline
model_output_path = Path(__file__).resolve().parent / "best_model.pkl"

joblib.dump(best_pipeline, model_output_path)

print(f"\nBest model saved to: {model_output_path}")

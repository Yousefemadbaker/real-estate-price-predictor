import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


# Build paths relative to this script so the project works on other computers.
PROJECT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "Dataset Files" / "Data.csv"
MODEL_OUTPUT_PATH = SCRIPTS_DIR / "best_model.pkl"
PREDICTIONS_OUTPUT_PATH = SCRIPTS_DIR / "unlabeled_predictions.csv"

TARGET_COLUMN = "TARGET(PRICE_IN_LACS)"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Leave empty to use all columns other than the target as features.
# Add only true IDs or columns that directly reveal the target price here.
COLUMNS_TO_EXCLUDE = []


# 1. Load and explore the original dataset.
df = pd.read_csv(DATA_PATH)

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        f"Target column '{TARGET_COLUMN}' was not found. "
        f"Available columns: {df.columns.tolist()}"
    )

# Convert target values to numeric.
# Values that cannot be converted become NaN.
df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")

print("First five rows:")
print(df.head())

print("\nDataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())
print("\nColumn names and data types:")
print(df.dtypes)
print("\nMissing values in each column:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nSummary statistics:")
print(df.describe(include="all"))
print("\nOriginal target statistics:")
print(df[TARGET_COLUMN].describe())


# Preserve the original target-distribution chart before cleaning.
# Rows with missing or non-numeric target values are ignored in this chart.
original_target = df[TARGET_COLUMN].dropna()
original_target.hist(bins=50)
plt.title("Distribution of Property Prices (Before Cleaning)")
plt.xlabel("Price (in lacs)")
plt.ylabel("Number of listings")
plt.tight_layout()
plt.show()


# 2. Remove duplicate rows, then separate labeled and unlabeled rows.
df = df.drop_duplicates().copy()

# Labeled rows have a valid, positive target value.
labeled_mask = df[TARGET_COLUMN].notna() & (df[TARGET_COLUMN] > 0)

# Unlabeled rows have no target value.
unlabeled_mask = df[TARGET_COLUMN].isna()

labeled = df.loc[labeled_mask].copy()
unlabeled = df.loc[unlabeled_mask].copy()

# Non-missing target values that are zero or negative cannot be used for training.
invalid_target_rows = df.loc[
    df[TARGET_COLUMN].notna() & (df[TARGET_COLUMN] <= 0)
].copy()

if labeled.empty:
    raise ValueError("No usable labeled rows remain after cleaning the target.")

print("\nRows after removing duplicates:", df.shape)
print("Labeled rows with valid prices:", len(labeled))
print("Unlabeled rows without prices:", len(unlabeled))
print("Rows with zero or negative prices, excluded:", len(invalid_target_rows))

print("\nProperty price statistics for labeled rows:")
print(labeled[TARGET_COLUMN].describe())


# Keep the target-distribution chart after cleaning.
labeled[TARGET_COLUMN].hist(bins=50)
plt.title("Distribution of Property Prices (After Cleaning)")
plt.xlabel("Price (in lacs)")
plt.ylabel("Number of listings")
plt.tight_layout()
plt.show()


# 3. Select features and target from labeled rows only.
feature_columns = [
    column
    for column in labeled.columns
    if column != TARGET_COLUMN and column not in COLUMNS_TO_EXCLUDE
]

if not feature_columns:
    raise ValueError("No feature columns remain after exclusions.")

X = labeled[feature_columns]
y = labeled[TARGET_COLUMN]

print("\nFeature columns used:")
print(feature_columns)


# 4. Split labeled rows into training and test sets.
# Unlabeled rows are not included in this split.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    shuffle=True,
)

numeric_columns = X_train.select_dtypes(include=["number"]).columns.tolist()
categorical_columns = X_train.select_dtypes(exclude=["number"]).columns.tolist()

print("\nLabeled training rows:", len(X_train))
print("Labeled test rows:", len(X_test))
print("\nNumerical columns:")
print(numeric_columns)
print("\nCategorical columns:")
print(categorical_columns)


# 5. Build a new preprocessor for each model pipeline.
def make_preprocessor():
    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    return ColumnTransformer(transformers=transformers)


# Keep the standalone linear-regression baseline.
baseline_model = Pipeline(
    steps=[
        ("preprocessor", make_preprocessor()),
        ("model", LinearRegression()),
    ]
)

baseline_model.fit(X_train, y_train)
baseline_predictions = baseline_model.predict(X_test)

print("\nStandalone Linear Regression baseline on the labeled test set:")
print(f"MAE:  {mean_absolute_error(y_test, baseline_predictions):.2f} lacs")
print(
    "RMSE: "
    f"{np.sqrt(mean_squared_error(y_test, baseline_predictions)):.2f} lacs"
)
print(f"R²:   {r2_score(y_test, baseline_predictions):.3f}")


# 6. Define and train all candidate models.
models = {
    "Dummy Baseline": DummyRegressor(strategy="mean"),
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        random_state=RANDOM_STATE
    ),
}

trained_models = {}
test_rows = []

for model_name, model in models.items():
    print(f"\nTraining {model_name} on labeled training rows...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("model", clone(model)),
        ]
    )

    pipeline.fit(X_train, y_train)
    trained_models[model_name] = pipeline

    # Evaluate using only labeled test rows.
    predictions = pipeline.predict(X_test)

    test_rows.append(
        {
            "Model": model_name,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
            "R2": r2_score(y_test, predictions),
        }
    )

test_results = (
    pd.DataFrame(test_rows)
    .sort_values("MAE")
    .reset_index(drop=True)
)

print("\nTest-set comparison for all models (labeled rows only):")
print(test_results.to_string(index=False))


# 7. Compare models with cross-validation using labeled training rows only.
cv_rows = []

for model_name, model in models.items():
    print(f"\nCross-validating {model_name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("model", clone(model)),
        ]
    )

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=CV_FOLDS,
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        n_jobs=-1,
    )

    cv_rows.append(
        {
            "Model": model_name,
            "CV MAE": -scores["test_mae"].mean(),
            "CV RMSE": -scores["test_rmse"].mean(),
            "CV R2": scores["test_r2"].mean(),
        }
    )

cv_results = (
    pd.DataFrame(cv_rows)
    .sort_values("CV MAE")
    .reset_index(drop=True)
)

print("\nCross-validation results (labeled training rows only):")
print(cv_results.to_string(index=False))


# 8. Select the model using cross-validation MAE.
best_model_name = cv_results.loc[0, "Model"]
best_test_result = test_results.loc[
    test_results["Model"] == best_model_name
].iloc[0]

print("\nSelected model based on cross-validation MAE:", best_model_name)
print("Selected model's held-out labeled test-set results:")
print(f"MAE:  {best_test_result['MAE']:.2f} lacs")
print(f"RMSE: {best_test_result['RMSE']:.2f} lacs")
print(f"R²:   {best_test_result['R2']:.3f}")
print(
    "\nOn average, the selected model's predictions differ from actual prices "
    f"by about {best_test_result['MAE']:.2f} lacs (MAE)."
)


# 9. Keep the original test-set comparison charts.
test_results.set_index("Model")[["MAE", "RMSE"]].plot(
    kind="bar",
    figsize=(10, 5),
    title="Test-Set Model Error Comparison",
)
plt.ylabel("Error (in lacs)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

test_results.set_index("Model")["R2"].plot(
    kind="bar",
    figsize=(10, 5),
    title="Test-Set Model R² Comparison",
)
plt.ylabel("R²")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()


# Separate cross-validation and test comparison charts for every metric.
for results, metric, title, ylabel in [
    (cv_results, "CV MAE", "Cross-Validation MAE by Model", "MAE (lacs)"),
    (cv_results, "CV RMSE", "Cross-Validation RMSE by Model", "RMSE (lacs)"),
    (cv_results, "CV R2", "Cross-Validation R² by Model", "R² score"),
    (test_results, "MAE", "Test-Set MAE by Model", "MAE (lacs)"),
    (test_results, "RMSE", "Test-Set RMSE by Model", "RMSE (lacs)"),
    (test_results, "R2", "Test-Set R² by Model", "R² score"),
]:
    ax = results.set_index("Model")[metric].plot(
        kind="bar",
        figsize=(10, 5),
        title=title,
    )
    ax.set_ylabel(ylabel)

    if "R2" in metric:
        ax.axhline(0, color="black", linewidth=1)

    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.show()


# Keep the separate CV MAE comparison chart.
cv_results.set_index("Model")["CV MAE"].plot(
    kind="bar",
    figsize=(10, 5),
    title="Cross-Validation MAE by Model",
)
plt.ylabel("Mean Absolute Error (lacs)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()


# Keep the separate CV RMSE view excluding Linear Regression.
cv_rmse = cv_results.set_index("Model")["CV RMSE"]

cv_rmse.drop("Linear Regression", errors="ignore").plot(
    kind="bar",
    figsize=(10, 5),
    title="Cross-Validation RMSE by Model (excluding Linear Regression)",
    color="steelblue",
)
plt.ylabel("Root Mean Squared Error (lacs)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

print("\nCross-validation RMSE values for all models:")
print(cv_rmse.sort_values().to_string())


# Keep the CV R² comparison chart with a zero reference line and bounded axis.
cv_r2 = cv_results.set_index("Model")["CV R2"]

ax = cv_r2.plot(
    kind="bar",
    figsize=(10, 5),
    title="Cross-Validation R² Comparison",
    color=["green" if value >= 0 else "blue" for value in cv_r2],
)
ax.set_ylabel("R² score")
ax.axhline(0, color="black", linewidth=1)
ax.set_ylim(-1, 1)
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()


# 10. Refit the selected model on all labeled rows, then save it.
# The held-out test metrics above were calculated before this final fit.
best_pipeline = Pipeline(
    steps=[
        ("preprocessor", make_preprocessor()),
        ("model", clone(models[best_model_name])),
    ]
)

best_pipeline.fit(X, y)

joblib.dump(best_pipeline, MODEL_OUTPUT_PATH)
print(f"\nBest model saved to: {MODEL_OUTPUT_PATH}")


# 11. Predict prices for unlabeled rows and save them.
if not unlabeled.empty:
    X_unlabeled = unlabeled[feature_columns]

    unlabeled_predictions = best_pipeline.predict(X_unlabeled)

    prediction_output = unlabeled.copy()
    prediction_output["PREDICTED_PRICE_IN_LACS"] = unlabeled_predictions
    prediction_output.to_csv(PREDICTIONS_OUTPUT_PATH, index=False)

    print(f"\nPredictions created for {len(unlabeled)} unlabeled rows.")
    print(f"Predictions saved to: {PREDICTIONS_OUTPUT_PATH}")
else:
    print("\nNo unlabeled rows were found.")

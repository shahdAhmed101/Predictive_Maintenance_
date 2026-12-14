from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

COLUMNS = (
    ["unit", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

FEATURES = ["cycle"] + [f"op_setting_{i}" for i in range(1, 4)] + [
    f"sensor_{i}" for i in range(1, 22)
]


def load_data():
    """Load the three FD001 text files."""
    train_path = DATA_DIR / "train_FD001.txt"
    test_path = DATA_DIR / "test_FD001.txt"
    rul_path = DATA_DIR / "RUL_FD001.txt"

    for path in (train_path, test_path, rul_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing file: {path}\n"
                "Put train_FD001.txt, test_FD001.txt, and RUL_FD001.txt "
                "inside the dataset folder."
            )

    train = pd.read_csv(train_path, sep=r"\s+", header=None, names=COLUMNS)
    test = pd.read_csv(test_path, sep=r"\s+", header=None, names=COLUMNS)
    test_rul = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL"])["RUL"]

    train = train.dropna(axis=1, how="all")
    test = test.dropna(axis=1, how="all")

    if len(test_rul) != test["unit"].nunique():
        raise ValueError(
            "The number of values in RUL_FD001.txt must equal the number "
            "of engines in test_FD001.txt."
        )

    return train, test, test_rul


def add_training_rul(train):
    result = train.copy()
    final_cycles = result.groupby("unit")["cycle"].max()
    result["RUL"] = result["unit"].map(final_cycles) - result["cycle"]
    return result


def get_last_test_rows(test, test_rul):

    last_rows = (
        test.sort_values(["unit", "cycle"])
        .groupby("unit", as_index=False)
        .tail(1)
        .sort_values("unit")
        .reset_index(drop=True)
    )
    true_rul = test_rul.reset_index(drop=True).to_numpy()
    return last_rows, true_rul


def make_models():
    linear = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])

    random_forest = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=250,
            max_features=0.8,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    gradient_boosting = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            random_state=42,
        )),
    ])

    return {
        "Linear Regression": linear,
        "Random Forest": random_forest,
        "Gradient Boosting": gradient_boosting,
    }


def calculate_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return rmse, mae


def plot_training_rul(train_labeled):
    plt.figure(figsize=(8, 5))
    plt.hist(train_labeled["RUL"], bins=40)
    plt.title("Distribution of RUL in FD001 Training Data")
    plt.xlabel("Remaining Useful Life (cycles)")
    plt.ylabel("Number of observations")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "rul_distribution.png", dpi=150)
    plt.close()


def plot_model_comparison(metrics_df):
    plt.figure(figsize=(8, 5))
    x = np.arange(len(metrics_df))
    width = 0.35
    plt.bar(x - width / 2, metrics_df["RMSE"], width, label="RMSE")
    plt.bar(x + width / 2, metrics_df["MAE"], width, label="MAE")
    plt.xticks(x, metrics_df["Model"], rotation=15, ha="right")
    plt.ylabel("Error (cycles)")
    plt.title("Validation Model Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150)
    plt.close()


def main():
    print("PREDICTION")


    train, test, test_rul = load_data()
    print(f"Training data shape: {train.shape}")
    print(f"Testing data shape:  {test.shape}")
    print(f"Number of training engines: {train['unit'].nunique()}")
    print(f"Number of test engines: {test['unit'].nunique()}")

    train_labeled = add_training_rul(train)
    test_last, y_test = get_last_test_rows(test, test_rul)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, val_engine_idx = next(
        splitter.split(train_labeled, train_labeled["RUL"], groups=train_labeled["unit"])
    )
    fit_rows = train_labeled.iloc[train_idx]
    val_engine_ids = train_labeled.iloc[val_engine_idx]["unit"].unique()

    val_last = (
        train_labeled[train_labeled["unit"].isin(val_engine_ids)]
        .sort_values(["unit", "cycle"])
        .groupby("unit", as_index=False)
        .tail(1)
        .sort_values("unit")
    )
    X_fit = fit_rows[FEATURES]
    y_fit = fit_rows["RUL"]
    X_val = val_last[FEATURES]
    y_val = val_last["RUL"].to_numpy()

    print("\nTraining and evaluating models...")
    validation_results = []
    models = make_models()
    fitted_models = {}

    for name, model in models.items():
        model.fit(X_fit, y_fit)
        predictions = model.predict(X_val)
        rmse, mae = calculate_metrics(y_val, predictions)
        validation_results.append({
            "Model": name,
            "RMSE": rmse,
            "MAE": mae,
        })
        fitted_models[name] = model
        print(f"{name}: RMSE={rmse:.3f}, MAE={mae:.3f}")

    metrics_df = pd.DataFrame(validation_results).sort_values("RMSE")
    metrics_df.to_csv(OUTPUT_DIR / "validation_metrics.csv", index=False)
    plot_training_rul(train_labeled)
    plot_model_comparison(metrics_df)

    best_name = metrics_df.iloc[0]["Model"]
    print(f"\nBest validation model: {best_name}")

    final_model = make_models()[best_name]
    final_model.fit(train_labeled[FEATURES], train_labeled["RUL"])

    test_predictions = final_model.predict(test_last[FEATURES])
    test_predictions = np.maximum(test_predictions, 0)  # RUL cannot be negative.

    test_rmse, test_mae = calculate_metrics(y_test, test_predictions)
    print("\nOfficial test results")
    print(f"RMSE: {test_rmse:.3f} cycles")
    print(f"MAE:  {test_mae:.3f} cycles")

    output = pd.DataFrame({
        "unit": test_last["unit"].to_numpy(),
        "true_RUL": y_test,
        "predicted_RUL": test_predictions,
    })
    output.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    plt.figure(figsize=(9, 5))
    positions = np.arange(len(output))
    plt.plot(positions, output["true_RUL"], label="True RUL")
    plt.plot(positions, output["predicted_RUL"], label="Predicted RUL")
    plt.xlabel("Test engine (sorted by unit)")
    plt.ylabel("RUL (cycles)")
    plt.title(f"True vs Predicted RUL - {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "test_predictions.png", dpi=150)
    plt.close()

    summary = (
        f"Best model: {best_name}\n"
        f"Test RMSE: {test_rmse:.4f} cycles\n"
        f"Test MAE: {test_mae:.4f} cycles\n"
    )
    (OUTPUT_DIR / "results_summary.txt").write_text(summary, encoding="utf-8")

    print("\n Outputs folder for CSV files and plots.")
    print(summary)


if __name__ == "__main__":
    main()

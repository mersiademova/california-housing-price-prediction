"""End-to-end California housing price prediction workflow."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


LOGGER = logging.getLogger("housing-price-prediction")

TARGET_COLUMN = "median_house_value"
CATEGORICAL_FEATURES = ["ocean_proximity"]
BASE_NUMERICAL_FEATURES = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]
ENGINEERED_FEATURES = [
    "rooms_per_household",
    "population_per_household",
    "bedrooms_per_room",
]
ALL_NUMERICAL_FEATURES = BASE_NUMERICAL_FEATURES + ENGINEERED_FEATURES

REQUIRED_COLUMNS = BASE_NUMERICAL_FEATURES + [
    TARGET_COLUMN,
    "ocean_proximity",
]


@dataclass(frozen=True)
class ProjectConfig:
    """Runtime configuration for the project."""

    data_path: Path
    output_dir: Path
    model_dir: Path
    test_size: float
    random_state: int
    quick: bool
    skip_eda: bool


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create ratio-based housing features while preserving a DataFrame."""

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
    ) -> "HousingFeatureEngineer":
        self._validate_input(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_input(X)
        transformed = X.copy()

        households = transformed["households"].replace(0, np.nan)
        total_rooms = transformed["total_rooms"].replace(0, np.nan)

        transformed["rooms_per_household"] = (
            transformed["total_rooms"] / households
        )
        transformed["population_per_household"] = (
            transformed["population"] / households
        )
        transformed["bedrooms_per_room"] = (
            transformed["total_bedrooms"] / total_rooms
        )

        return transformed

    @staticmethod
    def _validate_input(X: Any) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "HousingFeatureEngineer expects a pandas DataFrame."
            )

        required = {
            "total_rooms",
            "total_bedrooms",
            "population",
            "households",
        }
        missing = sorted(required.difference(X.columns))

        if missing:
            raise ValueError(
                "Missing columns required for feature engineering: "
                + ", ".join(missing)
            )


def parse_arguments() -> ProjectConfig:
    """Parse command-line arguments and return validated configuration."""
    parser = argparse.ArgumentParser(
        description=(
            "Analyze the California housing dataset, compare regression "
            "models, tune a Random Forest, and evaluate it."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/housing.csv"),
        help="Path to the housing CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help="Directory for metrics, predictions, and plots.",
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=Path("models"),
        help="Directory for the fitted pipeline.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Fraction of data reserved for final testing.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible splitting and modeling.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use fewer CV folds and tuning iterations for a faster run.",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip exploratory-data-analysis plots.",
    )

    args = parser.parse_args()

    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1.")

    return ProjectConfig(
        data_path=args.data,
        output_dir=args.output,
        model_dir=args.models,
        test_size=args.test_size,
        random_state=args.random_state,
        quick=args.quick,
        skip_eda=args.skip_eda,
    )


def configure_logging() -> None:
    """Configure console logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def ensure_directories(config: ProjectConfig) -> None:
    """Create output directories when they do not already exist."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.model_dir.mkdir(parents=True, exist_ok=True)


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load and validate the housing dataset."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Download housing.csv as described in data/README.md."
        )

    try:
        frame = pd.read_csv(data_path)
    except (OSError, pd.errors.ParserError) as exc:
        raise RuntimeError(f"Unable to read dataset: {exc}") from exc

    unnamed_columns = [
        column
        for column in frame.columns
        if str(column).lower().startswith("unnamed:")
    ]
    if unnamed_columns:
        frame = frame.drop(columns=unnamed_columns)

    missing_columns = sorted(set(REQUIRED_COLUMNS).difference(frame.columns))
    if missing_columns:
        raise ValueError(
            "The dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    frame = frame[REQUIRED_COLUMNS].copy()

    for column in BASE_NUMERICAL_FEATURES + [TARGET_COLUMN]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["ocean_proximity"] = (
        frame["ocean_proximity"].astype("string").str.strip()
    )

    before = len(frame)
    frame = frame.drop_duplicates().reset_index(drop=True)
    removed = before - len(frame)

    if frame.empty:
        raise ValueError("The dataset is empty after validation.")

    if frame[TARGET_COLUMN].isna().any():
        missing_target_count = int(frame[TARGET_COLUMN].isna().sum())
        LOGGER.warning(
            "Dropping %s rows with a missing target value.",
            missing_target_count,
        )
        frame = frame.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)

    if removed:
        LOGGER.info("Removed %s duplicate rows.", removed)

    LOGGER.info(
        "Loaded %s rows and %s columns from %s.",
        frame.shape[0],
        frame.shape[1],
        data_path,
    )
    return frame


def json_safe_number(value: Any) -> float | int | None:
    """Convert NumPy and non-finite values to JSON-safe values."""
    if value is None or pd.isna(value):
        return None

    if isinstance(value, (np.integer, int)):
        return int(value)

    converted = float(value)
    return converted if math.isfinite(converted) else None


def save_dataset_reports(frame: pd.DataFrame, output_dir: Path) -> None:
    """Save dataset shape, missing values, and descriptive statistics."""
    summary = {
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "duplicate_rows": int(frame.duplicated().sum()),
        "numerical_feature_count": int(
            frame.select_dtypes(include="number").shape[1] - 1
        ),
        "categorical_feature_count": int(
            frame.select_dtypes(exclude="number").shape[1]
        ),
        "target": TARGET_COLUMN,
        "target_mean": json_safe_number(frame[TARGET_COLUMN].mean()),
        "target_median": json_safe_number(frame[TARGET_COLUMN].median()),
    }

    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    missing = (
        frame.isna()
        .sum()
        .rename("missing_values")
        .to_frame()
    )
    missing["missing_percentage"] = (
        missing["missing_values"] / len(frame) * 100
    )
    missing.to_csv(output_dir / "missing_values.csv")

    statistics = frame[
        ["median_income", TARGET_COLUMN]
    ].agg(["max", "min", "std", "median", "mean"]).T
    statistics.to_csv(output_dir / "descriptive_statistics.csv")


def save_current_figure(path: Path) -> None:
    """Save and close the current Matplotlib figure."""
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_histogram(
    frame: pd.DataFrame,
    column: str,
    output_dir: Path,
) -> None:
    """Save one feature histogram."""
    plt.figure(figsize=(9, 6))
    plt.hist(frame[column].dropna(), bins=30, edgecolor="black")
    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.grid(True, alpha=0.3)
    save_current_figure(output_dir / f"histogram_{column}.png")


def create_eda_plots(frame: pd.DataFrame, output_dir: Path) -> None:
    """Generate exploratory plots as separate image files."""
    for column in [
        "total_rooms",
        "total_bedrooms",
        "population",
        "households",
    ]:
        plot_histogram(frame, column, output_dir)

    plt.figure(figsize=(9, 6))
    plt.boxplot(
        [
            frame["median_income"].dropna(),
            frame[TARGET_COLUMN].dropna(),
        ],
        tick_labels=["median_income", TARGET_COLUMN],
    )
    plt.title("Box-and-whisker comparison")
    plt.ylabel("Values")
    plt.grid(True, alpha=0.3)
    save_current_figure(output_dir / "boxplots.png")

    encoded = pd.get_dummies(
        frame.drop(columns=[]),
        columns=CATEGORICAL_FEATURES,
        dtype=float,
    )
    correlation = encoded.corr(numeric_only=True)

    plt.figure(figsize=(14, 11))
    image = plt.imshow(correlation.to_numpy(), aspect="auto")
    plt.colorbar(image, label="Correlation coefficient")
    positions = np.arange(len(correlation.columns))
    plt.xticks(
        positions,
        correlation.columns,
        rotation=90,
        fontsize=8,
    )
    plt.yticks(positions, correlation.columns, fontsize=8)
    plt.title("Feature correlation matrix")
    save_current_figure(output_dir / "correlation_matrix.png")

    plt.figure(figsize=(9, 6))
    plt.scatter(
        frame["median_income"],
        frame[TARGET_COLUMN],
        alpha=0.25,
        s=12,
    )
    plt.title("Median income versus median house value")
    plt.xlabel("Median income")
    plt.ylabel("Median house value")
    plt.grid(True, alpha=0.3)
    save_current_figure(
        output_dir / "median_income_vs_house_value.png"
    )


def build_preprocessor() -> Pipeline:
    """Build feature engineering and preprocessing steps."""
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                ALL_NUMERICAL_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineering", HousingFeatureEngineer()),
            ("preprocessing", column_transformer),
        ]
    )


def build_model_pipeline(model: BaseEstimator) -> Pipeline:
    """Attach a regression model to the shared preprocessing workflow."""
    preprocessing = build_preprocessor()
    return Pipeline(
        steps=[
            (
                "feature_engineering",
                preprocessing.named_steps["feature_engineering"],
            ),
            (
                "preprocessing",
                preprocessing.named_steps["preprocessing"],
            ),
            ("model", model),
        ]
    )


def get_candidate_models(random_state: int) -> dict[str, BaseEstimator]:
    """Return the regression algorithms used for spot checking."""
    return {
        "Linear Regression": LinearRegression(),
        "K-Nearest Neighbors": KNeighborsRegressor(),
        "Decision Tree": DecisionTreeRegressor(
            random_state=random_state
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=random_state
        ),
    }


def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
    quick: bool,
) -> pd.DataFrame:
    """Compare candidate models using cross-validated RMSE."""
    folds = 3 if quick else 5
    cv = KFold(
        n_splits=folds,
        shuffle=True,
        random_state=random_state,
    )

    rows: list[dict[str, float | str]] = []

    for name, model in get_candidate_models(random_state).items():
        LOGGER.info("Cross-validating %s...", name)
        pipeline = build_model_pipeline(model)

        neg_mse_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
            error_score="raise",
        )
        rmse_scores = np.sqrt(-neg_mse_scores)

        rows.append(
            {
                "model": name,
                "mean_cv_rmse": float(rmse_scores.mean()),
                "std_cv_rmse": float(rmse_scores.std()),
            }
        )

    comparison = pd.DataFrame(rows).sort_values(
        "mean_cv_rmse",
        ascending=True,
    )
    return comparison.reset_index(drop=True)


def plot_model_comparison(
    comparison: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save a horizontal bar chart of mean CV RMSE."""
    ordered = comparison.sort_values(
        "mean_cv_rmse",
        ascending=True,
    )

    plt.figure(figsize=(10, 6))
    plt.barh(ordered["model"], ordered["mean_cv_rmse"])
    plt.title("Regression model comparison")
    plt.xlabel("Mean cross-validated RMSE")
    plt.ylabel("Model")
    plt.grid(True, axis="x", alpha=0.3)
    save_current_figure(output_dir / "model_comparison.png")


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
    quick: bool,
) -> RandomizedSearchCV:
    """Tune a Random Forest pipeline with randomized search."""
    pipeline = build_model_pipeline(
        RandomForestRegressor(
            random_state=random_state,
            n_jobs=-1,
        )
    )

    parameter_distributions = {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [None, 10, 20, 30, 40],
        "model__min_samples_split": [2, 4, 6, 10],
        "model__min_samples_leaf": [1, 2, 4, 8],
        "model__max_features": [1.0, "sqrt", 0.5],
        "model__bootstrap": [True, False],
    }

    folds = 3 if quick else 5
    iterations = 4 if quick else 20

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_distributions,
        n_iter=iterations,
        scoring="neg_mean_squared_error",
        cv=KFold(
            n_splits=folds,
            shuffle=True,
            random_state=random_state,
        ),
        random_state=random_state,
        n_jobs=-1,
        verbose=1,
        return_train_score=False,
        error_score="raise",
    )

    LOGGER.info(
        "Tuning Random Forest with %s candidates and %s-fold CV...",
        iterations,
        folds,
    )
    search.fit(X_train, y_train)
    return search


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate a fitted model on unseen test data."""
    predictions = model.predict(X_test)

    metrics = {
        "rmse": float(
            math.sqrt(mean_squared_error(y_test, predictions))
        ),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
    }
    return metrics, predictions


def save_prediction_outputs(
    y_test: pd.Series,
    predictions: np.ndarray,
    output_dir: Path,
) -> None:
    """Save test predictions and diagnostic plots."""
    prediction_frame = pd.DataFrame(
        {
            "actual": y_test.to_numpy(),
            "predicted": predictions,
            "residual": y_test.to_numpy() - predictions,
        }
    )
    prediction_frame.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )

    plt.figure(figsize=(8, 7))
    plt.scatter(
        prediction_frame["actual"],
        prediction_frame["predicted"],
        alpha=0.35,
        s=14,
    )
    lower = min(
        prediction_frame["actual"].min(),
        prediction_frame["predicted"].min(),
    )
    upper = max(
        prediction_frame["actual"].max(),
        prediction_frame["predicted"].max(),
    )
    plt.plot([lower, upper], [lower, upper], linestyle="--")
    plt.title("Actual versus predicted house values")
    plt.xlabel("Actual median house value")
    plt.ylabel("Predicted median house value")
    plt.grid(True, alpha=0.3)
    save_current_figure(output_dir / "actual_vs_predicted.png")

    plt.figure(figsize=(9, 6))
    plt.scatter(
        prediction_frame["predicted"],
        prediction_frame["residual"],
        alpha=0.35,
        s=14,
    )
    plt.axhline(0, linestyle="--")
    plt.title("Residual analysis")
    plt.xlabel("Predicted median house value")
    plt.ylabel("Residual")
    plt.grid(True, alpha=0.3)
    save_current_figure(output_dir / "residuals.png")


def clean_feature_name(name: str) -> str:
    """Remove transformer prefixes from generated feature names."""
    cleaned = name.replace("numerical__", "")
    cleaned = cleaned.replace("categorical__", "")
    return cleaned


def save_feature_importance(
    fitted_pipeline: Pipeline,
    output_dir: Path,
) -> None:
    """Save the 15 most important Random Forest features."""
    model = fitted_pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        LOGGER.warning("The fitted model has no feature importances.")
        return

    preprocessor = fitted_pipeline.named_steps["preprocessing"]
    feature_names = [
        clean_feature_name(name)
        for name in preprocessor.get_feature_names_out()
    ]
    importances = np.asarray(model.feature_importances_)

    if len(feature_names) != len(importances):
        LOGGER.warning(
            "Unable to align feature names with feature importances."
        )
        return

    importance_frame = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    ).sort_values("importance", ascending=False)

    importance_frame.to_csv(
        output_dir / "feature_importance.csv",
        index=False,
    )

    top = importance_frame.head(15).sort_values(
        "importance",
        ascending=True,
    )

    plt.figure(figsize=(10, 7))
    plt.barh(top["feature"], top["importance"])
    plt.title("Top Random Forest feature importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.grid(True, axis="x", alpha=0.3)
    save_current_figure(output_dir / "feature_importance.png")


def save_configuration(
    config: ProjectConfig,
    output_dir: Path,
) -> None:
    """Save a JSON representation of the project configuration."""
    configuration = asdict(config)
    configuration["data_path"] = str(config.data_path)
    configuration["output_dir"] = str(config.output_dir)
    configuration["model_dir"] = str(config.model_dir)

    (output_dir / "run_configuration.json").write_text(
        json.dumps(configuration, indent=2),
        encoding="utf-8",
    )


def run_project(config: ProjectConfig) -> dict[str, float]:
    """Execute the complete machine-learning workflow."""
    ensure_directories(config)
    save_configuration(config, config.output_dir)

    frame = load_dataset(config.data_path)
    save_dataset_reports(frame, config.output_dir)

    if not config.skip_eda:
        LOGGER.info("Generating exploratory plots...")
        create_eda_plots(frame, config.output_dir)

    X = frame.drop(columns=[TARGET_COLUMN])
    y = frame[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
    )

    LOGGER.info(
        "Training rows: %s | Test rows: %s",
        len(X_train),
        len(X_test),
    )

    comparison = compare_models(
        X_train,
        y_train,
        random_state=config.random_state,
        quick=config.quick,
    )
    comparison.to_csv(
        config.output_dir / "model_comparison.csv",
        index=False,
    )
    plot_model_comparison(comparison, config.output_dir)

    LOGGER.info(
        "Best untuned model by CV RMSE: %s",
        comparison.iloc[0]["model"],
    )

    search = tune_random_forest(
        X_train,
        y_train,
        random_state=config.random_state,
        quick=config.quick,
    )

    best_pipeline: Pipeline = search.best_estimator_
    metrics, predictions = evaluate_model(
        best_pipeline,
        X_test,
        y_test,
    )

    tuning_summary = {
        "best_parameters": search.best_params_,
        "best_cv_rmse": float(math.sqrt(-search.best_score_)),
        "test_metrics": metrics,
    }
    (config.output_dir / "final_metrics.json").write_text(
        json.dumps(tuning_summary, indent=2),
        encoding="utf-8",
    )

    save_prediction_outputs(
        y_test,
        predictions,
        config.output_dir,
    )
    save_feature_importance(
        best_pipeline,
        config.output_dir,
    )

    model_path = (
        config.model_dir
        / "california_housing_random_forest.joblib"
    )
    joblib.dump(best_pipeline, model_path)

    LOGGER.info("Saved fitted model to %s.", model_path)
    LOGGER.info(
        "Final test metrics | RMSE: %.3f | MAE: %.3f | R²: %.4f",
        metrics["rmse"],
        metrics["mae"],
        metrics["r2"],
    )

    return metrics


def main() -> None:
    """Command-line entry point."""
    configure_logging()

    try:
        config = parse_arguments()
        run_project(config)
    except (FileNotFoundError, ValueError, RuntimeError, TypeError) as exc:
        LOGGER.error("%s", exc)
        sys.exit(1)
    except KeyboardInterrupt:
        LOGGER.error("Execution interrupted by the user.")
        sys.exit(130)


if __name__ == "__main__":
    main()

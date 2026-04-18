import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.metrics import mean_squared_error

from src.data.load import prepare_data
from src.features.engineering import select_features
from src.features.pipeline import build_pipeline
from src.utils.logger import get_logger
from src.utils.paths import METRICS_PATH, MODEL_PATH

logger = get_logger(__name__)

try:
    from xgboost import XGBRegressor
    xgboost_available = True
except ImportError:
    XGBRegressor = GradientBoostingRegressor
    xgboost_available = False


def evaluate_model(model, X, y):
    logger.info("Performing cross-validation for model evaluation")
    scores = cross_val_score(model, X, y, cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
    return float(-scores.mean()), float(scores.std())


def train_models() -> dict:
    df = prepare_data()
    X, y = select_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidate_models = {
        "Linear Regression": (
            LinearRegression(),
            {"regressor__fit_intercept": [True, False]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=42),
            {
                "regressor__n_estimators": [50, 100],
                "regressor__max_depth": [None, 8, 12],
            },
        ),
    }

    if xgboost_available:
        candidate_models["XGBoost"] = (
            XGBRegressor(objective="reg:squarederror", random_state=42, n_jobs=-1),
            {
                "regressor__n_estimators": [50, 100],
                "regressor__max_depth": [3, 5],
                "regressor__learning_rate": [0.05, 0.1],
            },
        )
    else:
        candidate_models["Gradient Boosting"] = (
            XGBRegressor(random_state=42),
            {
                "regressor__n_estimators": [50, 100],
                "regressor__max_depth": [3, 5],
                "regressor__learning_rate": [0.05, 0.1],
            },
        )

    best_result = {
        "name": None,
        "model": None,
        "rmse": np.inf,
        "std": None,
        "test_rmse": None,
    }

    for name, (regressor, params) in candidate_models.items():
        logger.info(f"Training candidate model: {name}")
        pipeline = build_pipeline(regressor)
        search = RandomizedSearchCV(
            pipeline,
            params,
            n_iter=4,
            cv=3,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            random_state=42,
        )
        search.fit(X_train, y_train)
        rmse, std = evaluate_model(search.best_estimator_, X_train, y_train)
        y_pred = search.best_estimator_.predict(X_test)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        logger.info(
            f"{name} best RMSE={rmse:.2f}, std={std:.2f}, test RMSE={test_rmse:.2f}"
        )

        if rmse < best_result["rmse"]:
            best_result.update(
                name=name,
                model=search.best_estimator_,
                rmse=rmse,
                std=std,
                test_rmse=test_rmse,
            )

    if best_result["model"] is None:
        raise RuntimeError("No candidate model could be trained")

    save_model(best_result["model"])
    save_metrics(best_result)
    return best_result


def save_model(model):
    Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as handle:
        pickle = __import__("pickle")
        pickle.dump(model, handle)
    logger.info(f"Saved best model to {MODEL_PATH}")


def save_metrics(metrics):
    serializable = {k: v for k, v in metrics.items() if k != "model"}
    Path(METRICS_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as handle:
        json.dump(serializable, handle, indent=2)
    logger.info(f"Saved training metrics to {METRICS_PATH}")


def print_report(result):
    print("\n=== Model Training Report ===")
    print(f"Selected model: {result['name']}")
    print(f"Cross-validation RMSE: {result['rmse']:.2f}")
    print(f"CV standard deviation: {result['std']:.2f}")
    print(f"Holdout RMSE: {result['test_rmse']:.2f}")
    print("==============================\n")


if __name__ == "__main__":
    report = train_models()
    print_report(report)

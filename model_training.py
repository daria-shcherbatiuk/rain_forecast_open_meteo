import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)


LEAKAGE_COLUMNS = [
    "precipitation_sum",
    "rain_sum",
    "snowfall_sum",
    "rain_target",
    "time"
]


def get_season(month):
    if month in [12, 1, 2]:
        return 0
    elif month in [3, 4, 5]:
        return 1
    elif month in [6, 7, 8]:
        return 2
    else:
        return 3


def add_features(df):
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["month"] = df["time"].dt.month
    df["dayofyear"] = df["time"].dt.dayofyear
    df["season"] = df["month"].apply(get_season)
    return df


def add_lag_features(df):
    df = df.copy()
    df = df.sort_values("time").reset_index(drop=True)

    lag_columns = [
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "wind_speed_10m_max",
        "wind_gusts_10m_max",
        "shortwave_radiation_sum",
        "et0_fao_evapotranspiration"
    ]

    for col in lag_columns:
        df[f"{col}_lag1"] = df[col].shift(1)

    df = df.dropna().reset_index(drop=True)

    return df


def make_target(df):
    df = df.copy()
    df["rain_target"] = (df["precipitation_sum"] > 0).astype(int)
    return df


def make_X_y(df):
    X = df.drop(columns=LEAKAGE_COLUMNS)
    y = df["rain_target"]
    return X, y


def create_models():
    preprocess = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    models = {
        "Logistic Regression": {
            "pipeline": Pipeline([
                ("prep", preprocess),
                ("feature_selection", SelectKBest(score_func=mutual_info_classif)),
                ("model", LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42
                ))
            ]),
            "params": {
                "feature_selection__k": [5, 7, "all"],
                "model__C": [0.01, 0.1, 1, 10]
            }
        },

        "Decision Tree": {
            "pipeline": Pipeline([
                ("prep", preprocess),
                ("feature_selection", SelectKBest(score_func=mutual_info_classif)),
                ("model", DecisionTreeClassifier(
                    random_state=42,
                    class_weight="balanced"
                ))
            ]),
            "params": {
                "feature_selection__k": [5, 7, "all"],
                "model__max_depth": [3, 5, 7, 10, None],
                "model__min_samples_leaf": [1, 5, 10],
                "model__min_samples_split": [2, 5, 10]
            }
        },

        "Random Forest": {
            "pipeline": Pipeline([
                ("prep", preprocess),
                ("feature_selection", SelectKBest(score_func=mutual_info_classif)),
                ("model", RandomForestClassifier(
                    random_state=42,
                    class_weight="balanced"
                ))
            ]),
            "params": {
                "feature_selection__k": [5, 7, "all"],
                "model__n_estimators": [100, 200],
                "model__max_depth": [5, 10, None],
                "model__min_samples_leaf": [1, 5, 10],
                "model__min_samples_split": [2, 5]
            }
        },

        "Gradient Boosting": {
            "pipeline": Pipeline([
                ("prep", preprocess),
                ("feature_selection", SelectKBest(score_func=mutual_info_classif)),
                ("model", GradientBoostingClassifier(random_state=42))
            ]),
            "params": {
                "feature_selection__k": [5, 7, "all"],
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.03, 0.1],
                "model__max_depth": [2, 3, 5]
            }
        }
    }

    return models


def train_version(X, y, version_name):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = create_models()

    results = []
    best_estimators = {}

    for model_name, item in models.items():
        grid = GridSearchCV(
            estimator=item["pipeline"],
            param_grid=item["params"],
            cv=5,
            scoring="f1",
            n_jobs=-1
        )

        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        best_estimators[model_name] = best_model

        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1]

        results.append({
            "version": version_name,
            "model": model_name,
            "best_params": grid.best_params_,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba)
        })

    return pd.DataFrame(results), best_estimators, X, X_test, y_test


def train_full_pipeline(weather_df):
    df = make_target(weather_df)
    df = add_features(df)

    X_base, y_base = make_X_y(df)
    results_base, estimators_base, X_base_full, X_test_base, y_test_base = train_version(
        X_base, y_base, "base"
    )

    df_lag = add_lag_features(df)
    X_lag, y_lag = make_X_y(df_lag)
    results_lag, estimators_lag, X_lag_full, X_test_lag, y_test_lag = train_version(
        X_lag, y_lag, "with_lag"
    )

    comparison = pd.concat([results_base, results_lag], ignore_index=True)
    comparison = comparison.sort_values(by="f1", ascending=False)

    best_row = comparison.iloc[0]
    best_version = best_row["version"]
    best_model_name = best_row["model"]

    if best_version == "base":
        final_model = estimators_base[best_model_name]
        X_columns = X_base.columns.tolist()
    else:
        final_model = estimators_lag[best_model_name]
        X_columns = X_lag.columns.tolist()

    joblib.dump(final_model, "best_rain_model.pkl")

    comparison.to_csv("model_comparison.csv", index=False)

    return final_model, comparison, best_version, best_model_name, X_columns
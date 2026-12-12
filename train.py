
import json
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]

CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    X = df[features]
    y = df[TARGET]

    return train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42,
    )


def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical),
    ])

    return Pipeline([
        ("preprocessor", preprocessing),
        ("model", model),
    ])


def evaluate(pipe, X_test, y_test):
    predictions = pipe.predict(X_test)

    return {
        "accuracy": round(accuracy_score(y_test, predictions), 3),
        "precision": round(
            precision_score(y_test, predictions, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, predictions, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, predictions, zero_division=0), 3
        ),
        "confusion": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
    }





def group_report(y_true, y_pred, groups):
    results = pd.DataFrame({
        "group": list(groups),
        "actual": list(y_true),
        "predicted": list(y_pred),
    })

    report = []

    for group, subset in results.groupby("group", sort=True):
        actual_churn = int((subset["actual"] == 1).sum())

        true_positives = int(
            ((subset["actual"] == 1) &
             (subset["predicted"] == 1)).sum()
        )

        recall = (
            true_positives / actual_churn
            if actual_churn > 0 else 0.0
        )

        report.append({
            "group": group,
            "customers": len(subset),
            "actual_churn_pct": round(
                subset["actual"].mean() * 100, 1
            ),
            "predicted_churn_pct": round(
                subset["predicted"].mean() * 100, 1
            ),
            "recall": round(recall, 3),
        })

    return pd.DataFrame(report).set_index("group")



def main():
    df = pd.read_csv("out/customers_clean.csv")

    X_train, X_test, y_train, y_test = split_data(df)

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ),
        "tree": DecisionTreeClassifier(
            max_depth=4, random_state=42
        ),
    }

    metrics = {}
    fitted_models = {}

    for name, model in models.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)
        metrics[name] = evaluate(pipe, X_test, y_test)
        fitted_models[name] = pipe

        print(f"\n{name}")
        print(metrics[name])

    # Cross-validation uses training rows only.
    balanced_pipeline = build_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced")
    )

    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=42
    )

    cv_scores = cross_val_score(
        balanced_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
    )

    print(
        "\nBalanced logistic CV F1: "
        f"{cv_scores.mean():.3f} ± {cv_scores.std():.3f}"
    )

    # Deliberate leakage experiment: final_bill_raised is not a
    # valid feature for the normal prediction model.
    leakage_features = FEATURES + ["final_bill_raised"]

    X_train_leak, X_test_leak, y_train_leak, y_test_leak = train_test_split(
        df[leakage_features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42,
    )

    leakage_pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        categorical=CATEGORICAL + ["final_bill_raised"],
    )

    leakage_pipeline.fit(X_train_leak, y_train_leak)
    metrics["leakage"] = evaluate(
        leakage_pipeline, X_test_leak, y_test_leak
    )

    print("\nleakage experiment")
    print(metrics["leakage"])

    # Fairness check on the balanced logistic model.
    balanced_model = fitted_models["logistic_balanced"]
    test_predictions = balanced_model.predict(X_test)

    fairness = group_report(
        y_test,
        test_predictions,
        df.loc[X_test.index, "area_type"],
    )

    print("\nFairness report by area type")
    print(fairness)

    Path("out").mkdir(exist_ok=True)

    with open("out/metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nMetrics saved to out/metrics.json")


if __name__ == "__main__":
    main()

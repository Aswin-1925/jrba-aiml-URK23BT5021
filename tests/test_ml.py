import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train

from sklearn.dummy import DummyClassifier


# ---------- Task 1: Data preparation ----------

def test_clean_customers_row_count():
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)
    assert len(cleaned) == 600


def test_clean_customers_does_not_modify_input():
    raw = prep.load_raw("data/customers.csv")
    original = raw.copy(deep=True)
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, original)


def test_clean_customers_churn_values_are_binary():
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)
    assert set(cleaned["churned"].unique()).issubset({0, 1})


# ---------- Task 2: Churn model ----------

def test_split_data_sizes():
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)
    X_train, X_test, y_train, y_test = train.split_data(cleaned)
    assert len(X_train) == 450
    assert len(X_test) == 150


def test_baseline_model_accuracy():
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)
    X_train, X_test, y_train, y_test = train.split_data(cleaned)

    model = train.build_pipeline(DummyClassifier(strategy="most_frequent"))
    model.fit(X_train, y_train)
    results = train.evaluate(model, X_test, y_test)

    assert results["accuracy"] == 0.733


def test_evaluation_confusion_matrix_shape():
    raw = prep.load_raw("data/customers.csv")
    cleaned = prep.clean_customers(raw)
    X_train, X_test, y_train, y_test = train.split_data(cleaned)

    model = train.build_pipeline(DummyClassifier(strategy="most_frequent"))
    model.fit(X_train, y_train)
    results = train.evaluate(model, X_test, y_test)

    assert len(results["confusion"]) == 2


# ---------- Task 3: Ticket classification ----------

def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_clean_text_removes_punctuation():
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"


def test_ticket_model_metrics():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = tickets.train_and_evaluate(df)

    assert metrics["accuracy"] == 0.967
    assert metrics["macro_f1"] == 0.963


def test_top_words_returns_requested_count():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model()
    model.fit(df["text"], df["category"])

    words = tickets.top_words(model, "billing", 5)
    assert len(words) == 5


def test_ticket_prediction_low_confidence():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model()
    model.fit(df["text"], df["category"])

    category, probability = tickets.predict_ticket(model, "hello")
    assert category == "needs_human"


# ---------- Task 4: Bug fixes ----------

def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(
        ["Yes", " no ", "YES", "No"]
    ) == [1, 0, 1, 0]


def test_encode_labels_rejects_unknown_value():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_split_and_scale_training_data():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12

    X_train, X_test, y_train, y_test, scaler = (
        ml_utils.split_and_scale(X, y)
    )

    assert len(X_train) == 30
    assert len(X_test) == 10
    assert sum(y_test) == 3
    assert X_train.mean(axis=0).tolist() == pytest.approx(
        [0, 0], abs=1e-6
    )


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_confusion_counts():
    result = ml_utils.confusion_counts(
        [1, 0, 1, 1, 0, 0, 1, 0],
        [1, 0, 0, 1, 1, 0, 0, 0],
    )
    assert result == (3, 1, 2, 2)


def test_precision_recall():
    result = ml_utils.precision_recall(
        [1, 0, 1, 1, 0, 0, 1, 0],
        [1, 0, 0, 1, 1, 0, 0, 0],
    )
    assert result == (0.667, 0.5)


def test_precision_recall_zero_denominator():
    assert ml_utils.precision_recall(
        [1, 1, 0], [0, 0, 0]
    ) == (0.0, 0.0)


def test_f1_harmonic_mean():
    assert ml_utils.f1(1, 0.5) == 0.667
    assert ml_utils.f1(0, 0) == 0.0

def test_tickets_main_without_text_shows_usage(capsys):
    result = tickets.main([])
    captured = capsys.readouterr()

    assert result == 1
    assert "Usage:" in captured.err
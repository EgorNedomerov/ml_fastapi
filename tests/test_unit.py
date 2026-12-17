import numpy as np
import pandas as pd

from dataset_loader import ChurnDataset, FEATURE_COLUMNS
from model_trainer import (
    train_churn_model,
    evaluate_churn_model
)


def test_dataset_preparation(small_dataset_path):
    dataset = ChurnDataset(small_dataset_path)

    X_train, X_test, y_train, y_test = (
        dataset.get_train_test_data(
            test_size=0.25,
            random_state=42
        )
    )

    assert len(X_train) > 0
    assert len(X_test) > 0

    assert list(X_train.columns) == FEATURE_COLUMNS
    assert "churn" not in X_train.columns

    total_rows = len(pd.read_csv(small_dataset_path))

    assert len(X_train) + len(X_test) == total_rows
    assert len(y_train) + len(y_test) == total_rows


def test_split_is_reproducible(small_dataset_path):
    dataset = ChurnDataset(small_dataset_path)

    split_1 = dataset.get_train_test_data(
        test_size=0.25,
        random_state=42
    )

    split_2 = dataset.get_train_test_data(
        test_size=0.25,
        random_state=42
    )

    for first, second in zip(split_1, split_2):
        if isinstance(first, pd.DataFrame):
            pd.testing.assert_frame_equal(first, second)
        else:
            pd.testing.assert_series_equal(first, second)


def test_model_training(small_dataset_path):
    dataset = ChurnDataset(small_dataset_path)

    X_train, X_test, y_train, y_test = (
        dataset.get_train_test_data(
            test_size=0.25,
            random_state=42
        )
    )

    pipeline, model_name, model_type, params = (
        train_churn_model(
            X_train,
            y_train,
            model_type="logreg",
            hyperparameters={"max_iter": 400},
            random_state=42
        )
    )

    predictions = pipeline.predict(X_test)

    assert model_type == "logreg"
    assert model_name
    assert len(predictions) == len(X_test)
    assert set(predictions).issubset({0, 1})

    metrics = evaluate_churn_model(
        pipeline=pipeline,
        X_test=X_test,
        y_test=y_test
    )

    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["f1"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1


def test_training_is_reproducible(small_dataset_path):
    dataset = ChurnDataset(small_dataset_path)

    X_train, X_test, y_train, y_test = (
        dataset.get_train_test_data(
            test_size=0.25,
            random_state=42
        )
    )

    first, *_ = train_churn_model(
        X_train,
        y_train,
        model_type="logreg",
        hyperparameters={"max_iter": 400},
        random_state=42
    )

    second, *_ = train_churn_model(
        X_train,
        y_train,
        model_type="logreg",
        hyperparameters={"max_iter": 400},
        random_state=42
    )

    np.testing.assert_allclose(
        first.predict_proba(X_test),
        second.predict_proba(X_test),
        rtol=1e-6,
        atol=1e-8
    )
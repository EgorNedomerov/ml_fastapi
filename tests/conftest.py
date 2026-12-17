from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import main
from dataset_loader import ChurnDataset


PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def small_dataset_path(tmp_path):
    source = PROJECT_DIR / "data" / "churn_dataset.csv"

    df = pd.read_csv(source)

    parts = []

    for churn_value in [0, 1]:
        group = df[df["churn"] == churn_value]

        assert len(group) >= 5, (
            f"Недостаточно клиентов с churn={churn_value}"
        )

        sample = group.sample(
            n=min(20, len(group)),
            random_state=42
        )

        parts.append(sample)

    small_df = pd.concat(
        parts,
        ignore_index=True
    )

    test_csv = tmp_path / "churn_dataset.csv"
    small_df.to_csv(test_csv, index=False)

    return test_csv


@pytest.fixture
def client(monkeypatch, tmp_path, small_dataset_path):
    model_path = tmp_path / "churn_model.joblib"
    history_path = tmp_path / "training_history.json"

    monkeypatch.setattr(
        main,
        "dataset",
        ChurnDataset(small_dataset_path)
    )

    monkeypatch.setattr(
        main,
        "DATASET_FILE_PATH",
        small_dataset_path
    )

    monkeypatch.setattr(
        main,
        "MODEL_FILE_PATH",
        model_path
    )

    monkeypatch.setattr(
        main,
        "TRAINING_HISTORY_FILE_PATH",
        history_path
    )

    empty_state = {
        key: None for key in main.model_state
    }

    empty_state["model_file_path"] = str(model_path)

    monkeypatch.setattr(
        main,
        "model_state",
        empty_state
    )

    with TestClient(main.app) as test_client:
        yield test_client
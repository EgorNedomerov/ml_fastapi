
import json
import main

TEST_CLIENT = {
    "monthly_fee": 49.99,
    "usage_hours": 120.5,
    "support_requests": 2,
    "account_age_months": 14,
    "failed_payments": 0,
    "region": "europe",
    "device_type": "mobile",
    "payment_method": "card",
    "autopay_enabled": 1
}


def test_dataset_preview(client):
    response = client.get("/dataset/preview?limit=3")

    assert response.status_code == 200
    assert response.json()


def test_predict_without_model(client):
    response = client.post(
        "/predict",
        json=TEST_CLIENT
    )

    assert response.status_code == 400
    assert response.json()["code"] == "MODEL_NOT_TRAINED"


def test_invalid_prediction_data(client):
    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422
    assert response.json()["code"] == "VALIDATION_ERROR"


def test_full_churn_pipeline(client):
    # 1. Обучаем модель через API
    train_response = client.post(
        "/model/train?test_size=0.25&random_state=42",
        json={
            "model_type": "logreg",
            "hyperparameters": {
                "max_iter": 400
            }
        }
    )

    assert train_response.status_code == 200, (
        train_response.text
    )

    train_data = train_response.json()

    assert train_data["model_type"] == "logreg"
    assert train_data["model_saved"] is True

    # 2. Проверяем статус
    status_response = client.get("/model/status")

    assert status_response.status_code == 200

    status_data = status_response.json()

    assert status_data["is_trained"] is True
    assert status_data["model_type"] == "logreg"

    # 3. Получаем предсказание
    predict_response = client.post(
        "/predict",
        json=TEST_CLIENT
    )

    assert predict_response.status_code == 200, (
        predict_response.text
    )

    predict_data = predict_response.json()

    assert predict_data["count"] == 1

    prediction = predict_data["predictions"][0]

    assert prediction["predicted_churn"] in [0, 1]

    assert 0 <= prediction["churn_probability"] <= 1

    # 4. Проверяем сохранённые файлы
    assert main.MODEL_FILE_PATH.exists()
    assert main.TRAINING_HISTORY_FILE_PATH.exists()

    history = json.loads(
        main.TRAINING_HISTORY_FILE_PATH.read_text(
            encoding="utf-8"
        )
    )

    assert len(history) == 1
    assert history[0]["model_type"] == "logreg"

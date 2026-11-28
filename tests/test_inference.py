from unittest.mock import Mock
from sklearn.ensemble import IsolationForest
import pandas as pd
from src.fareaudit import inference
from src.fareaudit.features import encode_features
from src.fareaudit.schemas import TripInput
import pytest


VALID_TRIP ={
    "trip_distance" :12.5,
    "fare_amount" : 45,
    "tip_amount" : 5,
    "total_amount" : 55,
    "pickup_hour" : 14,
    "payment_type" : 1
}

def test_predict_trip_anomaly(monkeypatch):
    trip = TripInput(**VALID_TRIP)

    #un faux objet qui va imiter mon modèle
    fake_model=Mock(spec=IsolationForest)

    #definir le comportement de mon fake model
    fake_model.predict.return_value = [-1]
    fake_model.decision_function.return_value = [-0.08]

    monkeypatch.setattr(inference,
                        "load_model" ,
                        lambda: {"model" :fake_model,
                                 "feature_columns": []}
    )
    fake_X = pd.DataFrame([])
    monkeypatch.setattr(inference,"prepare_trip_features",
                        lambda trip, feature_columns: fake_X)

    result = inference.predict_trip(trip)

    assert result ==  {     "prediction": -1,
                            "is_anomaly": True,
                            "anomaly_score": -0.08,
                        }

    fake_model.predict.assert_called_once_with(fake_X)
    fake_model.decision_function.assert_called_once_with(fake_X)


@pytest.mark.parametrize("payment_type", range(7))
def test_prepare_trip_features_matches_evaluation(payment_type):
    known_trip = TripInput(**VALID_TRIP)
    other_known_trip = known_trip.model_copy(update={"payment_type": 2})
    trip = TripInput(**{**VALID_TRIP, "payment_type": payment_type})
    train = pd.DataFrame([known_trip.model_dump(), other_known_trip.model_dump()])
    test = pd.DataFrame([trip.model_dump()])

    train_features, test_features = encode_features(train, test)
    feature_columns = train_features.columns.tolist()
    payment_columns = [f"payment_type_{code}" for code in range(7)]
    actual_payment_columns = [
        column for column in feature_columns if column.startswith("payment_type_")
    ]
    assert actual_payment_columns == payment_columns
    assert train_features["payment_type_6"].tolist() == [0, 0]

    actual = inference.prepare_trip_features(trip, feature_columns)
    expected_indicators = [int(code == payment_type) for code in range(7)]
    pd.testing.assert_frame_equal(actual, test_features)
    assert actual.loc[0, payment_columns].tolist() == expected_indicators


def test_prepare_trip_features_supports_an_existing_model_without_payment_type_6():
    trip = TripInput(**{**VALID_TRIP, "payment_type": 6})
    payment_columns = [f"payment_type_{code}" for code in range(5)]
    feature_columns = [
        "trip_distance",
        "fare_amount",
        "tip_amount",
        "total_amount",
        "pickup_hour",
        *payment_columns,
    ]

    actual = inference.prepare_trip_features(trip, feature_columns)

    assert actual.columns.tolist() == feature_columns
    assert actual.loc[0, payment_columns].tolist() == [0] * len(payment_columns)

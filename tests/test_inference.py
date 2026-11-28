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

@pytest.mark.parametrize(("payment_type", "expected_indicators"), [(1, [1, 0]), (6, [0, 0])])
def test_prepare_trip_features_matches_evaluation(payment_type, expected_indicators):
    known_trip = TripInput(**VALID_TRIP)
    other_known_trip = known_trip.model_copy(update={"payment_type": 2})
    trip = TripInput(**{**VALID_TRIP, "payment_type": payment_type})
    train = pd.DataFrame([known_trip.model_dump(), other_known_trip.model_dump()])
    test = pd.DataFrame([trip.model_dump()])

    train_features, test_features = encode_features(train, test)
    actual = inference.prepare_trip_features(trip, train_features.columns.tolist())

    pd.testing.assert_frame_equal(actual, test_features)
    assert actual.loc[0, ["payment_type_1", "payment_type_2"]].tolist() == expected_indicators

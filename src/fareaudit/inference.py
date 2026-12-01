from functools import lru_cache
from threading import Lock
from typing import Any

import joblib
import pandas as pd

from .config import MODEL_PATH
from .features import align_trip_features
from .schemas import TripInput

_model_load_lock = Lock()


@lru_cache(maxsize=1)
def load_model() -> dict[str, Any]:
    """Charge le modèle sauvegardé une fois par processus."""

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def prepare_trip_features(
    trip: TripInput,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Transforme une course dans le format attendu par le modèle."""

    return align_trip_features(pd.DataFrame([trip.model_dump()]), feature_columns)


def predict_trip(trip: TripInput) -> dict:
    """Prédit si une course est anormale."""

    with _model_load_lock:
        donnees_modele = load_model()

    model = donnees_modele["model"]
    feature_columns = donnees_modele["feature_columns"]

    X = prepare_trip_features(trip, feature_columns)

    prediction = int(model.predict(X)[0])
    score = float(model.decision_function(X)[0])

    return {
        "prediction": prediction,
        "is_anomaly": prediction == -1,
        "anomaly_score": score,
    }

import pandas as pd
from .config import MODEL_FEATURES, TEST_SIZE ,PAYMENT_LABELS

def chronological_split(df, test_size=TEST_SIZE):
    # Trier les trajets par date
    ordered = df.sort_values(
        "tpep_pickup_datetime"
    ).reset_index(drop=True)

    if len(ordered) < 2:
        raise ValueError(
            "Il faut au moins deux trajets"
        )

    # Position de la séparation 80/20
    cutoff_idx = int(
        len(ordered) * (1 - test_size)
    )

    cutoff_idx = max(
        1,
        min(cutoff_idx, len(ordered) - 1)
    )

    cutoff_time = ordered.iloc[
        cutoff_idx
    ]["tpep_pickup_datetime"]

    # Trajets anciens : entraînement
    train_df = ordered.loc[
        ordered["tpep_pickup_datetime"] < cutoff_time
    ].copy()

    # Trajets récents : test
    test_df = ordered.loc[
        ordered["tpep_pickup_datetime"] >= cutoff_time
    ].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Séparation chronologique impossible"
        )

    return train_df, test_df


def encode_trip_features(trips: pd.DataFrame) -> pd.DataFrame:
    features = trips[MODEL_FEATURES].copy()
    features["payment_type"] = pd.Categorical(
        features["payment_type"],
        categories=list(PAYMENT_LABELS),
    )

    return pd.get_dummies(
        features,
        columns=["payment_type"],
        dtype=int,
    )

def align_trip_features(trips: pd.DataFrame, feature_columns) -> pd.DataFrame:
    """Aligne les colonnes et encode un paiement inédit avec des zéros."""
    return encode_trip_features(trips).reindex(
        columns=feature_columns,
        fill_value=0
    )


def encode_features(train_df, test_df):
    X_train = encode_trip_features(train_df)
    X_test = align_trip_features(test_df, X_train.columns)
    return X_train, X_test

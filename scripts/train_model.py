import json
from pathlib import Path

import joblib
import pandas as pd

from src.fareaudit.config import (
    DATA_PATH,
    MODEL_PATH,
    PROJECT_ROOT,
    RANDOM_STATE,
    SAMPLE_SIZE,
)
from src.fareaudit.data_loader import load_sample
from src.fareaudit.data_preprocessing import prepare_data
from src.fareaudit.features import chronological_split, encode_features
from src.fareaudit.modeling import train_model, predict_test


EVALUATION_DIR = PROJECT_ROOT / "data" / "processed" / "evaluation"


def evaluate_results(results_df: pd.DataFrame, output_dir: Path) -> None:
    """Compare les alertes du modèle et des règles sur le jeu de test."""
    model_alerts = results_df["anomaly_ml"]
    rule_alerts = results_df["anomaly_rules"]
    model_only = model_alerts & ~rule_alerts
    rules_only = rule_alerts & ~model_alerts

    metrics = {
        "test_trips": len(results_df),
        "model_alerts": int(model_alerts.sum()),
        "rule_alerts": int(rule_alerts.sum()),
        "alerts_by_both": int((model_alerts & rule_alerts).sum()),
        "alerts_by_model_only": int(model_only.sum()),
        "alerts_by_rules_only": int(rules_only.sum()),
    }

    cases_per_group = 20
    model_cases = results_df.loc[model_only].nsmallest(cases_per_group, "anomaly_score")
    rule_cases = results_df.loc[rules_only]
    sampled_rule_cases = rule_cases.sample(
        n=min(cases_per_group, len(rule_cases)), random_state=RANDOM_STATE
    )
    cases_to_review = pd.concat(
        [
            model_cases.assign(review_group="model_only"),
            sampled_rule_cases.assign(review_group="rules_only"),
        ],
        ignore_index=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    cases_to_review.to_csv(output_dir / "cases_to_review.csv", index=False)


def save_model(model, X_train, train_df):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "feature_columns": X_train.columns.tolist(),
            "train_end_date": str(train_df["tpep_pickup_datetime"].max()),
        },
        MODEL_PATH,
    )


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset introuvable : {DATA_PATH}")

    df = load_sample(DATA_PATH, sample_size=SAMPLE_SIZE)
    df = prepare_data(df)

    train_df, test_df = chronological_split(df)

    if train_df["tpep_pickup_datetime"].max() >= test_df["tpep_pickup_datetime"].min():
        raise ValueError("Chevauchement temporel entre train et test")

    X_train, X_test = encode_features(train_df, test_df)

    model = train_model(X_train)
    anomalies, scores = predict_test(model, X_test)

    results_df = test_df.assign(
        anomaly_ml=anomalies,
        anomaly_score=scores,
    )

    evaluate_results(results_df, EVALUATION_DIR)
    save_model(model, X_train, train_df)


if __name__ == "__main__":
    main()

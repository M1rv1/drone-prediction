"""
Compare two CatBoost models on the same time period and test rows.

Example:
    # These artifact names are for HORIZON_HOURS=20.
    py -3.14 -m backend.model.compare_models `
    --old backend/model/air_prediction_will_start_next_20h.cbm `
    --old-threshold backend/model/threshold_will_start_next_20h.json `
    --new backend/model/air_prediction_will_start_next_20h_Prediction_2.cbm `
    --new-threshold backend/model/threshold_will_start_next_20h_Prediction_2.json `
    --start 2026-09-01 `
    --end 2026-11-23
"""

import argparse
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd
from catboost import CatBoostClassifier, Pool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import EXCLUDED_REGIONS, TARGET_COL, settings


def load_threshold(path: Path) -> float:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file).get("threshold")
    if value is None:
        raise ValueError(f"В {path} нет поля threshold")
    threshold = float(value)
    if not 0 <= threshold <= 1:
        raise ValueError(f"Некорректный threshold в {path}: {threshold}")
    return threshold


def evaluate(
    model_path: Path,
    threshold_path: Path,
    test_df: pd.DataFrame,
) -> dict:
    threshold = load_threshold(threshold_path)
    model = CatBoostClassifier()
    model.load_model(str(model_path))

    features = [
        column
        for column in test_df.columns
        if column not
        in [
            TARGET_COL,
            "date",
            "_dt",
            "hour",
            "exp_time_weight",
            "alert",
        ]
        and not column.startswith("will_start_next_")
    ]
    test_pool = Pool(
        test_df[features],
        test_df[TARGET_COL],
        weight=test_df["exp_time_weight"],
        cat_features=["region", "lunar_phase"],
    )

    probabilities = model.predict_proba(test_pool)[:, 1]
    predicted = probabilities >= threshold
    y_true = test_df[TARGET_COL].astype("int64").to_numpy()

    predicted_positive_count = int(predicted.sum())
    true_positive_count = int(((y_true == 1) & predicted).sum())
    false_positive_count = predicted_positive_count - true_positive_count
    true_negative_count = int(((y_true == 0) & ~predicted).sum())
    false_negative_count = int(((y_true == 1) & ~predicted).sum())

    precision = (
        true_positive_count / predicted_positive_count
        if predicted_positive_count
        else None
    )
    recall = (
        true_positive_count / int((y_true == 1).sum())
        if int((y_true == 1).sum())
        else None
    )
    prauc = float(model.eval_metrics(test_pool, metrics=["PRAUC"])["PRAUC"][-1])
    weights = test_df["exp_time_weight"].astype("float64")
    baseline_prauc = (
        float(((y_true == 1) * weights).sum() / weights.sum())
        if weights.sum() > 0
        else 0.0
    )

    return {
        "threshold": threshold,
        "prauc": prauc,
        "precision": precision,
        "recall": recall,
        "predicted_positive_count": predicted_positive_count,
        "true_positive_count": true_positive_count,
        "false_positive_count": false_positive_count,
        "true_negative_count": true_negative_count,
        "false_negative_count": false_negative_count,
        "prauc_uplift": prauc - baseline_prauc,
        "prauc_ratio": prauc / baseline_prauc if baseline_prauc else float("inf"),
    }


def print_model_metrics(name: str, metrics: dict) -> None:
    print(f"[{name}]")
    print(f"threshold: {metrics['threshold']:.5f}")
    print(f"PRAUC: {metrics['prauc']:.5f}")
    print(
        "precision: "
        f"{metrics['precision']:.5f}"
        if metrics["precision"] is not None
        else "precision: undefined (no positive predictions)"
    )
    print(
        "recall: "
        f"{metrics['recall']:.5f}"
        if metrics["recall"] is not None
        else "recall: undefined (no positive targets)"
    )
    print(f"predicted positives: {metrics['predicted_positive_count']:,}")
    print(f"true positives: {metrics['true_positive_count']:,}")
    print(f"false positives: {metrics['false_positive_count']:,}")
    print(f"true negatives: {metrics['true_negative_count']:,}")
    print(f"false negatives: {metrics['false_negative_count']:,}")
    print(f"PRAUC uplift: {metrics['prauc_uplift']:+.5f}")
    print(f"PRAUC/weighted baseline: {metrics['prauc_ratio']:.5f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Сравнить две CatBoost-модели на одном временном периоде."
    )
    parser.add_argument("--old", required=True, type=Path)
    parser.add_argument("--old-threshold", required=True, type=Path)
    parser.add_argument("--new", required=True, type=Path)
    parser.add_argument("--new-threshold", required=True, type=Path)
    parser.add_argument(
        "--start",
        required=True,
        help="Начало периода включительно, например 2026-09-01",
    )
    parser.add_argument(
        "--end",
        required=True,
        help="Конец периода включительно, например 2026-11-23",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    old_model = args.old.resolve()
    new_model = args.new.resolve()
    old_threshold = args.old_threshold.resolve()
    new_threshold = args.new_threshold.resolve()

    for path in [old_model, new_model, old_threshold, new_threshold]:
        if not path.exists():
            raise FileNotFoundError(f"Файл не найден: {path}")

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end) + pd.Timedelta(hours=23)

    with duckdb.connect(str(settings.db_path), read_only=True) as con:
        df = con.execute("SELECT * FROM actual").df()

    df = df[~df["region"].isin(EXCLUDED_REGIONS)].copy()
    df["_dt"] = (
        pd.to_datetime(df["date"])
        + pd.to_timedelta(df["hour"], unit="h")
    )
    test_df = df[
        (df["_dt"] >= start)
        & (df["_dt"] <= end)
        & df[TARGET_COL].notna()
    ].copy()

    if test_df.empty:
        raise ValueError(
            f"В периоде {start} - {end} нет строк с готовым {TARGET_COL}"
        )

    print(
        f"Period: {start:%Y-%m-%d %H}:00 - "
        f"{end:%Y-%m-%d %H}:00"
    )
    print(f"Test rows: {len(test_df):,}")
    positive_count = int(test_df[TARGET_COL].sum())
    print(
        f"Positive rows: {positive_count:,} "
        f"({positive_count / len(test_df):.2%})"
    )
    print()

    old_metrics = evaluate(old_model, old_threshold, test_df)
    new_metrics = evaluate(new_model, new_threshold, test_df)

    print_model_metrics("old model", old_metrics)
    print()
    print_model_metrics("new model", new_metrics)

    for metric_name in ["prauc", "precision", "recall"]:
        old_value = old_metrics[metric_name]
        new_value = new_metrics[metric_name]
        if old_value is None or new_value is None:
            continue
        print(
            f"{metric_name} difference (new - old): "
            f"{new_value - old_value:+.5f}"
        )


if __name__ == "__main__":
    main()

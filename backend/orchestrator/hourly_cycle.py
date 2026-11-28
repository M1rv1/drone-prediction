"""
Main hourly cycle (Stage 2): runs every hour at XX:05 MSK.
1. Append features for past hour (get_actual_ds_1h)
2. Evaluate previous forecast vs actual (compare_log)
3. Make new predictions for the configured horizon (predict)
"""
import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
from backend.config import settings, TZ
from backend.db import get_write_connection, get_read_connection
from zoneinfo import ZoneInfo
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss


async def run_hourly_cycle() -> dict:
    """
    Execute the complete hourly pipeline.

    Runs at XX:05 MSK so that data for (XX-1):00 hour is available.
    """
    from zoneinfo import ZoneInfo

    moscow_tz = ZoneInfo(TZ)
    now = datetime.now(moscow_tz)
    forecast_hour = now.replace(minute=0, second=0, microsecond=0)
    past_hour = forecast_hour - timedelta(hours=1)

    print(f"[hourly_cycle] Starting for hour {past_hour:%Y-%m-%d %H}:00 MSK")

    results = {}

    # Step 1: Append features for past hour
    print("[hourly_cycle] Step 1/3: Appending features for past hour...")
    results["features_appended"] = await append_features_1h(past_hour)

    # Step 2: Evaluate previous forecast (made 1 hour ago) against actual
    print("[hourly_cycle] Step 2/3: Evaluating previous forecast...")
    results["evaluation"] = await evaluate_previous_forecast(past_hour)

    # Step 3: Make new predictions for next HORIZON_HOURS hours
    print("[hourly_cycle] Step 3/3: Making new predictions...")
    results["predictions_made"] = await make_predictions(forecast_hour)

    print(f"[hourly_cycle] Completed: {results}")
    return results


async def append_features_1h(past_hour: datetime) -> int:
    """
    Run get_actual_ds_1h pipeline for a single past hour.
    Appends one row per region (89 rows) to actual table.
    """
    import importlib.util

    pipeline_path = Path(__file__).resolve().parents[1] / "pipeline" / "get_actual_ds_1h.py"
    spec = importlib.util.spec_from_file_location("hourly_pipeline", pipeline_path)
    pipeline_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline_module)

    Getting1hDataSet = pipeline_module.Getting1hDataSet

    # Run in executor to avoid blocking event loop
    loop = asyncio.get_event_loop()

    def _run():
        dataset = Getting1hDataSet(past_hour=past_hour)
        result_df = dataset.main()
        return len(result_df)

    count = await loop.run_in_executor(None, _run)
    print(f"[hourly_cycle] Appended {count} rows to actual")
    return count




async def evaluate_previous_forecast(past_hour: datetime) -> dict:
    """
    Evaluate the forecast made 20 hours before past_hour.

    Target:
    A new event starts in the region during hours T+1 ... T+20.
    A new event start is defined as an alert preceded by a gap > 3 hours.

    Metrics:
    - AP (Average Precision)
    - Brier Score
    - Precision at the saved model threshold
    - Recall at the saved model threshold
    - False Positives at the saved model threshold
    """

    HORIZON_HOURS = 20
    GAP_HOURS = 3

    moscow_tz = ZoneInfo(TZ)

    # The forecast origin is 20 hours before the latest completed hour.
    forecast_for = past_hour - timedelta(hours=HORIZON_HOURS)

    # Database timestamps are compared as local, timezone-naive timestamps.
    forecast_dt = forecast_for.astimezone(moscow_tz).replace(tzinfo=None)
    actual_start_dt = forecast_dt - timedelta(hours=GAP_HOURS)
    actual_end_dt = forecast_dt + timedelta(hours=HORIZON_HOURS)

    with get_read_connection() as con:
        # 1. Load predictions made at the required forecast origin.
        preds = con.execute(
            """
            SELECT region, probability, model_version
            FROM predictions
            WHERE forecast_date = ? AND forecast_hour = ?
            ORDER BY region
            """,
            [
                forecast_for.strftime("%Y-%m-%d"),
                forecast_for.hour,
            ],
        ).df()

        if preds.empty:
            print(
                f"[hourly_cycle] No predictions found for "
                f"{forecast_for:%Y-%m-%d %H}:00"
            )
            return {"status": "no_predictions", "evaluated": 0}

        # 2. Load actual hourly alerts:
        #    three hours before forecast origin are needed to identify
        #    whether the first future alert is a genuinely new event.
        actuals = con.execute(
            """
            SELECT
                region,
                CAST(date AS TIMESTAMP) + hour * INTERVAL '1 hour' AS dt,
                alert
            FROM actual
            WHERE
                CAST(date AS TIMESTAMP) + hour * INTERVAL '1 hour'
                    >= ?
                AND
                CAST(date AS TIMESTAMP) + hour * INTERVAL '1 hour'
                    <= ?
            """,
            [actual_start_dt, actual_end_dt],
        ).df()

    if actuals.empty:
        print("[hourly_cycle] No actual data available yet")
        return {"status": "no_actuals", "evaluated": 0}

    # 3. Keep only regions present in the forecast.
    actuals = actuals[actuals["region"].isin(preds["region"])].copy()

    # Each region must have all 24 hourly rows:
    # 3 hours before forecast origin, forecast origin hour,
    # and 20 hours after forecast origin.
    expected_timestamps = {
        forecast_dt - timedelta(hours=hours)
        for hours in range(GAP_HOURS, -HORIZON_HOURS - 1, -1)
    }

    missing_regions = []

    for region in preds["region"]:
        region_actuals = actuals[
            actuals["region"] == region
        ]

        actual_timestamps = set(region_actuals["dt"])

        missing_hours = expected_timestamps - actual_timestamps

        if missing_hours:
            missing_regions.append(region)

    if missing_regions:
        print(
            f"[hourly_cycle] Forecast not mature or actual data incomplete: "
            f"{len(missing_regions)} regions missing complete "
            f"24h actual data"
        )
        return {
            "status": "waiting_for_actuals",
            "evaluated": 0,
            "missing_regions": len(missing_regions),
        }

    # 4. Identify actual event starts using the same >3h gap rule
    #    used when creating will_start_next_20h.
    if actuals["alert"].isna().any():
        print("[hourly_cycle] Evaluation skipped: NULL values found in actual.alert")
        return {
            "status": "incomplete_alert_data",
            "evaluated": 0,
            }

    if not actuals["alert"].isin([0, 1]).all():
        raise ValueError("Unexpected values in actual.alert")

    events = actuals[actuals["alert"] == 1].copy()
    events = events.sort_values(["region", "dt"])

    events["previous_event_dt"] = (
        events.groupby("region")["dt"].shift(1)
    )

    events["is_start_event"] = (
        events["previous_event_dt"].isna()
        | (
            events["dt"] - events["previous_event_dt"]
            > timedelta(hours=GAP_HOURS)
        )
    )

    # Only starts strictly after T and up to and including T+20 count.
    future_starts = events[
        events["is_start_event"]
        & (events["dt"] > forecast_dt)
        & (events["dt"] <= actual_end_dt)
    ]

    positive_regions = set(future_starts["region"].unique())

    # 5. Build one actual target per forecast region.
    merged = preds.copy()
    merged["actual_target"] = (
        merged["region"].isin(positive_regions).astype(int)
    )

    merged["probability"] = pd.to_numeric(
        merged["probability"], errors="coerce"
    )

    merged = merged.dropna(subset=["probability"])

    if merged.empty:
        return {"status": "no_valid_predictions", "evaluated": 0}

    if not merged["probability"].between(0, 1).all():
        raise ValueError("Prediction probabilities must be between 0 and 1")

    y_true = merged["actual_target"].to_numpy(dtype=int)
    y_prob = merged["probability"].to_numpy(dtype=float)

    # 6. Read the model's saved decision threshold.

    with settings.threshold_path.open("r", encoding="utf-8") as file:
        threshold_metadata = json.load(file)

    if "threshold" not in threshold_metadata:
        raise KeyError("Threshold metadata does not contain 'threshold'")

    threshold = float(threshold_metadata["threshold"])

    if not 0 <= threshold <= 1:
        raise ValueError(f"Invalid threshold value: {threshold}")

    # 7. Calculate metrics.
    # AP is undefined when there are no actual positive cases.
    ap = (
        float(average_precision_score(y_true, y_prob))
        if y_true.sum() > 0
        else None
    )

    # Brier Score is defined even when there are no positive cases.
    brier = float(brier_score_loss(y_true, y_prob))

    y_pred = (y_prob >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    precision = (
        float(tp / (tp + fp))
        if (tp + fp) > 0
        else None
    )

    recall = (
        float(tp / (tp + fn))
        if (tp + fn) > 0
        else None
    )

    # 8. Save metrics for this individual 20-hour forecast.
    model_version = merged["model_version"].iloc[0]
    ts = datetime.now(moscow_tz)

    metrics = [
        ("AP", ap),
        ("Brier_Score", brier),
        (f"Precision@{threshold:.4f}", precision),
        (f"Recall@{threshold:.4f}", recall),
        (f"FP@{threshold:.4f}", float(fp)),
    ]

    with get_write_connection() as wcon:
        for metric_name, metric_value in metrics:
            wcon.execute(
                """
                INSERT INTO metrics_log
                    (ts, model_version, metric_name, metric_value, dataset)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    ts,
                    model_version,
                    metric_name,
                    metric_value,
                    "hourly_eval_20h",
                ],
            )

    evaluated = len(merged)
    positives = int(y_true.sum())

    print(
        f"[hourly_cycle] 20h evaluation for "
        f"{forecast_for:%Y-%m-%d %H}:00: "
        f"regions={evaluated}, positives={positives}, "
        f"AP={ap}, Brier={brier:.4f}, "
        f"Precision={precision}, Recall={recall}, FP={fp}, "
        f"threshold={threshold:.4f}"
    )

    return {
        "status": "success",
        "forecast_for": forecast_for.isoformat(),
        "evaluated": evaluated,
        "positive_cases": positives,
        "AP": ap,
        "Brier_Score": brier,
        "precision": precision,
        "recall": recall,
        "FP": fp,
        "threshold": threshold,
        "model_version": model_version,
    }




async def make_predictions(start_hour: datetime) -> int:
    """
    Generate one next-HORIZON_HOURS prediction per region using the latest
    available actual features.
    """
    from catboost import CatBoostClassifier, Pool
    from zoneinfo import ZoneInfo

    loop = asyncio.get_event_loop()

    def _predict_batch() -> int:
        model = CatBoostClassifier()
        model.load_model(str(settings.model_path))

        with get_read_connection() as con:
            latest_hour = con.execute(
                """
                SELECT MAX(CAST(date AS TIMESTAMP) + hour * INTERVAL '1 hour')
                FROM actual
            """
            ).fetchone()[0]

            if latest_hour is None:
                raise ValueError("No data in actual table")

            features_df = con.execute(
                f"""
                SELECT * EXCLUDE (
                    alert, "{settings.target_col}", exp_time_weight
                )
                FROM actual
                WHERE CAST(date AS TIMESTAMP) + hour * INTERVAL '1 hour' = ?
            """,
                [latest_hour],
            ).df()

        if features_df.empty:
            raise ValueError("No features found for latest hour")

        historical_target_columns = [
            column
            for column in features_df.columns
            if column.startswith("will_start_next_")
        ]
        if historical_target_columns:
            features_df = features_df.drop(columns=historical_target_columns)

        # Prepare features for prediction
        CAT_FEATURES = ["region", "lunar_phase"]
        FEATURES = [c for c in features_df.columns if c not in ["date", "hour"]]

        pool = Pool(features_df[FEATURES], cat_features=CAT_FEATURES)
        probabilities = model.predict_proba(pool)[:, 1]
        forecast_date = start_hour.strftime("%Y-%m-%d")
        forecast_hour = start_hour.hour
        try:
            with settings.threshold_path.open("r", encoding="utf-8") as file:
                threshold_metadata = json.load(file)
            model_version = threshold_metadata.get(
                "model_version",
                "Prediction_1",
            )
        except (OSError, json.JSONDecodeError):
            model_version = "Prediction_1"
        predictions = [
            {
                "region": row["region"],
                "forecast_date": forecast_date,
                "forecast_hour": forecast_hour,
                "probability": float(probabilities[idx]),
                "model_version": model_version,
            }
            for idx, (_, row) in enumerate(features_df.iterrows())
        ]

        # Batch insert
        with get_write_connection() as con:
            for pred in predictions:
                con.execute(
                    """
                    INSERT OR REPLACE INTO predictions
                    (region, forecast_date, forecast_hour, probability, model_version, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        pred["region"],
                        pred["forecast_date"],
                        pred["forecast_hour"],
                        pred["probability"],
                        pred["model_version"],
                        datetime.now(ZoneInfo(TZ)),
                    ],
                )

        return len(predictions)

    count = await loop.run_in_executor(None, _predict_batch)
    print(f"[hourly_cycle] Made {count} predictions")
    return count


if __name__ == "__main__":
    import asyncio
    from zoneinfo import ZoneInfo

    async def test():
        moscow_tz = ZoneInfo(TZ)
        past = datetime.now(moscow_tz).replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
        await run_hourly_cycle()

    asyncio.run(test())

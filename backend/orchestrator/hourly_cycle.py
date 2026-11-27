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

from backend.config import settings, TZ
from backend.db import get_write_connection, get_read_connection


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
    Compare predictions made for past_hour with actual alerts from Telegram.

    The forecast for past_hour was made at (past_hour - 1h) and stored in predictions.
    Now we have the actual 'alert' value in the actual table.
    """
    from zoneinfo import ZoneInfo

    moscow_tz = ZoneInfo(TZ)
    forecast_for = past_hour

    with get_read_connection() as con:
        # Get predictions made for this hour
        preds = con.execute(
            """
            SELECT region, probability, model_version
            FROM predictions
            WHERE forecast_date = ? AND forecast_hour = ?
            ORDER BY region
            """,
            [forecast_for.strftime("%Y-%m-%d"), forecast_for.hour],
        ).df()

        if preds.empty:
            print("[hourly_cycle] No predictions found for this hour")
            return {"status": "no_predictions", "evaluated": 0}

        # Get actual alerts from actual table
        actuals = con.execute(
            """
            SELECT region, alert
            FROM actual
            WHERE date = ? AND hour = ?
            """,
            [forecast_for.strftime("%Y-%m-%d"), forecast_for.hour],
        ).df()

        if actuals.empty:
            print("[hourly_cycle] No actual data yet for this hour")
            return {"status": "no_actuals", "evaluated": 0}

        # Merge predictions with actuals
        merged = preds.merge(actuals, on="region", how="inner")

        # Calculate metrics
        from sklearn.metrics import precision_score, recall_score, average_precision_score

        y_true = merged["alert"].values
        y_prob = merged["probability"].values

        # PRAUC
        prauc = average_precision_score(y_true, y_prob) if y_true.sum() > 0 else 0.0

        # Precision/Recall at default threshold (0.5)
        y_pred_50 = (y_prob >= 0.5).astype(int)
        precision_50 = precision_score(y_true, y_pred_50, zero_division=0)
        recall_50 = recall_score(y_true, y_pred_50, zero_division=0)

        # Log to metrics_log
        model_version = merged["model_version"].iloc[0] if not merged.empty else "unknown"
        ts = datetime.now(moscow_tz)

        try:
            with get_write_connection() as wcon:
                for metric_name, metric_value in [
                    ("PRAUC", prauc),
                    ("precision@0.5", precision_50),
                    ("recall@0.5", recall_50),
                ]:
                    wcon.execute(
                        """
                        INSERT INTO metrics_log (ts, model_version, metric_name, metric_value, dataset)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        [ts, model_version, metric_name, float(metric_value), "hourly_eval"],
                    )
        except Exception as error:
            print(
                "[hourly_cycle] Не удалось записать метрики после "
                f"{error}; цикл продолжится"
            )

        evaluated = len(merged)
        print(f"[hourly_cycle] Evaluated {evaluated} regions: PRAUC={prauc:.4f}, P@0.5={precision_50:.4f}, R@0.5={recall_50:.4f}")

        return {
            "status": "success",
            "evaluated": evaluated,
            "PRAUC": float(prauc),
            "precision@0.5": float(precision_50),
            "recall@0.5": float(recall_50),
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

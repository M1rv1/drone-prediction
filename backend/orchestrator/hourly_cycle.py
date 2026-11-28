"""
Main hourly cycle (Stage 2): runs every hour at XX:05 MSK.
1. Append features for past hour (get_actual_ds_1h)
2. Evaluate the matured forecast against its attack-start target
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

    # Target labels become available only after the forecast horizon is complete.
    print("[hourly_cycle] Step 2/3: Evaluating previous forecast...")
    evaluation_hour = past_hour - timedelta(hours=settings.horizon_hours)
    results["evaluation"] = await evaluate_previous_forecast(evaluation_hour)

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
    Compare predictions for past_hour with its matured attack-start target.

    Predictions for this hour estimate whether an attack starts within the
    configured horizon. The corresponding target is available only after that
    horizon has elapsed.
    """
    from zoneinfo import ZoneInfo

    moscow_tz = ZoneInfo(TZ)
    forecast_for = past_hour

    with get_read_connection() as con:
        # Get predictions made for this hour
        preds = con.execute(
            """
            SELECT region, probability, threshold, model_version
            FROM predictions
            WHERE forecast_date = ? AND forecast_hour = ?
            ORDER BY region
            """,
            [forecast_for.strftime("%Y-%m-%d"), forecast_for.hour],
        ).df()

        if preds.empty:
            print("[hourly_cycle] No predictions found for this hour")
            return {"status": "no_predictions", "evaluated": 0}

        target_column = '"' + settings.target_col.replace('"', '""') + '"'
        actuals = con.execute(
            f"""
            SELECT region, {target_column} AS target_value
            FROM actual
            WHERE date = ? AND hour = ? AND {target_column} IS NOT NULL
            """,
            [forecast_for.strftime("%Y-%m-%d"), forecast_for.hour],
        ).df()

        if actuals.empty:
            print("[hourly_cycle] No ready attack-start targets for this hour")
            return {"status": "no_ready_targets", "evaluated": 0}

        # Merge predictions with actuals
        merged = preds.merge(actuals, on="region", how="inner")
        if merged.empty:
            print("[hourly_cycle] No regions overlap between predictions and actuals")
            return {"status": "no_matching_regions", "evaluated": 0}

        # Calculate metrics
        from sklearn.metrics import (
            average_precision_score,
            brier_score_loss,
            precision_score,
            recall_score,
        )

        ts = datetime.now(moscow_tz)
        evaluations = []
        skipped_versions = []

        for model_version, model_rows in merged.groupby("model_version", dropna=False):
            model_version = str(model_version) if model_version is not None else "unknown"
            thresholds = model_rows["threshold"].dropna().astype(float).unique()
            if len(thresholds) > 1:
                raise ValueError(
                    f"Predictions for {model_version} use inconsistent thresholds"
                )
            if len(thresholds) == 1:
                threshold = float(thresholds[0])
            else:
                threshold = _load_saved_threshold(model_version)
                if threshold is None:
                    print(
                        "[hourly_cycle] No saved threshold found for "
                        f"model {model_version}; skipping its metrics"
                    )
                    skipped_versions.append(model_version)
                    continue

            if not 0 <= threshold <= 1:
                raise ValueError(
                    f"Saved threshold for {model_version} is outside [0, 1]"
                )

            y_true = model_rows["target_value"].astype(int).to_numpy()
            y_prob = model_rows["probability"].astype(float).to_numpy()
            y_pred = (y_prob >= threshold).astype(int)
            y_pred_50 = (y_prob >= 0.5).astype(int)
            ap = average_precision_score(y_true, y_prob) if y_true.sum() > 0 else 0.0
            brier = brier_score_loss(y_true, y_prob)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            false_positives = int(((y_true == 0) & (y_pred == 1)).sum())

            metrics = {
                "AP": float(ap),
                "PRAUC": float(ap),
                "Brier Score": float(brier),
                "Precision": float(precision),
                "Recall": float(recall),
                "FP": float(false_positives),
                "threshold": float(threshold),
                "precision@0.5": float(
                    precision_score(y_true, y_pred_50, zero_division=0)
                ),
                "recall@0.5": float(recall_score(y_true, y_pred_50, zero_division=0)),
            }
            evaluations.append(
                {
                    "model_version": model_version,
                    "evaluated": len(model_rows),
                    **metrics,
                }
            )

        write_error = None
        try:
            with get_write_connection() as wcon:
                for evaluation in evaluations:
                    model_version = evaluation["model_version"]
                    for metric_name in (
                        "AP",
                        "PRAUC",
                        "Brier Score",
                        "Precision",
                        "Recall",
                        "FP",
                        "threshold",
                        "precision@0.5",
                        "recall@0.5",
                    ):
                        wcon.execute(
                            """
                            INSERT INTO metrics_log (ts, model_version, metric_name, metric_value, dataset)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            [
                                ts,
                                model_version,
                                metric_name,
                                float(evaluation[metric_name]),
                                "hourly_eval",
                            ],
                        )
        except Exception as error:
            write_error = str(error)
            print(
                "[hourly_cycle] Не удалось записать метрики после "
                f"{error}; цикл продолжится"
            )

        if not evaluations:
            return {
                "status": "no_saved_threshold",
                "evaluated": 0,
                "skipped_models": skipped_versions,
            }

        for evaluation in evaluations:
            print(
                "[hourly_cycle] Evaluated "
                f"{evaluation['evaluated']} regions for {evaluation['model_version']}: "
                f"AP={evaluation['AP']:.4f}, Brier={evaluation['Brier Score']:.4f}, "
                f"Precision={evaluation['Precision']:.4f}, "
                f"Recall={evaluation['Recall']:.4f}, FP={evaluation['FP']:.0f} "
                f"at threshold={evaluation['threshold']:.4f}"
            )

        result = {
            "status": "metrics_write_failed" if write_error else "success",
            "evaluated": sum(item["evaluated"] for item in evaluations),
            "models": evaluations,
            "skipped_models": skipped_versions,
        }
        if write_error:
            result["error"] = write_error
        if len(evaluations) == 1:
            result.update(evaluations[0])
        return result


def _load_saved_threshold(model_version: str) -> float | None:
    versioned_path = (
        settings.model_dir
        / f"threshold_{settings.target_col}_{model_version}.json"
    )
    for path in (versioned_path, settings.threshold_path):
        try:
            with path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
        except FileNotFoundError:
            continue
        except (OSError, json.JSONDecodeError) as error:
            print(f"[hourly_cycle] Could not read threshold file {path}: {error}")
            continue

        if not isinstance(metadata, dict):
            print(f"[hourly_cycle] Invalid threshold metadata in {path}")
            continue
        if metadata.get("model_version") != model_version:
            continue
        try:
            threshold = float(metadata["threshold"])
        except (KeyError, TypeError, ValueError) as error:
            print(f"[hourly_cycle] Invalid threshold metadata in {path}: {error}")
            continue
        if 0 <= threshold <= 1:
            return threshold
        print(f"[hourly_cycle] Threshold in {path} is outside [0, 1]")
    return None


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
            if not isinstance(threshold_metadata, dict):
                raise ValueError("Threshold metadata must be a JSON object")
            threshold = float(threshold_metadata["threshold"])
            if not 0 <= threshold <= 1:
                raise ValueError("Saved threshold is outside [0, 1]")
            model_version = threshold_metadata.get(
                "model_version",
                "Prediction_1",
            )
        except (
            OSError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            print(
                "[hourly_cycle] Could not load saved threshold "
                f"({error}); using 0.5 for this forecast"
            )
            threshold = 0.5
            model_version = "Prediction_1"
        predictions = [
            {
                "region": row["region"],
                "forecast_date": forecast_date,
                "forecast_hour": forecast_hour,
                "probability": float(probabilities[idx]),
                "threshold": threshold,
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
                    (region, forecast_date, forecast_hour, probability, threshold, model_version, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        pred["region"],
                        pred["forecast_date"],
                        pred["forecast_hour"],
                        pred["probability"],
                        pred["threshold"],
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

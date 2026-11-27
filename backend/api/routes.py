"""
FastAPI routes for the drone prediction backend.
"""
from datetime import date, datetime, timedelta
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Depends
from zoneinfo import ZoneInfo

from backend.config import settings, TZ
from backend.db import get_read_connection
from backend.api.schemas import (
    PredictionsResponse,
    Prediction,
    HealthResponse,
    MetricsResponse,
    RetrainStatusResponse,
)

router = APIRouter(prefix="/api/v1", tags=["predictions"])


@router.get("/predictions", response_model=PredictionsResponse)
async def get_predictions(
    forecast_date: Optional[date] = Query(None, description="Forecast date (YYYY-MM-DD); defaults to latest available when date and hour are omitted"),
    forecast_hour: Optional[int] = Query(None, ge=0, le=23, description="Forecast hour (0-23); defaults to latest available when date and hour are omitted"),
    region: Optional[str] = Query(None, description="Filter by region name"),
    model_version: Optional[str] = Query(None, description="Specific model version, defaults to latest"),
) -> PredictionsResponse:
    """
    Get predictions for heatmap visualization.

    Returns probability of attack within the configured forecast horizon.
    """
    from zoneinfo import ZoneInfo

    moscow_tz = ZoneInfo(TZ)
    now = datetime.now(moscow_tz)

    if forecast_date is None and forecast_hour is None:
        with get_read_connection() as con:
            latest_prediction = con.execute(
                """
                SELECT forecast_date, forecast_hour, model_version
                FROM predictions
                ORDER BY created_at DESC
                LIMIT 1
                """
            ).fetchone()

        if latest_prediction:
            forecast_date = latest_prediction[0]
            forecast_hour = latest_prediction[1]
            if model_version is None:
                model_version = latest_prediction[2]

    if forecast_date is None:
        forecast_date = now.date()
    if forecast_hour is None:
        forecast_hour = now.hour

    # Resolve model_version
    if model_version is None:
        with get_read_connection() as con:
            model_version = con.execute(
                """
                SELECT DISTINCT model_version
                FROM predictions
                WHERE forecast_date = ? AND forecast_hour = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                [str(forecast_date), forecast_hour],
            ).fetchone()
            model_version = model_version[0] if model_version else "unknown"

    with get_read_connection() as con:
        query = """
            SELECT region, probability
            FROM predictions
            WHERE forecast_date = ? AND forecast_hour = ? AND model_version = ?
        """
        params = [str(forecast_date), forecast_hour, model_version]

        if region:
            query += " AND region = ?"
            params.append(region)

        query += " ORDER BY region"
        rows = con.execute(query, params).fetchall()

    if not rows:
        raise HTTPException(
            status_code=404,
            detail=f"No predictions found for {forecast_date} {forecast_hour}:00 (model: {model_version})",
        )

    # Risk level thresholds
    LOW_THR = settings.risk_low_threshold
    MED_THR = settings.risk_medium_threshold

    predictions = []
    threshold = 0.5
    try:
        threshold_path = settings.threshold_path
        if threshold_path.is_file():
            import json
            with threshold_path.open("r", encoding="utf-8") as threshold_file:
                threshold = float(json.load(threshold_file)["threshold"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        threshold = 0.5

    for region_name, prob in rows:
        if region_name in settings.excluded_regions:
            continue
        if prob < LOW_THR:
            risk = "low"
        elif prob < MED_THR:
            risk = "medium"
        else:
            risk = "high"
        predictions.append(Prediction(
            region=region_name,
            probability=round(float(prob), 4),
            risk_level=risk,
        ))

    return PredictionsResponse(
        model_version=model_version,
        forecast_for=datetime.combine(forecast_date, datetime.min.time().replace(hour=forecast_hour), tzinfo=moscow_tz),
        threshold=threshold,
        predictions=predictions,
    )


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint for monitoring."""
    from zoneinfo import ZoneInfo

    moscow_tz = ZoneInfo(TZ)
    db_ok = False
    last_pred_ts = None
    model_ver = None

    try:
        with get_read_connection() as con:
            # Test DB connection
            con.execute("SELECT 1")
            db_ok = True

            # Get latest prediction timestamp
            row = con.execute(
                "SELECT MAX(created_at) FROM predictions"
            ).fetchone()
            if row and row[0]:
                last_pred_ts = row[0]

            # Get current model version
            row = con.execute(
                "SELECT DISTINCT model_version FROM predictions ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            if row:
                model_ver = row[0]
    except Exception:
        db_ok = False

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        timestamp=datetime.now(moscow_tz),
        model_version=model_ver,
        db_connected=db_ok,
        last_prediction_ts=last_pred_ts,
    )


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics(
    window_days: int = Query(7, ge=1, le=90, description="Evaluation window in days"),
    model_version: Optional[str] = Query(None, description="Filter by model version"),
) -> MetricsResponse:
    """Get model quality metrics for monitoring."""
    from zoneinfo import ZoneInfo

    moscow_tz = ZoneInfo(TZ)
    since = datetime.now(moscow_tz) - timedelta(days=window_days)

    with get_read_connection() as con:
        query = """
            SELECT metric_name, AVG(metric_value) as avg_value
            FROM metrics_log
            WHERE dataset = 'hourly_eval' AND ts >= ?
        """
        params = [since]

        if model_version:
            query += " AND model_version = ?"
            params.append(model_version)

        query += " GROUP BY metric_name"
        rows = con.execute(query, params).fetchall()

    metrics = {name: round(float(val), 4) for name, val in rows}

    # Get model version if not specified
    if model_version is None:
        with get_read_connection() as con:
            row = con.execute(
                "SELECT DISTINCT model_version FROM metrics_log ORDER BY ts DESC LIMIT 1"
            ).fetchone()
            model_version = row[0] if row else "unknown"

    return MetricsResponse(
        model_version=model_version,
        window_days=window_days,
        metrics=metrics,
    )


@router.get("/retrain/status", response_model=RetrainStatusResponse)
async def retrain_status() -> RetrainStatusResponse:
    """Get retrain status and schedule info."""
    from zoneinfo import ZoneInfo

    moscow_tz = ZoneInfo(TZ)

    with get_read_connection() as con:
        # Last retrain
        row = con.execute(
            "SELECT ts, status, trigger, model_version FROM retrain_log ORDER BY ts DESC LIMIT 1"
        ).fetchone()

        last_retrain = row[0] if row else None
        last_status = row[1] if row else None
        last_trigger = row[2] if row else None
        model_version = row[3] if row else "unknown"

        # Current model version from predictions
        row = con.execute(
            "SELECT DISTINCT model_version FROM predictions ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        if row:
            model_version = row[0]

    # Next scheduled retrain (weekly on Monday 04:00)
    next_retrain = None
    now = datetime.now(moscow_tz)
    days_ahead = (0 - now.weekday()) % 7  # Monday = 0
    if days_ahead == 0 and now.hour >= 4:
        days_ahead = 7
    next_retrain = (now + timedelta(days=days_ahead)).replace(hour=4, minute=0, second=0, microsecond=0)

    return RetrainStatusResponse(
        last_retrain=last_retrain,
        last_retrain_status=last_status,
        last_retrain_trigger=last_trigger,
        model_version=model_version,
        next_scheduled_retrain=next_retrain,
    )


@router.get("/regions")
async def list_regions() -> list[str]:
    """Get list of all regions (subjects of RF)."""
    with get_read_connection() as con:
        rows = con.execute(
            "SELECT DISTINCT region FROM actual ORDER BY region"
        ).fetchall()
    return [r[0] for r in rows]


@router.get("/regions/no-alerts")
async def list_no_alert_regions() -> list[str]:
    """Get regions that have no recorded alerts in actual history."""
    with get_read_connection() as con:
        rows = con.execute(
            """
            SELECT region
            FROM actual
            GROUP BY region
            HAVING COALESCE(SUM(COALESCE(alert, 0)), 0) = 0
            ORDER BY region
            """
        ).fetchall()
    return [r[0] for r in rows]

"""
Pydantic schemas for API requests/responses.
"""
from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, ConfigDict

from backend.config import HORIZON_HOURS


class APIModel(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class Prediction(APIModel):
    """Single region prediction."""
    region: str = Field(..., description="Subject of RF name")
    probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=f"P(attack in next {HORIZON_HOURS}h)",
    )
    risk_level: Literal["low", "medium", "high"] = Field(..., description="Risk category for heatmap")


class PredictionsResponse(APIModel):
    """Response for GET /predictions."""
    model_version: str = Field(..., description="Model version/hash")
    forecast_for: datetime = Field(..., description="Forecast timestamp (MSK)")
    threshold: float = Field(..., ge=0.0, le=1.0, description="Model positive-prediction threshold")
    predictions: list[Prediction]

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model_version": "20261119_140500",
                "forecast_for": "2026-11-19T14:00:00+03:00",
                "predictions": [
                    {"region": "Московская область", "probability": 0.023, "risk_level": "low"},
                    {"region": "Курская область", "probability": 0.847, "risk_level": "high"},
                ],
            }
        }
    )


class HealthResponse(APIModel):
    """Response for GET /health."""
    status: Literal["ok", "degraded"]
    timestamp: datetime
    model_version: Optional[str] = None
    db_connected: bool
    last_prediction_ts: Optional[datetime] = None


class MetricsResponse(APIModel):
    """Response for GET /metrics."""
    model_version: str
    window_days: int
    metrics: dict[str, float]


class RetrainStatusResponse(APIModel):
    """Response for GET /retrain/status."""
    last_retrain: Optional[datetime]
    last_retrain_status: Optional[str]
    last_retrain_trigger: Optional[str]
    model_version: str
    next_scheduled_retrain: Optional[datetime]

"""
Configuration management for the drone prediction backend.
Uses Pydantic Settings for .env support and validation.
"""
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    # --------- Paths ---------
    base_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[1],
        description="Project root directory",
    )

    db_path: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[1] / "!DB" / "DataBase.duckdb",
        description="Path to DuckDB database file",
    )

    model_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent / "model",
        description="Directory for model artifacts",
    )

    stable_data_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[1] / "!stabledata",
        description="Directory for static data files",
    )

    # --------- Model ---------
    horizon_hours: int = Field(
        default=24,
        gt=0,
        description="Forecast horizon in hours",
    )

    @property
    def target_col(self) -> str:
        return f"will_start_next_{self.horizon_hours}h"

    @property
    def model_filename(self) -> str:
        return f"air_prediction_{self.target_col}.cbm"

    @property
    def threshold_filename(self) -> str:
        return f"threshold_{self.target_col}.json"

    @property
    def model_path(self) -> Path:
        return self.model_dir / self.model_filename

    @property
    def threshold_path(self) -> Path:
        return self.model_dir / self.threshold_filename

    # --------- Training / Retrain ---------
    excluded_regions: set[str] = Field(
        default_factory=lambda: {
            "Белгородская область",
            "Краснодарский край",
            "Ростовская область",
            "Воронежская область",
            "Донецкая Народная Республика",
            "Луганская Народная Республика",
            "Запорожская область",
            "Херсонская область",
            "ДНР",
            "ЛНР",
            "Донецкая область",
            "Луганская область",
            "Республика Крым",
            "Севастополь",
            "Крым",
            "Новые регионы РФ",
        },
        description="Regions excluded from training",
    )
    min_validation_precision: float = Field(
        default=0.655,
        description="Minimum validation precision for model acceptance",
    )
    target_validation_recall: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Minimum validation recall used to constrain threshold selection",
    )
    train_start_date: str = Field(
        default="2025-07-01",
        description="Training data start date",
    )
    val_start_date: str = Field(
        default="2026-07-01",
        description="Validation data start date",
    )
    test_start_date: str = Field(
        default="2026-09-01",
        description="Test data start date",
    )

    # --------- CatBoost hyperparameters ---------
    catboost_depth: int = Field(default=7)
    catboost_l2_leaf_reg: int = Field(default=7)
    catboost_early_stopping_rounds: int = Field(default=600)
    catboost_iterations: int = Field(default=600)
    catboost_learning_rate: float = Field(default=0.01)

    # --------- Retrain triggers ---------
    retrain_check_hours: int = Field(default=24, description="Hours between metric checks")
    retrain_schedule_days: int = Field(default=7, description="Days between forced retrain")
    metric_window_days: int = Field(default=7, description="Window for hourly metric evaluation")

    # --------- Scheduler ---------
    hourly_cycle_minute: int = Field(default=5, description="Minute of hour to run hourly cycle")
    daily_retrain_hour: int = Field(default=3, description="Hour for daily retrain check (MSC)")
    weekly_retrain_day: int = Field(default=0, description="Day of week for forced retrain (0=Mon)")
    weekly_retrain_hour: int = Field(default=4, description="Hour for weekly retrain (MSC)")

    # --------- API ---------
    api_host: str = Field(default="0.0.0.0") #??
    api_port: int = Field(default=8000) #??
    api_workers: int = Field(default=1)

    # --------- External APIs ---------
    # Telegram
    api_id_tg: Optional[int] = Field(default=None, description="Telegram API ID")
    api_hash_tg: Optional[str] = Field(default=None, description="Telegram API Hash")

    # --------- OpenAI ---------
    openai_api_key: Optional[str] = Field(default=None)
    openai_base_url: Optional[str] = Field(default=None)
    openai_model: str = Field(default="gpt-6-luna")

    # --------- Open-Meteo ---------
    weather_cache_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[1] / "backend" / "!stabledata"
    )
    weather_cache_expire_seconds: int = Field(default=900)

    # --------- Timezone ---------
    timezone: str = Field(default="Europe/Moscow")

    # --------- Risk level thresholds for frontend ---------
    risk_low_threshold: float = Field(default=0.3)
    risk_medium_threshold: float = Field(default=0.6)


settings = Settings()


# Convenience constants
TZ = settings.timezone
HORIZON_HOURS = settings.horizon_hours
TARGET_COL = settings.target_col
EXCLUDED_REGIONS = settings.excluded_regions
MIN_VALIDATION_PRECISION = settings.min_validation_precision
TARGET_VALIDATION_RECALL = settings.target_validation_recall
"""
Database migrations / schema initialization for drone prediction.
Creates tables if they don't exist.
"""
import duckdb
from pathlib import Path

from backend.config import settings


def init_db(db_path: str | None = None) -> bool:
    """Create all required tables in DuckDB if they don't exist."""
    path = db_path or settings.db_path
    quoted_target_col = '"' + settings.target_col.replace('"', '""') + '"'
    target_column_added = False

    with duckdb.connect(str(path)) as con:
        # --- actual table (main training data) ---
        # Created by existing pipeline (_append_actual_rows), but ensure schema compatibility
        con.execute("""
            CREATE TABLE IF NOT EXISTS actual (
                region            VARCHAR,
                date              DATE,
                hour              BIGINT,
                alert             INT8,
                {target_col}      INT8,
                exp_time_weight   DOUBLE,
                -- 122 feature columns will be added dynamically by pipeline
                PRIMARY KEY (region, date, hour)
            )
        """.format(target_col=quoted_target_col))

        actual_columns = {
            row[1] for row in con.execute("PRAGMA table_info('actual')").fetchall()
        }
        if settings.target_col not in actual_columns:
            con.execute(
                f"ALTER TABLE actual ADD COLUMN {quoted_target_col} INT8"
            )
            target_column_added = True

        # --- predictions table (for frontend heatmap) ---
        con.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                region           VARCHAR,
                forecast_date    DATE,
                forecast_hour    BIGINT,
                probability      DOUBLE,
                threshold        DOUBLE,
                model_version    VARCHAR,
                created_at       TIMESTAMP,
                PRIMARY KEY (region, forecast_date, forecast_hour, model_version)
            )
        """)
        prediction_columns = {
            row[1] for row in con.execute("PRAGMA table_info('predictions')").fetchall()
        }
        if "threshold" not in prediction_columns:
            con.execute("ALTER TABLE predictions ADD COLUMN threshold DOUBLE")

        # --- metrics_log table (monitoring model quality) ---
        con.execute("""
            CREATE TABLE IF NOT EXISTS metrics_log (
                ts               TIMESTAMP,
                model_version    VARCHAR,
                metric_name      VARCHAR,
                metric_value     DOUBLE,
                dataset          VARCHAR
            )
        """)

        # --- retrain_log table (audit trail for retraining) ---
        con.execute("""
            CREATE TABLE IF NOT EXISTS retrain_log (
                ts               TIMESTAMP,
                model_version    VARCHAR,
                trigger          VARCHAR,
                train_rows       BIGINT,
                val_prauc        DOUBLE,
                test_prauc       DOUBLE,
                test_precision   DOUBLE,
                test_recall      DOUBLE,
                status           VARCHAR
            )
        """)

        retrain_columns = {
            row[1]
            for row in con.execute(
                "PRAGMA table_info('retrain_log')"
            ).fetchall()
        }
        if "test_precision" not in retrain_columns:
            con.execute(
                "ALTER TABLE retrain_log ADD COLUMN test_precision DOUBLE"
            )
        if "test_recall" not in retrain_columns:
            con.execute(
                "ALTER TABLE retrain_log ADD COLUMN test_recall DOUBLE"
            )

        # Indexes for common queries
        con.execute("CREATE INDEX IF NOT EXISTS idx_predictions_lookup ON predictions (forecast_date, forecast_hour, model_version)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_metrics_model ON metrics_log (model_version, ts)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_retrain_ts ON retrain_log (ts)")

    return target_column_added


def get_db_connection(db_path: str | None = None, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Get a DuckDB connection with proper configuration."""
    path = db_path or settings.db_path
    return duckdb.connect(str(path), read_only=read_only)


if __name__ == "__main__":
    init_db()
    print("Database schema initialized successfully")
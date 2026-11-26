"""
Stage 1.3: Append recent data (14.10.2026 → now) to actual table.
Uses existing GetDodepDS pipeline for backfill.
"""
import asyncio
from datetime import datetime, timedelta

from backend.config import TZ


def append_recent_data(
    start_date: str | None = None,
    end_date: str | None = None,
) -> int:
    """
    Append missing actual rows through the latest completed hour.

    Uses GetDodepDS which internally:
    - Fetches target from Telegram for the period
    - Generates all features (lunar, strategic, weather, time, historical, lags, neighbors, geo)
    - Merges and appends to actual table with exp_time_weight

    Args:
        start_date: Optional inclusive start date in YYYY-MM-DD format.
            Defaults to the hour after the latest row in actual.
        end_date: Optional inclusive end date in YYYY-MM-DD format. When omitted,
            backfill through the latest completed hour.

    Returns:
        Number of rows appended.
    """
    from backend.pipeline.get_dodep_ds import GetDodepDS, _append_actual_rows

    from zoneinfo import ZoneInfo

    moscow_tz = ZoneInfo(TZ)
    if end_date is None:
        # Exclusive boundary is the start of the current hour, so the prior
        # completed hour is included in the backfill.
        end_exclusive = datetime.now(moscow_tz).replace(
            minute=0, second=0, microsecond=0
        )
    else:
        end_exclusive = datetime.strptime(
            end_date, "%Y-%m-%d"
        ).replace(tzinfo=moscow_tz) + timedelta(days=1)

    if start_date is None:
        from backend.db import get_read_connection

        with get_read_connection() as con:
            latest_hour = con.execute(
                """
                SELECT MAX(
                    CAST(date AS TIMESTAMP)
                    + CAST(hour AS BIGINT) * INTERVAL '1 hour'
                )
                FROM actual
                """
            ).fetchone()[0]

        if latest_hour is None:
            raise ValueError(
                "Таблица actual пуста; сначала выполните первичную загрузку"
            )
        if latest_hour.tzinfo is None:
            latest_hour = latest_hour.replace(tzinfo=moscow_tz)
        else:
            latest_hour = latest_hour.astimezone(moscow_tz)
        start_hour = latest_hour + timedelta(hours=1)
    else:
        start_hour = datetime.strptime(
            start_date, "%Y-%m-%d"
        ).replace(tzinfo=moscow_tz)

    if start_hour >= end_exclusive:
        print("[append_recent] No new completed hours to append")
        return 0

    last_included_hour = end_exclusive - timedelta(hours=1)
    print(
        f"[append_recent] Backfilling {start_hour:%Y-%m-%d %H:%M} -> "
        f"{last_included_hour:%Y-%m-%d %H:%M} MSK"
    )

    pipeline = GetDodepDS()
    result_df = pipeline.main(
        start_date=start_hour,
        end_exclusive=end_exclusive,
    )
    appended_df = _append_actual_rows(result_df)
    rows_added = len(appended_df)
    print(f"[append_recent] Successfully appended {rows_added} rows")
    return rows_added


async def append_recent_data_async(
    start_date: str | None = None,
    end_date: str | None = None,
) -> int:
    """Async wrapper for append_recent_data."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, append_recent_data, start_date, end_date)


if __name__ == "__main__":
    import sys

    start = sys.argv[1] if len(sys.argv) > 1 else None
    end = sys.argv[2] if len(sys.argv) > 2 else None

    count = append_recent_data(start, end)
    print(f"Done. Added {count} rows.")

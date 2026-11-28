"""
drone prediction backend - main entry point.

FastAPI application with APScheduler for periodic pipeline execution.
"""
from contextlib import asynccontextmanager
import asyncio

from fastapi import FastAPI
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from backend.config import settings, TZ
from backend.db import get_read_connection, init_db
from backend.model.initial_training import start_initial_training
from backend.pipeline.get_input_ds import append_input
from backend.orchestrator import (
    run_hourly_cycle,
    check_and_retrain,
    append_recent_data_async,
)
from backend.api.routes import router as api_router


# Global scheduler instance
scheduler = AsyncIOScheduler(timezone=TZ)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager - startup and shutdown."""
    # ---- STARTUP ----

    print("STARTING DRONE PREDICTION BACKEND...")

    # Initialize database schema
    print("[main] Running Stage 1.1: Initializing database schema...")
    target_column_added = init_db()

    with get_read_connection() as con:
        actual_is_empty = con.execute(
            "SELECT COUNT(*) FROM actual"
        ).fetchone()[0] == 0

    if actual_is_empty:
        print("[main] actual is empty; building the initial historical dataset...")
        await asyncio.to_thread(append_input)
    else:
        print("[main] actual already has data; skipping historical initialization.")

    if not actual_is_empty:
        target_column = '"' + settings.target_col.replace('"', '""') + '"'
        with get_read_connection() as con:
            target_label_count = con.execute(
                f"SELECT COUNT({target_column}) FROM actual"
            ).fetchone()[0]

        if target_column_added or target_label_count == 0:
            print(
                f"[main] Backfilling target labels for "
                f"{settings.horizon_hours}-hour horizon..."
            )
            from backend.pipeline.get_dodep_ds import backfill_ready_targets

            await asyncio.to_thread(backfill_ready_targets, settings.db_path)

    model_artifacts_missing = (
        not settings.model_path.is_file()
        or not settings.threshold_path.is_file()
    )
    
    if actual_is_empty or model_artifacts_missing:
        print("[main] Running initial model training...")
        start_initial_training()
    else:
        print("[main] Existing model artifacts found; skipping initial training.")
    print("[main] Running Stage 1.3: Appending recent data...")
    try:
        rows_added = await append_recent_data_async()
        print(f"[main] Recent data append completed ({rows_added} rows)")
    except Exception as e:
        print(f"[main] Incremental data append failed (non-fatal): {e}")


    # Schedule periodic jobs
    print("[main] Setting up scheduler...")

    # Hourly cycle: runs at XX:05 MSK (data for XX-1 hour ready)
    scheduler.add_job(
        run_hourly_cycle,
        CronTrigger(minute=settings.hourly_cycle_minute, timezone=TZ),
        id="hourly_cycle",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=600,
    )

    # Daily retrain check: runs at 03:00 MSK
    scheduler.add_job(
        check_and_retrain,
        CronTrigger(hour=settings.daily_retrain_hour, minute=0, timezone=TZ),
        id="daily_retrain_check",
        max_instances=1,
        coalesce=True,
        kwargs={"force": False},
        misfire_grace_time=3600,
    )

    # Weekly forced retrain: runs Monday 04:00 MSK
    scheduler.add_job(
        check_and_retrain,
        CronTrigger(day_of_week=settings.weekly_retrain_day, hour=settings.weekly_retrain_hour, minute=0, timezone=TZ),
        id="weekly_retrain",
        max_instances=1,
        coalesce=True,
        kwargs={"force": True},
        misfire_grace_time=3600,
    )

    scheduler.start()
    print(f"[main] Scheduler started with {len(scheduler.get_jobs())} jobs")
    for job in scheduler.get_jobs():
        print(f"  - {job.id}: next run at {job.next_run_time}")

    print("[main] Backend ready!")

    yield

    # ---- SHUTDOWN ----
    print("[main] Shutting down...")
    scheduler.shutdown(wait=False)
    print("[main] Scheduler stopped")


app = FastAPI(
    title="drone prediction API",
    description="Backend for UAV air threat prediction with heatmap visualization",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.include_router(api_router)


# Root endpoint
@app.get("/")
async def root():
    return {
        "service": "drone prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


# Manual trigger endpoints (for testing/debugging)
@app.post("/admin/trigger-hourly")
async def trigger_hourly_cycle():
    """Manually trigger hourly cycle (for testing)."""
    result = await run_hourly_cycle()
    return {"status": "completed", "result": result}


@app.post("/admin/trigger-retrain")
async def trigger_retrain(force: bool = True):
    """Manually trigger model retrain."""
    result = check_and_retrain(force=force)
    return {"status": "completed", "result": result}


@app.post("/admin/trigger-append-recent")
async def trigger_append_recent():
    """Manually trigger recent data append."""
    count = await append_recent_data_async()
    return {"status": "completed", "rows_added": count}


@app.get("/admin/scheduler/jobs")
async def list_scheduler_jobs():
    """List all scheduled jobs."""
    jobs = []
    for job in scheduler.get_jobs():
        jobs.append({
            "id": job.id,
            "next_run": job.next_run_time.isoformat() if job.next_run_time else None,
            "trigger": str(job.trigger),
        })
    return {"jobs": jobs}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        reload=False,
    )

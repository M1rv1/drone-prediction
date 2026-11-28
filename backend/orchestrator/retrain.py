"""
Retrain module: Full CatBoost retrain triggered by metric drop or schedule.
"""
import json
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from backend.config import (
    settings,
    TZ,
    HORIZON_HOURS,
    TARGET_COL,
    EXCLUDED_REGIONS,
    MIN_VALIDATION_PRECISION,
    TARGET_VALIDATION_RECALL,
)
from backend.db import get_read_connection, get_write_connection


def check_and_retrain(force: bool = False) -> dict:
    """
    Check if retrain is needed and execute if so.

    Triggers:
    - force=True (weekly scheduled)
    - Validation PRAUC dropped below threshold
    - Precision at threshold dropped below MIN_VALIDATION_PRECISION

    Returns:
        Dict with retrain status and metrics.
    """
    from zoneinfo import ZoneInfo

    moscow_tz = ZoneInfo(TZ)
    ts = datetime.now(moscow_tz)
    model_version = _next_model_version()

    print(f"[retrain] Starting check at {ts}, force={force}")

    # 1. Load current model metrics from metrics_log (last 7 days)
    with get_read_connection() as con:
        recent_metrics = con.execute(
            """
            SELECT metric_name, AVG(metric_value) as avg_value
            FROM metrics_log
            WHERE dataset = 'hourly_eval'
              AND ts >= ?
            GROUP BY metric_name
            """,
            [ts - timedelta(days=7)],
        ).df()

    should_retrain = force
    trigger_reason = "scheduled" if force else "metric_drop"

    if not recent_metrics.empty:
        prauc_row = recent_metrics[recent_metrics["metric_name"] == "PRAUC"]
        prec_row = recent_metrics[recent_metrics["metric_name"] == "precision@0.5"]

        if not prauc_row.empty:
            avg_prauc = prauc_row["avg_value"].iloc[0]
            print(f"[retrain] 7-day avg PRAUC: {avg_prauc:.4f}")

        if not prec_row.empty:
            avg_prec = prec_row["avg_value"].iloc[0]
            print(f"[retrain] 7-day avg Precision@0.5: {avg_prec:.4f}")
            if avg_prec < MIN_VALIDATION_PRECISION:
                should_retrain = True
                trigger_reason = "precision_drop"
                print(f"[retrain] Precision {avg_prec:.4f} < threshold {MIN_VALIDATION_PRECISION}, triggering retrain")

    if not should_retrain:
        print("[retrain] No retrain needed")
        return {"status": "skipped", "reason": "metrics_ok", "trigger": trigger_reason}

    # 2. Execute full retrain
    print("[retrain] Starting full retrain...")
    result = _full_retrain(model_version, trigger_reason)

    # 3. Log retrain
    with get_write_connection() as con:
        con.execute(
            """
            INSERT INTO retrain_log (
                ts, model_version, trigger, train_rows,
                val_prauc, test_prauc, test_precision, test_recall, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ts,
                model_version,
                trigger_reason,
                result["train_rows"],
                result["val_prauc"],
                result["test_prauc"],
                result.get("test_precision"),
                result.get("test_recall"),
                result["status"],
            ],
        )

    # 4. Update model_version in predictions (for new predictions)
    # This is handled by predict module reading the latest model file

    return result


def _full_retrain(model_version: str, trigger: str) -> dict:
    """
    Execute full CatBoost retrain using the same logic as initial_training.

    Returns:
        Dict with training results.
    """
    # Backup current model
    _backup_model(model_version)

    # Load data from actual table
    with get_read_connection() as con:
        df = con.execute("SELECT * FROM actual").df()

    # Filter excluded regions
    df = df[~df["region"].isin(EXCLUDED_REGIONS)].copy()
    df["_dt"] = pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"], unit="h")
    df = df.drop(columns=["alert"])

    # Rolling time splits
    ready_df = df[df[TARGET_COL].notna()].copy()
    if ready_df.empty:
        raise ValueError(
            f"В actual нет строк с готовым таргетом {TARGET_COL!r}"
        )

    latest_ready_dt = ready_df["_dt"].max().floor("h")
    TEST_START = (latest_ready_dt - pd.DateOffset(months=1)).floor("h")
    VAL_START = (TEST_START - pd.DateOffset(months=2)).floor("h")
    TRAIN_START = (VAL_START - pd.DateOffset(months=12)).floor("h")

    train_df = df[
        (df["_dt"] >= TRAIN_START)
        & (df["_dt"] < VAL_START - pd.Timedelta(hours=HORIZON_HOURS))
        & df[TARGET_COL].notna()
    ].copy()

    val_df = df[
        (df["_dt"] >= VAL_START)
        & (df["_dt"] < TEST_START - pd.Timedelta(hours=HORIZON_HOURS))
        & df[TARGET_COL].notna()
    ].copy()

    test_df = df[
        (df["_dt"] >= TEST_START)
        & (df["_dt"] <= latest_ready_dt)
        & df[TARGET_COL].notna()
    ].copy()

    print(
        "[retrain] Rolling split "
        f"(train {TRAIN_START} -> {VAL_START - pd.Timedelta(hours=HORIZON_HOURS)}, "
        f"val {VAL_START} -> {TEST_START - pd.Timedelta(hours=HORIZON_HOURS)}, "
        f"test {TEST_START} -> {latest_ready_dt})"
    )
    print(f"[retrain] Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    for name, part in (
        ("train", train_df),
        ("val", val_df),
        ("test", test_df),
    ):
        row_count = len(part)
        positive_count = int((part[TARGET_COL] == 1).sum())
        positive_rate = positive_count / row_count if row_count else 0.0
        weight_sum = part["exp_time_weight"].sum()
        weighted_positive_rate = (
            float(
                (part[TARGET_COL] * part["exp_time_weight"]).sum()
                / weight_sum
            )
            if weight_sum
            else 0.0
        )
        print(
            f"{name:6s} | rows={row_count:>10,} "
            f"| pos={positive_count:>6,} "
            f"| rate={positive_rate:.2%} "
            f"| weighted_rate={weighted_positive_rate:.2%}"
        )

    # Features
    CAT_FEATURES = ["region", "lunar_phase"]
    FEATURES = [
        column
        for column in train_df.columns
        if column not in {
            TARGET_COL,
            "date",
            "_dt",
            "hour",
            "exp_time_weight",
        }
        and not column.startswith("will_start_next_")
    ]

    # Create pools
    train_pool = Pool(
        train_df[FEATURES], train_df[TARGET_COL],
        weight=train_df["exp_time_weight"], cat_features=CAT_FEATURES,
    )
    val_pool = Pool(
        val_df[FEATURES], val_df[TARGET_COL],
        weight=val_df["exp_time_weight"], cat_features=CAT_FEATURES,
    )
    test_pool = Pool(
        test_df[FEATURES], test_df[TARGET_COL],
        weight=test_df["exp_time_weight"], cat_features=CAT_FEATURES,
    )

    # Train model
    catboost_info_dir = settings.model_dir / "catboost_info"
    catboost_info_dir.mkdir(parents=True, exist_ok=True)

    model = CatBoostClassifier(
        iterations=settings.catboost_iterations,
        learning_rate=settings.catboost_learning_rate,
        depth=settings.catboost_depth,
        l2_leaf_reg=settings.catboost_l2_leaf_reg,
        eval_metric="PRAUC",
        early_stopping_rounds=settings.catboost_early_stopping_rounds,
        use_best_model=True,
        random_seed=1488,
        verbose=100,
        task_type=settings.catboost_task_type,
        devices=settings.catboost_devices,
        train_dir=str(catboost_info_dir),
    )

    model.fit(train_pool, eval_set=val_pool)

    # Determine optimal threshold on validation set
    threshold = _find_optimal_threshold(model, val_pool, val_df[TARGET_COL])
    threshold_path = settings.model_dir / f"threshold_{TARGET_COL}_{model_version}.json"
    print(f"[retrain] Threshold: {threshold:.5f}")

    # Evaluate on validation and test
    val_metrics = model.eval_metrics(val_pool, metrics=["PRAUC"])
    val_prauc = float(val_metrics["PRAUC"][-1])

    test_metrics = model.eval_metrics(test_pool, metrics=["PRAUC"])
    test_prauc = float(test_metrics["PRAUC"][-1])

    # Candidate test precision/recall at candidate threshold
    y_test = test_df[TARGET_COL]
    w_test = test_df["exp_time_weight"]
    probs = model.predict_proba(test_pool)[:, 1]
    preds = (probs >= threshold).astype(int)

    predicted_positive_count = int(preds.sum())
    true_positive_count = int(((y_test == 1) & (preds == 1)).sum())
    false_positive_count = int(predicted_positive_count - true_positive_count)
    precision = (
        true_positive_count / predicted_positive_count
        if predicted_positive_count
        else None
    )
    recall = (
        true_positive_count / int((y_test == 1).sum())
        if int((y_test == 1).sum()) > 0
        else None
    )
    baseline_prauc = (
        float(((y_test == 1) * w_test).sum() / w_test.sum())
        if w_test.sum() > 0
        else 0.0
    )
    prauc_delta = test_prauc - baseline_prauc
    prauc_ratio = (
        test_prauc / baseline_prauc
        if baseline_prauc
        else float("inf")
    )
    precision_for_comparison = precision if precision is not None else 0.0
    recall_for_comparison = recall if recall is not None else 0.0

    print(
        f"[retrain] validation PRAUC: {val_prauc:.5f}"
    )
    print(f"[retrain] test PRAUC: {test_prauc:.5f}")
    print(
        f"[retrain] test precision @ {threshold:.5f}: "
        f"{precision:.5f}" if precision is not None
        else f"[retrain] test precision @ {threshold:.5f}: "
             "undefined (no positive predictions)"
    )
    print(
        f"[retrain] test recall @ {threshold:.5f}: "
        f"{recall:.5f}" if recall is not None
        else f"[retrain] test recall @ {threshold:.5f}: "
             "undefined (no positive targets)"
    )
    print(
        f"[retrain] test predicted positives @ {threshold:.5f}: "
        f"{predicted_positive_count:,}"
    )
    print(
        f"[retrain] test false positives @ {threshold:.5f}: "
        f"{false_positive_count:,}"
    )
    print(
        f"[retrain] test PRAUC uplift: {prauc_delta:+.5f}"
    )
    print(
        f"[retrain] test PRAUC/weighted baseline: "
        f"{prauc_ratio:.5f}"
    )

    # Compare with the current model on exactly the same test rows
    old_metrics = _evaluate_current_model(test_pool, test_df, TARGET_COL)
    candidate_accepted = (
        recall_for_comparison >= TARGET_VALIDATION_RECALL
        and recall_for_comparison >= old_metrics["recall"]
        and precision_for_comparison >= old_metrics["precision"]
        and test_prauc >= old_metrics["prauc"]
    )

    print(
        "[retrain] Current model Test PRAUC/Precision/Recall: "
        f"{old_metrics['prauc']:.5f}/{old_metrics['precision']:.5f}/"
        f"{old_metrics['recall']:.5f}"
    )

    if not candidate_accepted:
        print("[retrain] Candidate rejected; current model remains active")
        return {
            "status": "rejected",
            "model_version": model_version,
            "trigger": trigger,
            "train_rows": len(train_df),
            "val_prauc": val_prauc,
            "test_prauc": test_prauc,
            "threshold": float(threshold),
            "test_precision": precision_for_comparison,
            "test_recall": recall_for_comparison,
            "test_predicted_positives": predicted_positive_count,
            "test_false_positives": false_positive_count,
            "test_prauc_uplift": prauc_delta,
            "test_prauc_weighted_baseline_ratio": prauc_ratio,
            "current_test_prauc": old_metrics["prauc"],
            "current_test_precision": old_metrics["precision"],
            "current_test_recall": old_metrics["recall"],
        }

    # Save model and threshold only after acceptance
    model_path = settings.model_dir / f"air_prediction_{TARGET_COL}_{model_version}.cbm"
    threshold_path = settings.model_dir / f"threshold_{TARGET_COL}_{model_version}.json"
    model.save_model(str(model_path))
    with open(threshold_path, "w") as f:
        json.dump(
            {
                "threshold": float(threshold),
                "model_version": model_version,
                "target_recall": TARGET_VALIDATION_RECALL,
            },
            f,
            indent=2,
        )

    latest_path = settings.model_path
    shutil.copy2(model_path, latest_path)
    print(f"[retrain] Model saved to {model_path} and {latest_path}")

    shutil.copy2(threshold_path, settings.threshold_path)
    print(f"[retrain] Threshold: {threshold:.5f}")

    return {
        "status": "success",
        "model_version": model_version,
        "trigger": trigger,
        "train_rows": len(train_df),
        "val_prauc": val_prauc,
        "test_prauc": test_prauc,
        "threshold": float(threshold),
        "test_precision": precision_for_comparison,
        "test_recall": recall_for_comparison,
        "test_predicted_positives": predicted_positive_count,
        "test_false_positives": false_positive_count,
        "test_prauc_uplift": prauc_delta,
        "test_prauc_weighted_baseline_ratio": prauc_ratio,
        "candidate_model_path": str(model_path),
        "candidate_threshold_path": str(threshold_path),
        "current_test_prauc": old_metrics["prauc"],
        "current_test_precision": old_metrics["precision"],
        "current_test_recall": old_metrics["recall"],
    }


def _next_model_version() -> str:
    """Return the next sequential model label, e.g. Prediction_2."""
    current_number = 1
    if settings.threshold_path.is_file():
        try:
            with settings.threshold_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
            candidate = metadata.get("model_version", "")
            if isinstance(candidate, str):
                horizon_match = re.fullmatch(
                    rf"Prediction_{HORIZON_HOURS}h_(\d+)",
                    candidate,
                )
                legacy_match = re.fullmatch(r"Prediction_(\d+)", candidate)
                match = horizon_match or legacy_match
                if match:
                    current_number = int(match.group(1))
        except (OSError, json.JSONDecodeError):
            pass

    return f"Prediction_{HORIZON_HOURS}h_{current_number + 1}"


def _evaluate_current_model(test_pool, test_df: pd.DataFrame, target_col: str) -> dict:
    """Evaluate the active model on the candidate test rows."""
    if not settings.model_path.is_file():
        return {
            "prauc": 0.0,
            "precision": 0.0,
            "recall": 0.0,
        }

    current_model = CatBoostClassifier()
    current_model.load_model(str(settings.model_path))

    try:
        with settings.threshold_path.open("r", encoding="utf-8") as file:
            threshold = float(json.load(file)["threshold"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        threshold = 0.5

    test_metrics = current_model.eval_metrics(test_pool, metrics=["PRAUC"])
    prauc = float(test_metrics["PRAUC"][-1])
    y_test = test_df[target_col]
    probs = current_model.predict_proba(test_pool)[:, 1]
    preds = (probs >= threshold).astype(int)

    precision = (
        ((y_test == 1) & (preds == 1)).sum() / preds.sum()
        if preds.sum() > 0
        else 0.0
    )
    recall = (
        ((y_test == 1) & (preds == 1)).sum() / (y_test == 1).sum()
        if (y_test == 1).sum() > 0
        else 0.0
    )

    return {
        "prauc": prauc,
        "precision": float(precision),
        "recall": float(recall),
    }


def _find_optimal_threshold(model, val_pool, val_target) -> float:
    """Require recall >= 75% and maximize precision among eligible thresholds."""
    probs = model.predict_proba(val_pool)[:, 1]
    y_true = val_target.values

    # Sort by probability descending
    order = np.argsort(probs)[::-1]
    probs_sorted = probs[order]
    y_sorted = y_true[order]

    # Cumulative counts
    cum_tp = np.cumsum(y_sorted)
    if y_true.sum() <= 0:
        raise ValueError("Validation split has no positive targets.")

    # Keep one candidate at the end of each probability group.
    group_ends = np.r_[np.flatnonzero(np.diff(probs_sorted) != 0), len(probs_sorted) - 1]
    candidate_probs = probs_sorted[group_ends]
    cum_pred = group_ends + 1
    cum_tp = cum_tp[group_ends]
    precision = cum_tp / cum_pred
    recall = cum_tp / y_true.sum()

    eligible = recall >= TARGET_VALIDATION_RECALL
    if not eligible.any():
        raise ValueError(
            f"No validation threshold reaches recall "
            f"{TARGET_VALIDATION_RECALL:.0%}; best observed recall is "
            f"{float(recall.max()):.2%}."
        )

    eligible_indices = np.where(eligible)[0]
    sort_keys = (
        -candidate_probs[eligible_indices],
        -recall[eligible_indices],
        -precision[eligible_indices],
    )
    best_idx = eligible_indices[
        np.lexsort(sort_keys)[0]
    ]

    threshold = float(candidate_probs[best_idx])
    print(
        f"[retrain] Validation threshold={threshold:.5f}, "
        f"precision={precision[best_idx]:.5f}, recall={recall[best_idx]:.5f}, "
        f"recall minimum={TARGET_VALIDATION_RECALL:.0%}"
    )
    return threshold


def _backup_model(model_version: str) -> None:
    """Backup current model before retrain."""
    backup_dir = settings.model_dir / "backups"
    backup_dir.mkdir(exist_ok=True)

    if settings.model_path.exists():
        backup_path = backup_dir / f"air_prediction_{TARGET_COL}_backup_{model_version}.cbm"
        shutil.copy2(settings.model_path, backup_path)
        print(f"[retrain] Backed up current model to {backup_path}")

    if settings.threshold_path.exists():
        backup_thresh = backup_dir / f"threshold_{TARGET_COL}_backup_{model_version}.json"
        shutil.copy2(settings.threshold_path, backup_thresh)


if __name__ == "__main__":
    import sys

    force = "--force" in sys.argv
    result = check_and_retrain(force=force)
    print(f"Result: {result}")

import json
import duckdb
from pathlib import Path

import pandas as pd

from catboost import CatBoostClassifier, Pool
from backend.config import settings

BASE_DIR = Path(__file__).resolve().parents[2]

HORIZON_HOURS = settings.horizon_hours
TARGET = settings.target_col
MIN_VALIDATION_RECALL = 0.75
TARGET_VALIDATION_RECALL = MIN_VALIDATION_RECALL
TRAIN_START = pd.Timestamp(settings.train_start_date)
VAL_START = pd.Timestamp(settings.val_start_date)
TEST_START = pd.Timestamp(settings.test_start_date)
EXCLUDED_REGIONS = settings.excluded_regions


class BaseModel:
    def __init__ (self):
        db_path = BASE_DIR / "!DB" / "DataBase.duckdb"
        con = duckdb.connect(str(db_path), read_only=True)

        excluded_regions = sorted(EXCLUDED_REGIONS)
        query = "SELECT * FROM actual WHERE date >= ?"
        query_params = [TRAIN_START.strftime("%Y-%m-%d")]
        if excluded_regions:
            placeholders = ", ".join("?" for _ in excluded_regions)
            query += f" AND region NOT IN ({placeholders})"
            query_params.extend(excluded_regions)

        print(
            f"[initial_training] Loading rows from "
            f"{TRAIN_START.strftime('%Y-%m-%d')} "
            "for included regions..."
        )
        try:
            self.X_and_Y = con.execute(query, query_params).df()
        finally:
            con.close()

        print(
            f"[initial_training] Loaded {len(self.X_and_Y):,} rows "
            f"and {len(self.X_and_Y.columns):,} columns."
        )
        self.X_and_Y["_dt"] = pd.to_datetime(self.X_and_Y["date"]) + pd.to_timedelta(self.X_and_Y["hour"], unit="h")
        self.X_and_Y = self.X_and_Y.drop(columns=['alert'])
        self.train = None
        self.test = None
        self.valid = None

    def get_train_test_valid_features(self):
        if TARGET not in self.X_and_Y.columns:
            raise ValueError(
                f"Missing target column {TARGET!r}; regenerate !FINAL_FEATURES.csv."
            )

        print(
            f"[initial_training] Time split: train "
            f"{TRAIN_START}–{VAL_START - pd.Timedelta(hours=HORIZON_HOURS)}, validation "
            f"{VAL_START}–{TEST_START - pd.Timedelta(hours=HORIZON_HOURS)}, test "
            f"{TEST_START}–latest available ({HORIZON_HOURS}h "
            "label gap)"
        )

        self.train = self.X_and_Y[
            (self.X_and_Y["_dt"] >= TRAIN_START)
            & (self.X_and_Y["_dt"] < VAL_START - pd.Timedelta(hours=HORIZON_HOURS))
            & self.X_and_Y[TARGET].notna()
        ].copy()
        self.val = self.X_and_Y[
            (self.X_and_Y["_dt"] >= VAL_START)
            & (self.X_and_Y["_dt"] < TEST_START - pd.Timedelta(hours=HORIZON_HOURS))
            & self.X_and_Y[TARGET].notna()
        ].copy()
        self.test = self.X_and_Y[
            (self.X_and_Y["_dt"] >= TEST_START)
            & self.X_and_Y[TARGET].notna()
        ].copy() 

        self.CAT = ["region", 'lunar_phase']
        self.FEATURES = [
            column
            for column in self.train.columns
            if column not in {
                TARGET,
                "date",
                "_dt",
                "hour",
                "exp_time_weight",
            }
            and not column.startswith("will_start_next_")
        ]

    def start_training(self, d, l2, stop_rounds, iter, learning_rate):
        train_pool = Pool(
            self.train[self.FEATURES], self.train[TARGET],
            weight=self.train["exp_time_weight"], cat_features=self.CAT,
        )

        val_pool = Pool(
            self.val[self.FEATURES], self.val[TARGET],
            weight=self.val["exp_time_weight"], cat_features=self.CAT,
        )

        test_pool = Pool(
            self.test[self.FEATURES], self.test[TARGET],
            weight=self.test["exp_time_weight"], cat_features=self.CAT,
        )

        model = CatBoostClassifier(
            iterations=iter,              # потолок, early stopping остановит
            learning_rate=learning_rate,           # медленнее, но точнее для 2M
            depth=d,                      # проверьте 6 vs 8 на val
            l2_leaf_reg=l2,
            eval_metric="PRAUC",
            early_stopping_rounds=stop_rounds,
            use_best_model=True,
            random_seed=1488,
            task_type="GPU",
            devices="0",
            verbose=100,
            train_dir=str(BASE_DIR / "backend" / "model" / "catboost_info"),
        )
        model.fit(train_pool, eval_set=val_pool)

        validation_predictions = pd.DataFrame({
            "probability": model.predict_proba(val_pool)[:, 1],
            "target": self.val[TARGET].to_numpy(),
        })
        threshold_stats = (
            validation_predictions.groupby("probability", as_index=False)
            .agg(
                predicted_count=("target", "size"),
                true_positive_count=("target", "sum"),
            )
            .sort_values("probability", ascending=False)
        )
        threshold_stats["predicted_count"] = (
            threshold_stats["predicted_count"].cumsum()
        )
        threshold_stats["true_positive_count"] = (
            threshold_stats["true_positive_count"].cumsum()
        )
        threshold_stats["precision"] = (
            threshold_stats["true_positive_count"]
            / threshold_stats["predicted_count"]
        )
        validation_positive_count = self.val[TARGET].sum()
        if not validation_positive_count:
            raise ValueError("Validation split has no positive targets.")
        threshold_stats["recall"] = (
            threshold_stats["true_positive_count"] / validation_positive_count
        )
        eligible_thresholds = threshold_stats[
            threshold_stats["recall"] >= MIN_VALIDATION_RECALL
        ].copy()
        if eligible_thresholds.empty:
            raise ValueError(
                f"No validation threshold reaches recall "
                f"{MIN_VALIDATION_RECALL:.0%}; best observed recall "
                f"is {threshold_stats['recall'].max():.2%}."
            )
        selected_threshold = eligible_thresholds.sort_values(
            ["precision", "recall", "probability"],
            ascending=[False, False, False],
        ).iloc[0]
        threshold = float(selected_threshold["probability"])
        print(
            f"Selected threshold: {threshold:.5f} "
            f"(validation precision={selected_threshold['precision']:.5f}, "
            f"recall={selected_threshold['recall']:.5f}; "
            f"recall minimum={MIN_VALIDATION_RECALL:.0%}, "
            "maximum precision among eligible thresholds)"
        )

        settings.model_dir.mkdir(parents=True, exist_ok=True)
        model.save_model(str(settings.model_path))
        with settings.threshold_path.open("w", encoding="utf-8") as threshold_file:
            json.dump(
                {
                    "threshold": threshold,
                    "model_version": f"Prediction_{HORIZON_HOURS}h_1",
                    "target_recall": TARGET_VALIDATION_RECALL,
                },
                threshold_file,
                indent=2,
            )
        print(f"Модель сохранена: {settings.model_path}")
        print(f"Порог сохранён: {settings.threshold_path}")

        validation_metrics = model.eval_metrics(val_pool, metrics=["PRAUC"])
        validation_prauc = float(validation_metrics["PRAUC"][-1])
        test_metrics = model.eval_metrics(
            test_pool, metrics=["PRAUC"]
        )
        test_prauc = float(test_metrics["PRAUC"][-1])
        y_test = self.test[TARGET]
        w_test = self.test["exp_time_weight"]
        positive_probability = model.predict_proba(test_pool)[:, 1]
        predicted_positive = positive_probability >= threshold
        predicted_positive_count = int(predicted_positive.sum())
        true_positive_count = int(
            ((y_test == 1) & predicted_positive).sum()
        )
        precision = (
            true_positive_count / predicted_positive_count
            if predicted_positive_count
            else None
        )
        recall = (
            true_positive_count / int((y_test == 1).sum())
            if (y_test == 1).sum()
            else None
        )

        baseline_prauc = (y_test * w_test).sum() / w_test.sum()
        delta = test_prauc - baseline_prauc
        ratio = test_prauc / baseline_prauc if baseline_prauc else float("inf")

        print(f"test PRAUC: {test_prauc:.5f}")
        print(
            f"test precision @ {threshold:.5f}: "
            f"{precision:.5f}" if precision is not None
            else f"test precision @ {threshold:.5f}: "
                 "undefined (no positive predictions)"
        )
        print(
            f"test recall @ {threshold:.5f}: "
            f"{recall:.5f}" if recall is not None
            else f"test recall @ {threshold:.5f}: undefined (no positive targets)"
        )
        print(
            f"test predicted positives @ {threshold:.5f}: "
            f"{predicted_positive_count:,}"
        )
        print(
            f"test false positives @ {threshold:.5f}: "
            f"{predicted_positive_count - true_positive_count:,}"
        )
        region_predictions = self.test[["region", TARGET]].copy()
        region_predictions["predicted_positive"] = predicted_positive
        region_metrics = []
        for region, rows in region_predictions.groupby("region"):
            actual_positive_count = int((rows[TARGET] == 1).sum())
            region_predicted_positive_count = int(
                rows["predicted_positive"].sum()
            )
            region_true_positive_count = int(
                ((rows[TARGET] == 1) & rows["predicted_positive"]).sum()
            )
            region_precision = (
                region_true_positive_count / region_predicted_positive_count
                if region_predicted_positive_count
                else float("nan")
            )
            region_recall = (
                region_true_positive_count / actual_positive_count
                if actual_positive_count
                else float("nan")
            )
            f1_denominator = (
                region_predicted_positive_count + actual_positive_count
            )
            region_f1 = (
                2 * region_true_positive_count / f1_denominator
                if f1_denominator
                else float("nan")
            )
            region_metrics.append({
                "region": region,
                "rows": len(rows),
                "actual positives": actual_positive_count,
                "predicted positives": region_predicted_positive_count,
                "precision": region_precision,
                "recall": region_recall,
                "F1": region_f1,
            })

        region_metrics = pd.DataFrame(region_metrics).sort_values(
            ["F1", "precision", "recall", "region"],
            ascending=[False, False, False, True],
            na_position="last",
        )
        for metric in ["precision", "recall", "F1"]:
            region_metrics[metric] = region_metrics[metric].map(
                lambda value: f"{value:.2%}" if pd.notna(value) else "n/a"
            )
        print(
            f"\nPer-region test precision/recall "
            f"(threshold={threshold:.5f}, sorted by F1):"
        )
        print(region_metrics.to_string(index=False))
        print(
            f"test PRAUC uplift: {delta:+.5f} "
            f"({ratio:.2f}x weighted prevalence)"
        )

        return validation_prauc

    def check_of_train_test_val_features(self):
        for name, part in [("train", self.train), ("val", self.val), ("test", self.test)]:
            n = len(part)
            pos = (part[TARGET] == 1).sum()
            rate = pos / n if n else 0
            weight_sum = part["exp_time_weight"].sum()
            weighted_rate = (
                (part[TARGET] * part["exp_time_weight"]).sum() / weight_sum
                if weight_sum
                else 0
            )
            print(
                f"{name:6s} | rows={n:>10,} | pos={pos:>6} | "
                f"rate={rate:.2%} | weighted_rate={weighted_rate:.2%}"
            )

def start_initial_training():
    model = BaseModel()

    print("1 step- getting train, test and val")
    model.get_train_test_valid_features()
    model.check_of_train_test_val_features()
    print("="*50)

    print()

    print("2 step- training our model")

    depth = settings.catboost_depth # 6 7 8
    l2_leaf_reg = settings.catboost_l2_leaf_reg # 3 7 10
    early_stopping_rounds = settings.catboost_early_stopping_rounds # меньше просто или чуть чуть больше
    iterations = settings.catboost_iterations # ну не сильно надо менять
    learning_rate = settings.catboost_learning_rate
    model.start_training(depth, l2_leaf_reg, early_stopping_rounds, iterations, learning_rate)
    print("="*50)
    pd.set_option('display.max_columns', None)


if __name__ == "__main__":
    start_initial_training()

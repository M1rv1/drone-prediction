import duckdb
from pathlib import Path

import pandas as pd

from catboost import CatBoostClassifier, Pool

BASE_DIR = Path(__file__).resolve().parents[2]

HORIZON_HOURS = 20
TARGET = f"will_start_next_{HORIZON_HOURS}h"
MIN_VALIDATION_PRECISION = 0.655
TRAIN_START = pd.Timestamp("2025-07-01")
MODEL_PATH = BASE_DIR / "backend" / "model" / f"!_air_prediction_{TARGET}.cbm"
EXCLUDED_REGIONS = {
    "Белгородская область",
    "Краснодарский край",
    "Ростовская область",
    "Воронежская область",
}##################

class BaseModel:
    def __init__ (self):
        db_path = BASE_DIR / "!DB" / "DataBase.duckdb"
        con = duckdb.connect(str(db_path), read_only=True)
        
        try:
            self.X_and_Y = con.execute("SELECT * FROM actual").df()
        finally:
            con.close()

        self.X_and_Y = self.X_and_Y[
            ~self.X_and_Y["region"].isin(EXCLUDED_REGIONS)
        ].copy()  #$##############
        self.X_and_Y["_dt"] = pd.to_datetime(self.X_and_Y["date"]) + pd.to_timedelta(self.X_and_Y["hour"], unit="h")
        self.X_and_Y = self.X_and_Y.drop(columns=['alert'])
        self.train = None
        self.test = None
        self.valid = None

    def get_train_test_valid_features(self):

        TRAIN_END = pd.Timestamp("2026-07-01")
        VAL_END   = pd.Timestamp("2026-09-01")

        if TARGET not in self.X_and_Y.columns:
            raise ValueError(
                f"Missing target column {TARGET!r}; regenerate !FINAL_FEATURES.csv."
            )

        self.train = self.X_and_Y[
            (self.X_and_Y["_dt"] >= TRAIN_START)
            & (self.X_and_Y["_dt"] < TRAIN_END - pd.Timedelta(hours=HORIZON_HOURS))
            & self.X_and_Y[TARGET].notna()
        ].copy()
        self.val = self.X_and_Y[
            (self.X_and_Y["_dt"] >= TRAIN_END)
            & (self.X_and_Y["_dt"] < VAL_END - pd.Timedelta(hours=HORIZON_HOURS))
            & self.X_and_Y[TARGET].notna()
        ].copy()
        self.test = self.X_and_Y[
            (self.X_and_Y["_dt"] >= VAL_END)
            & self.X_and_Y[TARGET].notna()
        ].copy() 

        self.CAT = ["region", 'lunar_phase']
        self.FEATURES = [c for c in self.train.columns if c not in [
            TARGET,
            "date",                
            "_dt",              
            "hour",
            'exp_time_weight'
        ]]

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
            verbose=100,
            task_type="GPU",
            devices="0",
            train_dir=str(BASE_DIR / "backend" / "model" / "catboost_info"),
        )
        model.fit(train_pool, eval_set=val_pool)

        model.save_model(str(MODEL_PATH))
        print(f"Модель сохранена: {MODEL_PATH}")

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
            threshold_stats["precision"] >= MIN_VALIDATION_PRECISION
        ]
        if eligible_thresholds.empty:
            best_precision = threshold_stats["precision"].max()
            raise ValueError(
                f"No validation threshold reaches precision "
                f"{MIN_VALIDATION_PRECISION:.0%}; best observed precision is "
                f"{best_precision:.2%}."
            )
        selected_threshold = eligible_thresholds.sort_values(
            ["recall", "probability"], ascending=[False, False]
        ).iloc[0]
        threshold = float(selected_threshold["probability"])
        print(
            f"Selected threshold: {threshold:.5f} "
            f"(validation precision={selected_threshold['precision']:.5f}, "
            f"recall={selected_threshold['recall']:.5f}; "
            f"precision target={MIN_VALIDATION_PRECISION:.0%})"
        )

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
        predicted_positive_weight = w_test[predicted_positive].sum()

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

if __name__ == "__main__":
    model = BaseModel()

    print("1 step- getting train, test and val")
    model.get_train_test_valid_features()
    model.check_of_train_test_val_features()
    print("="*50)

    print()

    print("2 step- training our shit")

    print()

    print("Что вы хотите сейчас сделать?")
    print("Обучение фиксированных параметров - 1")
    print("Перебор возможных вариантов гиперпараметров- 2")

    print()

    ans = int(input())

    print()

    if ans == 2:
        max = 0
        out = []
        for d in (6, 7, 8): 
            depth = d

            for l in (3, 5, 7, 10):
                l2_leaf_reg = l

                for e in (150, 200, 250, 300):
                    early_stopping_rounds = e

                    for learning in (0.1, 0.2, 0.3, 0.01, 0.0001):
                        learning_rate = learning

                        ans = model.start_training(depth, l2_leaf_reg, early_stopping_rounds, 5000, learning_rate)

                        if ans > max:
                            max = ans
                            out = [depth, l2_leaf_reg, early_stopping_rounds, 5000, learning_rate]
                            print(max, out, "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        print("Самый лучший вариант")
        print(max, out)
    elif ans == 1:
        depth = 7 # 6 7 8
        l2_leaf_reg = 7 # 3 7 10
        early_stopping_rounds = 600 # меньше просто или чуть чуть больше
        iterations = 10000 # ну не сильно надо менять
        learning_rate = 0.01
        model.start_training(depth, l2_leaf_reg, early_stopping_rounds, iterations, learning_rate)
        print("="*50)
        pd.set_option('display.max_columns', None)
    else:
        print("Что-то не так написал...")

from catboost import CatBoostClassifier, Pool
import pandas as pd

class BaseModel:
    def __init__ (self):
        self.X_and_Y = pd.read_csv("AirPrediction\\!DB\\!FINAL_FEATURES.csv", encoding="utf-8-sig")
        self.X_and_Y["_dt"] = pd.to_datetime(self.X_and_Y["date"]) + pd.to_timedelta(self.X_and_Y["hour"], unit="h")
        self.X_and_Y = self.X_and_Y.drop(columns=['alert'])
        self.train = None
        self.test = None
        self.valid = None

    def get_train_test_valid_features(self):

        TRAIN_END = pd.Timestamp("2026-07-01")
        VAL_END   = pd.Timestamp("2026-09-01")

        self.train = self.X_and_Y[self.X_and_Y["_dt"] < TRAIN_END - pd.Timedelta(hours=2)].copy()
        self.val   = self.X_and_Y[(self.X_and_Y["_dt"] >= TRAIN_END) & (self.X_and_Y["_dt"] < VAL_END - pd.Timedelta(hours=2))].copy()
        self.test  = self.X_and_Y[self.X_and_Y["_dt"] >= VAL_END].copy()

        self.CAT = ["region", 'lunar_phase']
        self.FEATURES = [c for c in self.train.columns if c not in [
            "is_started",
            "date",                
            "_dt",              
            "hour",
            'exp_time_weight'
        ]]

    def start_training(self, d, l2, stop_rounds, iter):
        train_pool = Pool(
            self.train[self.FEATURES], self.train["is_started"],
            weight=self.train["exp_time_weight"], cat_features=self.CAT,
        )

        val_pool = Pool(
            self.val[self.FEATURES], self.val["is_started"],
            weight=self.val["exp_time_weight"], cat_features=self.CAT,
        )

        test_pool = Pool(
            self.test[self.FEATURES], self.test["is_started"],
            weight=self.test["exp_time_weight"], cat_features=self.CAT,
        )

        model = CatBoostClassifier(
            iterations=iter,              # потолок, early stopping остановит
            learning_rate=0.03,           # медленнее, но точнее для 2M
            depth=d,                      # проверьте 6 vs 8 на val
            l2_leaf_reg=l2,
            eval_metric="PRAUC",
            early_stopping_rounds=stop_rounds,
            use_best_model=True,
            random_seed=1488,
            verbose=200,
            task_type="GPU",
            devices="0",
            train_dir="AirPrediction\\backend\\model\\catboost_info",
        )
        model.fit(train_pool, eval_set=val_pool)

        model.save_model("AirPrediction\\backend\\model\\air_prediction_is_started.cbm")
        print(f"Модель сохранена: AirPrediction\\backend\\model\\air_prediction_is_started.cbm")

        test_metrics = model.eval_metrics(
            test_pool, metrics=["PRAUC"]
        )
        
        print(f"test PRAUC: {test_metrics['PRAUC'][-1]:.5f}")
        y_test = self.test["is_started"]
        w_test = self.test["exp_time_weight"]

        baseline_prauc = (y_test * w_test).sum() / w_test.sum()

        print(f"test PRAUC: {test_metrics['PRAUC'][-1]:.5f}")
        print(f"baseline PRAUC (weighted prevalence): {baseline_prauc:.5f}")

    def check_of_train_test_val_features(self):
        for name, part in [("train", self.train), ("val", self.val), ("test", self.test)]:
            n = len(part)
            pos = (part["is_started"] == 1).sum()
            print(f"{name:6s} | rows={n:>10,} | pos={pos:>6} | "
                  f"rate={pos/n if n else 0:.2%}")

if __name__ == "__main__":
    model = BaseModel()

    print("1 step- getting train, test and val")
    model.get_train_test_valid_features()
    model.check_of_train_test_val_features()
    print("="*50)

    print()

    print("2 step- training our shit")
    depth = 8 # 6 7 8
    l2_leaf_reg = 7 # 3 7 10
    early_stopping_rounds = 150 # меньше просто или чуть чуть больше
    iterations = 5000 # ну не сильно надо менять
    model.start_training(depth, l2_leaf_reg, early_stopping_rounds, iterations)
    print("="*50)
    pd.set_option('display.max_columns', None)

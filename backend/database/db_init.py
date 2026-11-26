import duckdb

import pandas as pd
from pathlib import Path


def create_bd(frame: pd.DataFrame, db_path=None):
    database_path = (
        Path(db_path)
        if db_path is not None
        else Path(__file__).resolve().parents[2] / "!DB" / "DataBase.duckdb"
    )

    with duckdb.connect(str(database_path)) as con:
        con.register("actual_frame", frame)
        try:
            con.execute(
                "CREATE OR REPLACE TABLE actual AS SELECT * FROM actual_frame"
            )
        finally:
            con.unregister("actual_frame")

class DataBase:
    def __init__(self):
        self.con = duckdb.connect("AirPrediction//!DB//DataBase.duckdb") 
        self.df_from_actual_csv = pd.read_csv("AirPrediction//!DB//!FINAL_FEATURES.csv", encoding="utf-8-sig")
        
    def get_batch_db_24h(self):
        self.con.register("batch_df", self.df_from_actual_csv)
        try:
            self.con.execute("""
                CREATE OR REPLACE TABLE batch_24h AS
                SELECT * EXCLUDE (is_started)
                FROM batch_df
                LIMIT 0
            """)
        finally:
            self.con.unregister("batch_df")

    def get_actual_db(self):
        self.con.register("actual_df", self.df_from_actual_csv)
        try:
            self.con.execute("""
                CREATE OR REPLACE TABLE actual AS
                SELECT * FROM actual_df
            """)
        finally:
            self.con.unregister("actual_df")

if __name__ == "__main__":
    DataBase().get_batch_db_24h()
    DataBase().get_actual_db()
    DataBase().con.close()
    print("все окей")

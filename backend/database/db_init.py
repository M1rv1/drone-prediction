import duckdb

import pandas as pd

class DataBase:
    def __init__(self):
        self.con = duckdb.connect("AirPrediction//!DB//DataBase.duckdb") 
        self.df_from_actual_csv = pd.read_csv("AirPrediction//!DB//!FINAL_FEATURES.csv", encoding="utf-8-sig")
        
    def get_batch_db_24h(self):
        self.con.register("batch_df", self.df_from_actual_csv)
        try:
            self.con.execute("""
                CREATE OR REPLACE TABLE batch_24h AS
                SELECT * EXCLUDE (will_start_next_20h)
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

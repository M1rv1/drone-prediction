import duckdb
from pathlib import Path

class DataBase:
    def __init__(self, f_f):
        db_path = Path(__file__).resolve().parents[2] / "!DB" / "DataBase.duckdb"
        self.con = duckdb.connect(str(db_path))
        self.df_from_actual_csv = f_f

    def get_actual_db(self):
        self.con.register("actual_df", self.df_from_actual_csv)
        try:
            self.con.execute("""
                CREATE OR REPLACE TABLE actual AS
                SELECT * FROM actual_df
            """)
        finally:
            self.con.unregister("actual_df")

def create_bd(final_features):
    DB = DataBase(final_features)
    DB.get_actual_db()
    DB.con.close()
    print("БД создали и добавили фичи все")

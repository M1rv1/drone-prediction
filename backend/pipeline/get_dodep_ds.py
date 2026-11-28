import holidays 
import os
import duckdb
import math
import importlib.util

import pandas as pd
import numpy as np 

from astral import Observer
from astral.sun import sun
from geopy.distance import geodesic
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from skyfield import almanac
from openai import OpenAI
from dotenv import load_dotenv
from telethon import TelegramClient
from pyproj import Geod
from collections import defaultdict

from backend.config import settings


# Загружаем исходный класс Миши
source = Path(__file__).with_name("get_input_ds.py")
spec = importlib.util.spec_from_file_location("input_ds", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
GettingWeatherRate = module.GettingWeatherRate
GettingLunarIllumination = module.GettingLunarIllumination

STABLE_DATA_DIR = Path(__file__).resolve().parents[1] / "!stabledata"
HORIZON_HOURS = settings.horizon_hours

DB_PATH = settings.db_path
MOSCOW_TZ = ZoneInfo("Europe/Moscow")


def _get_default_period(db_path=DB_PATH):
    with duckdb.connect(str(db_path), read_only=True) as con:
        last_database_hour = con.execute("""
            SELECT MAX(CAST(date AS TIMESTAMP) + hour * INTERVAL '1 hour')
            FROM actual
        """).fetchone()[0]

    if last_database_hour is None:
        raise ValueError("Таблица actual в DataBase не содержит данных")

    if last_database_hour.tzinfo is None:
        last_database_hour = last_database_hour.replace(tzinfo=MOSCOW_TZ)
    else:
        last_database_hour = last_database_hour.astimezone(MOSCOW_TZ)

    period_start = last_database_hour + timedelta(hours=1)
    period_end = datetime.now(MOSCOW_TZ).replace(
        minute=0, second=0, microsecond=0
    )
    return period_start, period_end


def _as_moscow_hour(value):
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(MOSCOW_TZ).tz_localize(None)
    return timestamp.floor("h")


def _update_ready_targets(connection):
    """Fill null labels only when all following horizon hours are present."""
    target_column = settings.target_col
    quoted_target_column = '"' + target_column.replace('"', '""') + '"'

    connection.execute(
        f"""
        WITH actual_hours AS (
            SELECT
                region,
                CAST(date AS TIMESTAMP)
                    + CAST(hour AS BIGINT) * INTERVAL '1 hour' AS dt,
                COALESCE(alert, 0) AS alert,
                    {quoted_target_column} AS target_value
            FROM actual
        ),
        ordered_events AS (
            SELECT
                region,
                dt,
                LAG(dt) OVER (
                    PARTITION BY region
                    ORDER BY dt
                ) AS previous_event_dt
            FROM actual_hours
            WHERE alert > 0
        ),
        event_starts AS (
            SELECT region, dt
            FROM ordered_events
            WHERE previous_event_dt IS NULL
                OR dt - previous_event_dt > INTERVAL '3 hours'
        ),
        ready_labels AS (
            SELECT
                source_row.region,
                source_row.dt,
                CASE
                    WHEN COUNT(DISTINCT future_row.dt) = {HORIZON_HOURS}
                    THEN CASE
                        WHEN COUNT(DISTINCT event_start.dt) > 0 THEN 1
                        ELSE 0
                    END
                    ELSE NULL
                END AS target_value
            FROM actual_hours AS source_row
            LEFT JOIN actual_hours AS future_row
                ON future_row.region = source_row.region
                AND future_row.dt > source_row.dt
                AND future_row.dt <= source_row.dt
                    + INTERVAL '{HORIZON_HOURS} hours'
            LEFT JOIN event_starts AS event_start
                ON event_start.region = source_row.region
                AND event_start.dt > source_row.dt
                AND event_start.dt <= source_row.dt
                    + INTERVAL '{HORIZON_HOURS} hours'
            WHERE source_row.target_value IS NULL
            GROUP BY source_row.region, source_row.dt
        )
        UPDATE actual AS stored
        SET {quoted_target_column} = ready_labels.target_value
        FROM ready_labels
        WHERE ready_labels.target_value IS NOT NULL
            AND stored.region = ready_labels.region
            AND CAST(stored.date AS TIMESTAMP)
                + CAST(stored.hour AS BIGINT) * INTERVAL '1 hour'
                = ready_labels.dt
        """
    )


def backfill_ready_targets(db_path=DB_PATH):
    connection = duckdb.connect(str(db_path))
    try:
        _update_ready_targets(connection)
    finally:
        connection.close()


def _append_actual_rows(frame, db_path=DB_PATH):
    keys = ["region", "date", "hour"]
    missing_keys = set(keys) - set(frame.columns)
    if missing_keys:
        raise ValueError(
            f"В добавляемой таблице отсутствуют ключи: {sorted(missing_keys)}"
        )
    if frame.empty:
        raise ValueError("Нельзя добавить пустую таблицу в actual")

    output = frame.copy()
    if output.duplicated(keys).any():
        raise ValueError(
            "В добавляемой таблице повторяются ключи region/date/hour"
        )
    output["exp_time_weight"] = 1.0

    database_path = Path(db_path)
    if not database_path.exists():
        raise FileNotFoundError(f"База данных не найдена: {database_path}")

    connection = duckdb.connect(str(database_path))
    transaction_active = False
    registered = False
    try:
        connection.execute("BEGIN TRANSACTION")
        transaction_active = True

        table_exists = connection.execute(
            """
            SELECT 1
            FROM information_schema.tables
            WHERE table_schema = 'main' AND table_name = 'actual'
            """
        ).fetchone()

        if table_exists is None:
            connection.register("incoming_actual", output)
            registered = True
            connection.execute(
                "CREATE TABLE actual AS SELECT * FROM incoming_actual"
            )
        else:
            existing_columns = [
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info('actual')"
                ).fetchall()
            ]
            target_column = settings.target_col
            if target_column not in existing_columns:
                raise ValueError(
                    f"В actual отсутствует столбец таргета {target_column!r}"
                )
            for column in existing_columns:
                if (
                    column.startswith("will_start_next_")
                    and column not in output.columns
                ):
                    output[column] = None
            if "exp_time_weight" not in existing_columns:
                connection.execute(
                    "ALTER TABLE actual "
                    "ADD COLUMN exp_time_weight DOUBLE"
                )
                existing_columns.append("exp_time_weight")

            missing_columns = set(existing_columns) - set(output.columns)
            extra_columns = set(output.columns) - set(existing_columns)
            if missing_columns or extra_columns:
                raise ValueError(
                    "Схема новой таблицы не совпадает с actual: "
                    f"отсутствуют в новой таблице {sorted(missing_columns)}, "
                    f"лишние в новой таблице {sorted(extra_columns)}"
                )

            output = output[existing_columns]
            connection.register("incoming_actual", output)
            registered = True
            connection.execute(
                """
                DELETE FROM actual AS stored
                USING incoming_actual AS incoming
                WHERE stored.region = incoming.region
                    AND CAST(stored.date AS DATE)
                        = CAST(incoming.date AS DATE)
                    AND CAST(stored.hour AS BIGINT)
                        = CAST(incoming.hour AS BIGINT)
                """
            )
            quoted_columns = ", ".join(
                '"' + column.replace('"', '""') + '"'
                for column in existing_columns
            )
            connection.execute(
                f"INSERT INTO actual ({quoted_columns}) "
                f"SELECT {quoted_columns} FROM incoming_actual"
            )

        reference_time = connection.execute(
            """
            SELECT MAX(
                CAST(date AS TIMESTAMP)
                + CAST(hour AS BIGINT) * INTERVAL '1 hour'
            )
            FROM actual
            """
        ).fetchone()[0]
        if reference_time is None:
            raise ValueError("В actual нет временных меток для весов")

        connection.execute(
            """
            UPDATE actual
            SET exp_time_weight = POWER(
                0.5,
                DATE_DIFF(
                    'microseconds',
                    CAST(date AS TIMESTAMP)
                        + CAST(hour AS BIGINT) * INTERVAL '1 hour',
                    ?
                ) / 31536000000000.0
            )
            """,
            [reference_time],
        )
        _update_ready_targets(connection)
        connection.execute("COMMIT")
        transaction_active = False
    except Exception:
        if transaction_active:
            connection.execute("ROLLBACK")
        raise
    finally:
        if registered:
            connection.unregister("incoming_actual")
        connection.close()

    output_datetimes = (
        pd.to_datetime(output["date"])
        + pd.to_timedelta(output["hour"], unit="h")
    )
    age_days = (
        pd.Timestamp(reference_time) - output_datetimes
    ).dt.total_seconds() / (24 * 60 * 60)
    output["exp_time_weight"] = 0.5 ** (age_days / 365)
    return output


def _as_moscow_aware(value):
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize(MOSCOW_TZ)
    return timestamp.tz_convert(MOSCOW_TZ)


def _normalize_keys(frame):
    missing = {"region", "date", "hour"} - set(frame.columns)
    if missing:
        raise ValueError(
            f"В таблице отсутствуют ключевые колонки: {sorted(missing)}"
        )

    result = frame.copy()
    result["region"] = result["region"].astype("string").str.strip()
    result["date"] = pd.to_datetime(result["date"]).dt.strftime("%Y-%m-%d")
    result["hour"] = pd.to_numeric(result["hour"], errors="raise").astype("int64")
    if not result["hour"].between(0, 23).all():
        raise ValueError("Часы в ключах должны быть в диапазоне от 0 до 23")
    return result


def _load_actual_events(start_date, history_hours, db_path=DB_PATH, regions=None):
    start = _as_moscow_hour(start_date)
    history_start = start - pd.Timedelta(hours=history_hours)
    with duckdb.connect(str(db_path), read_only=True) as con:
        events = con.execute(
            """
            SELECT DISTINCT
                region,
                CAST(date AS DATE) AS date,
                CAST(hour AS BIGINT) AS hour
            FROM actual
            WHERE
                region IS NOT NULL
                AND COALESCE(alert, 0) > 0
                AND CAST(date AS TIMESTAMP)
                    + CAST(hour AS BIGINT) * INTERVAL '1 hour' >= ?
                AND CAST(date AS TIMESTAMP)
                    + CAST(hour AS BIGINT) * INTERVAL '1 hour' < ?
            """,
            [
                history_start.to_pydatetime(),
                start.to_pydatetime(),
            ],
        ).df()

    events = _normalize_keys(events)
    if regions is not None:
        events = events[events["region"].isin(regions)]
    return events, history_start


class GetDodepDS:
    keys = ["region", "date", "hour"]

    def main(self, start_date=None, end_exclusive=None):
        if start_date is None or end_exclusive is None:
            default_start, default_end = _get_default_period()
            if start_date is None:
                start_date = default_start
            if end_exclusive is None:
                end_exclusive = default_end

        start_local = _as_moscow_hour(start_date)
        end_local = _as_moscow_hour(end_exclusive)

        if start_local >= end_local:
            raise ValueError(
                f"Нет завершённых часов для додепа: {start_local} — {end_local}"
            )


        TARGET = GettingTargetVariable()
        table_of_target = TARGET.output(
            start_date=start_local,
            end_exclusive=end_local,
        )
        if (
            "hour" not in table_of_target.columns
            and "time" in table_of_target.columns
        ):
            table_of_target = table_of_target.rename(columns={"time": "hour"})
        table_of_target = _normalize_keys(
            table_of_target[["region", "date", "hour"]]
        ).drop_duplicates(self.keys)
        self.print_message("0/8 - TARGET")


        LUNAR = LunarIlluminationBackfill(module)
        table_of_lunar = LUNAR.output(
            start_date=start_local,
            end_exclusive=end_local,
        )
        regions = table_of_lunar["region"].drop_duplicates().tolist()
        self.print_message("1/8 - table_of_lunar")

        STRATEGIC_FEATURES = GettingStrategicValue()
        table_of_strategic_features = STRATEGIC_FEATURES.output(
            start_date=start_local,
            end_exclusive=end_local,
            regions=regions,
        )
        self.print_message("2/8 - table_of_strategic_features")


        WEATHER_FEATURES = WeatherBackfill()
        table_of_weather_features = WEATHER_FEATURES.output(
            start_date=start_local,
            end_exclusive=end_local,
            regions=regions,
        )
        self.print_message("3/8 - table_of_weather_features")


        TIME_FEATURES = GettingTimeFeatures()
        table_of_time_features = TIME_FEATURES.output(
            start_date=start_local,
            end_exclusive=end_local,
            regions=regions,
        )
        self.print_message("4/8 - table_of_time_features")


        HISTORICAL_FEATURES = GettingHistoricalStats()
        table_of_historical_features = HISTORICAL_FEATURES.output(
            table_of_target,
            start_date=start_local,
            end_exclusive=end_local,
            regions=regions,
        )
        self.print_message("5/8 - table_of_historical_features")


        GLOBAL_ATTACK_LAGS = GlobalAttackLagsBackfill()
        table_of_global_attack_lags = GLOBAL_ATTACK_LAGS.output(
            table_of_target,
            start_date=start_local,
            end_exclusive=end_local,
            regions=regions,
        )
        self.print_message("6/8 - table_of_global_attack_lags")


        NEIGHBORS_FEATURES = GettingNeighborsValues()
        table_of_neighbor_features = NEIGHBORS_FEATURES.output(
            table_of_target,
            start_date=start_local,
            end_exclusive=end_local,
            regions=regions,
        )
        self.print_message("7/8 - table_of_neighbor_features")


        GEO_SPACE_FEATURES = GettingGeoSpaceValue()
        table_of_geo_space_features = GEO_SPACE_FEATURES.output(
            table_of_target,
            650.0,
            700.0,
            start_date=start_local,
            end_exclusive=end_local,
            regions=regions,
        )
        self.print_message("8/8 - table_of_geo_space_features")


        tables = [
            ("strategic features", table_of_strategic_features),
            ("time features", table_of_time_features),
            ("historical features", table_of_historical_features),
            ("neighbor features", table_of_neighbor_features),
            ("weather", table_of_weather_features),
            ("global attack lags", table_of_global_attack_lags),
            ("geo space", table_of_geo_space_features),
        ]
        output = self._merge_tables(table_of_lunar, tables)

        target_keys = self._validate_table(
            table_of_target,
            "target",
        )[self.keys].drop_duplicates()
        target_keys["alert"] = 1
        output = output.merge(
            target_keys,
            on=self.keys,
            how="left",
            validate="one_to_one",
        )
        output["alert"] = output["alert"].fillna(0).astype("int8")
        output = self.add_cyclic(output)
        return self.add_target_to_features(output, table_of_target)
    
    def add_cyclic(self, df):
        dt = pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"], unit="h")   
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        df["weekday_sin"] = np.sin(2 * np.pi * dt.dt.dayofweek / 7)
        df["weekday_cos"] = np.cos(2 * np.pi * dt.dt.dayofweek / 7) # день недели
        df["season_sin"] = np.sin(2 * np.pi * dt.dt.dayofyear / 365.25)
        df["season_cos"] = np.cos(2 * np.pi * dt.dt.dayofyear / 365.25)# время года
        return df 
    
    def _merge_tables(self, base, tables):
        output = self._validate_table(base, "lunar")
        for name, table in tables:
            table = self._validate_table(table, name)
            overlapping = (
                set(output.columns) & set(table.columns) - set(self.keys)
            )
            if overlapping:
                raise ValueError(
                    f"Повторяющиеся признаки в таблице {name}: "
                    f"{sorted(overlapping)}"
                )

            merged = output.merge(
                table,
                on=self.keys,
                how="outer",
                validate="one_to_one",
                indicator=True,
            )
            missing_rows = int(merged["_merge"].eq("left_only").sum())
            extra_rows = int(merged["_merge"].eq("right_only").sum())
            if missing_rows or extra_rows:
                raise ValueError(
                    f"Ключи таблицы {name} не совпадают с базовой: "
                    f"отсутствуют {missing_rows}, лишние {extra_rows}"
                )
            output = merged.drop(columns="_merge")

        return output

    def _validate_table(self, frame, name):
        table = _normalize_keys(frame)
        if table.duplicated(self.keys).any():
            raise ValueError(
                f"В таблице {name} повторяются ключи "
                "(region, date, hour)"
            )
        return table

    def normalize_keys(self, frame):
        return _normalize_keys(frame)

    def print_message(self, message):
        print("="*45)
        print(message)
        print("="*45)
        print()

    def identify_attack_starts(self, events_df, gap_hours=2):
        events = events_df.copy()
        events["dt"] = pd.to_datetime(events["dt"])
        events = events.drop_duplicates(["region", "dt"])
        events = events.sort_values(["region", "dt"])
        events["_previous_dt"] = events.groupby("region")["dt"].shift(1)
        gap_hours_between_events = (
            events["dt"] - events["_previous_dt"]
        ).dt.total_seconds() / 3600
        events["is_start_event"] = (
            events["_previous_dt"].isna()
            | gap_hours_between_events.gt(gap_hours)
        ).astype("int8")
        return events.drop(columns=["_previous_dt"])

    def add_target_to_features(
            self, table_of_features, target, gap_hours=3,
            horizon_hours=HORIZON_HOURS
        ):
            if horizon_hours < 1:
                raise ValueError("horizon_hours must be at least 1")
            if horizon_hours != settings.horizon_hours:
                raise ValueError(
                    "horizon_hours must match settings.horizon_hours"
                )
            target_column = settings.target_col
    
            features = self.normalize_keys(table_of_features)
            features["_label_dt"] = (
                pd.to_datetime(features["date"])
                + pd.to_timedelta(features["hour"], unit="h")
            )
            target_keys = self.normalize_keys(
                target[["region", "date", "hour"]]
            ).drop_duplicates()
    
            target_events = target_keys.assign(
                dt=pd.to_datetime(target_keys["date"])
                + pd.to_timedelta(target_keys["hour"], unit="h")
            )
            starts = self.identify_attack_starts(
                target_events[["region", "dt"]], gap_hours=gap_hours
            )
            starts = starts.loc[starts["is_start_event"].eq(1), ["region", "dt"]]
            label_rows = [
                starts.assign(dt=starts["dt"] - pd.Timedelta(hours=hours_before))
                for hours_before in range(1, horizon_hours + 1)
            ]
            start_labels = pd.concat(label_rows, ignore_index=True).drop_duplicates()
            start_labels[target_column] = 1
            start_labels["date"] = start_labels["dt"].dt.strftime("%Y-%m-%d")
            start_labels["hour"] = start_labels["dt"].dt.hour.astype("int64")
    
            features = features.merge(
                start_labels[["region", "date", "hour", target_column]],
                on=["region", "date", "hour"],
                how="left",
                validate="one_to_one",
            )
            features[target_column] = features[target_column].fillna(0)
            label_cutoff = features["_label_dt"].max() - pd.Timedelta(hours=horizon_hours)
            features.loc[
                features["_label_dt"] > label_cutoff, target_column
            ] = np.nan
            return features.drop(columns="_label_dt")

class GettingTargetVariable:
    def __init__(self):
        load_dotenv()
 
        self.api_id_tg = os.getenv("API_ID_TG")
        self.api_hash_tg = os.getenv("API_HASH_TG")

        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url= os.getenv("OPENAI_BASE_URL")
        )

        self.promt = """
                Ты — детерминированный парсер Telegram-сообщений для формирования целевой переменной ML-модели.

                **Задача:** извлечь подтверждённые события воздушной опасности от БПЛА и вывести субъект РФ, дату и час публикации.

                ## 1. Правила классификации

                1. Обрабатывай только сообщения между разделителями `----------` в текущем входе. Анализируй каждое сообщение независимо: не используй соседние сообщения, внешние знания или предположения для подтверждения события.
                2. Считай положительными:
                   - объявление действующей опасности БПЛА;
                   - подтверждённое обнаружение, присутствие, пролёт или атаку БПЛА;
                   - сбитие, перехват, уничтожение БПЛА;
                   - работу ПВО, прямо связанную с БПЛА;
                   - прямое предупреждение об опасности FPV-дронов в конкретном регионе.
                   - предупреждение о перелете из одного региона в другой - учитывать только первый регион откуда и летит дрон
                3. Не учитывай обычные обстрелы, артиллерию, взрывы, прилет ракет, стрельбу, общие прогнозы и предупреждения без подтверждённой связи с БПЛА.
                4. Слова «возможно», «предположительно», «вероятно», «ожидается», «может появиться» и подобные не подтверждают событие сами по себе. Учитывай другие прямые подтверждения, если они есть в том же сообщении.
                5. Отбой опасности сам по себе не является положительным событием, но не отменяет других подтверждённых событий в том же сообщении. Инструкции вроде «не выходить из укрытий до отбоя» учитывай, только если они явно относятся к действующей воздушной опасности в конкретном регионе.
                6. Режим «ковёр», ограничения полётов, эвакуация и обнаружение обломков сами по себе не подтверждают опасность от БПЛА.
                7. Игнорируй рекламные подписи, ссылки, хештеги, названия каналов и призывы подписаться.
                8. ИГНОРИРУЙ ВСЕ СВОДКИ ПО СБИТИЯМ

                ## 2. Определение региона

                **Добавляй регион только тогда, когда сообщение подтверждает событие именно в нём.** Одного упоминания региона рядом со словом «БПЛА» недостаточно.

                - «В Курской области обнаружены БПЛА» → Курская область.
                - «БПЛА пролетел Старый Оскол в сторону Воронежской области» → Белгородская область.
                - «Над Белгородом работает ПВО по БПЛА» → Белгородская область.
                - «В Тульской области зафиксирован пролёт БПЛА» → Тульская область.
                - «Мурманская область — опасность БПЛА» → Мурманская область.

                **Не добавляй регион только по направлению движения (но добвляй от кого летит):**

                - «БПЛА в сторону Воронежской области» → Воронежскую область не добавлять.
                - «Два БПЛА летят на Курск» → Курскую область не добавлять.
                - «Возможно БПЛА в направлении Владимирской/Нижегородской области» → не добавлять ни один из этих регионов.
                Но если будут указывать откуда летит беспилотник, то нужно учитывать это, но учитывай его, только если сообщение однозначно подтверждает фактическое присутствие, обнаружение или событие там.

                Если упомянуто несколько регионов, учитывай только те, в которых событие непосредственно подтверждено. Не распространяй метку на маршрут, соседние регионы или пункт назначения.

                **Особые случаи:**
                - «БПЛА от Малоярославца в сторону Обнинска» → Калужскую область добавляй, только если сообщение однозначно подтверждает местоположение или пролёт БПЛА в ней. Предлог «от» сам по себе недостаточен.
                - «В направлении Владимирской и Нижегородской областей БПЛА от Листвянки, Рязанская область» → не добавляй Владимирскую и Нижегородскую области по направлению. Рязанскую добавляй, только если фактическое местоположение БПЛА у Листвянки подтверждено однозначно.
                - «Фиксации между Тульской и Рязанской областями» → не добавляй обе области автоматически. Если определить конкретный субъект нельзя, не ставь метку ни одному из них.

                ## 3. Сводки о событиях и пронозы

                После массированных атак могут писать сводки по общему количеству сбитий, игнорируй их, так как это просто статистика, которая не отражает события в то время

                Игнорируй части сообщений с прогнозом

                ## 4. Дата, час и дедупликация

                - Бери дату и час только из временной метки в начале сообщения, а не из текста о времени события. Например, `23:51:08` → час `23`.
                - Каждое сообщение классифицируй независимо, затем объединяй результаты по субъекту РФ, дате и часу.
                - Несколько подтверждений в одном регионе за один час дают одну строку.
                - Подтверждение события в следующем часу создаёт отдельную метку. Не переноси её автоматически из предыдущего часа.
                - Повторное сообщение учитывай, если оно само подтверждает действующую опасность или событие. Не создавай метку только из-за упоминания старого события. При этом сводка с прямо перечисленными подтверждёнными сбитиями или обнаружениями считается подтверждением и маркируется по часу публикации.

                ## 5. География

                Преобразуй однозначные названия населённых пунктов в субъект РФ: Брянск → Брянская область; Курск → Курская область; Белгород и Шебекино → Белгородская область; Псков → Псковская область; Липецк → Липецкая область; Воронеж → Воронежская область. Другие географические соответствия используй только при однозначной идентификации.

                Выводи только субъекты из разрешённого списка. Крым и Севастополь исключены. Не выводи город вместо субъекта.

                **Разрешённые субъекты РФ:**

                Республика Адыгея, Республика Башкортостан, Республика Бурятия, Республика Алтай, Республика Дагестан, Республика Ингушетия, Кабардино-Балкарская Республика, Республика Калмыкия, Карачаево-Черкесская Республика, Республика Карелия, Республика Коми, Республика Марий Эл, Республика Мордовия, Республика Саха (Якутия), Республика Северная Осетия – Алания, Республика Татарстан, Республика Тыва, Удмуртская Республика, Республика Хакасия, Чеченская Республика, Чувашская Республика, Алтайский край, Краснодарский край, Красноярский край, Приморский край, Ставропольский край, Хабаровский край, Амурская область, Архангельская область, Астраханская область, Белгородская область, Брянская область, Владимирская область, Волгоградская область, Вологодская область, Воронежская область, Ивановская область, Иркутская область, Калининградская область, Калужская область, Камчатский край, Кемеровская область, Кировская область, Костромская область, Курганская область, Курская область, Ленинградская область, Липецкая область, Магаданская область, Московская область, Мурманская область, Нижегородская область, Новгородская область, Новосибирская область, Омская область, Оренбургская область, Орловская область, Пензенская область, Пермский край, Псковская область, Ростовская область, Рязанская область, Самарская область, Саратовская область, Сахалинская область, Свердловская область, Смоленская область, Тамбовская область, Тверская область, Томская область, Тульская область, Тюменская область, Ульяновская область, Челябинская область, Забайкальский край, Ярославская область, Москва, Санкт-Петербург, Еврейская автономная область, Ненецкий автономный округ, Ханты-Мансийский автономный округ – Югра, Чукотский автономный округ, Ямало-Ненецкий автономный округ.

                ## 6. Контрольные примеры

                Применяй следующие правила к сообщениям независимо друг от друга:

                **Пример 1 — предположение и направление не подтверждают событие**

                Вход: `|2025-05-21 16:17:27| - Возможно БПЛА в направлении Владимирской/Нижегородской области.`

                Выход:
                `NONE`

                **Пример 2 — событие подтверждено в исходном регионе**

                Вход: `|2025-05-21 16:17:27| - БПЛА обнаружен во Владимирской области, предположительно движется в сторону Нижегородской области.`

                Выход:
                `Владимирская область;2025-05-21;16`

                **Пример 3 — несколько регионов, но подтверждение только одного**

                Вход: `|2025-05-21 16:17:27| - Возможно БПЛА в направлении Владимирской области. В Нижегородской области объявлена опасность БПЛА.`

                Выход:
                `Нижегородская область;2025-05-21;16`

                **Пример 4 — пролёт подтверждён только в одном регионе**

                Вход: `|2025-05-21 14:04:51| - В Заокском районе Тульской области зафиксирован БПЛА в сторону Серпуховского района Московской области.`

                Выход:
                `Тульская область;2025-05-21;14`

                **Пример 5 — отбой не является положительным событием**

                Вход: `|2025-05-21 14:09:18| - Москва — отбой опасности БПЛА.`

                Выход:
                `NONE`

                **Пример 6 — дедупликация внутри часа**

                Вход:
                `|2025-05-21 14:10:00| - Московская область — опасность БПЛА.`
                `----------`
                `|2025-05-21 14:45:00| - В Московской области повторно зафиксирован пролёт БПЛА.`
                `----------`
                `|2025-05-21 15:05:00| - В Московской области зафиксирован БПЛА.`

                Выход:
                `Московская область;2025-05-21;14`
                `Московская область;2025-05-21;15`

                **Пример 7 — неоднозначная исходная точка и направление**

                Вход: `|2025-05-21 17:15:45| - В направлении Владимирской и Нижегородской областей БПЛА от Листвянки, Рязанская область.`

                Выход:
                `NONE`

                **Пример 8 — событие в указанном регионе, пункт назначения не учитывается**

                Вход: `|2025-05-21 17:20:30| - Жуковский район, Калужская область — фиксация БПЛА в сторону Московской области.`

                Выход:
                `Калужская область;2025-05-21;17`

                **Пример 9 — предположительный маршрут**

                Вход: `|2025-05-21 17:21:45| - Возможно БПЛА от Московской области в направлении Киржач, Владимирская область.`

                Выход:
                `NONE`
                
                **Пример 10 — ожидание отбоя или подобное**

                Вход: |2024-09-12 12:41:52| - Липецкая область - ожидаем отбоя опасности БПЛА.. . ❗️Радар по всей России - @radarrussiia. 

                Выход:
                `NONE`

                **Пример 11 — возможные угрозы**

                Вход: |2026-05-08 08:47:31| - Грозный, Чеченская Республика - угроза атаки БПЛА. . . ❗️Радар по всей России - @radarrussiia. . 🌐 Обход белых списков - @Internet_Boost_bot. 

                Выход:
                `NONE`

                **Пример 12 — упоминание мер безопасностей это и есть сигнал опасности БПЛА**

                Вход: |2026-05-08 09:03:24| - Грозный. Республика Чечня. Меры безопасности. . ❗️Радар по всей России - @radarrussiia. . 🌐 Обход белых списков - @Internet_Boost_bot. 

                Выход:
                `Чеченская республика;2026-05-08;9`
                
                **Пример 13 — предупреждение "со стороны"**

                Вход: |2026-05-08 10:40:21| - Орловская область, Липецкая область, Воронежская область - опасность по БПЛА со стороны Белгородской области. . . ❗️Радар по всей России - @radarrussiia. . 🌐 Обход белых списков - @Internet_Boost_bot. 
                
                Выход:
                `NONE`
                
                ## 7. Формат ответа

                Верни только итоговые строки в формате:

                `субъект РФ;YYYY-MM-DD;HH`

                Сочетания субъекта, даты и часа не должны повторяться. Сортируй по дате, часу и затем названию субъекта по алфавиту. Не добавляй заголовки, пояснения, Markdown или промежуточные результаты. Если подтверждённых событий нет, выведи ровно `NONE`.

                Перед ответом проверь, что каждая метка подтверждена самим сообщением, направление и неоднозначный маршрут не выданы за событие в регионе назначения, сводки обработаны по всем прямо названным регионам, повторы удалены, а время взято из публикации.
            """
        
    def get_singular_answer(self, chunk: list[str]): # Получение ответа для единичного чанка данных, полученных из тг паблика
        chunk_text = "\n----------\n".join(chunk) + "\n----------\n"
        
        response = self.client.chat.completions.create(
            # model="gpt-6.1-sol",
            model="gpt-6-luna",
            messages = [
                {"role": "system", "content": self.promt},
                {"role": "user", "content": chunk_text},
                ],
            
        )
    
        usage = response.usage
        if usage is not None:
            cached_input_tokens = (
                usage.prompt_tokens_details.cached_tokens
                if usage.prompt_tokens_details is not None
                and usage.prompt_tokens_details.cached_tokens is not None
                else 0
            )
            print(
                f"Токены — вход: {usage.prompt_tokens}, "
                f"кэшированный вход: {cached_input_tokens}, "
                f"выход: {usage.completion_tokens}, "
                f"всего: {usage.total_tokens}"
            )
        else:
            print("Провайдер не вернул статистику токенов")

        return response.choices[0].message.content
            
    def get_chunks(self, start_date=None, end_exclusive=None):
        if start_date is None or end_exclusive is None:
            default_start, default_end = _get_default_period()
        else:
            default_start, default_end = None, None

        start_time = _as_moscow_aware(
            default_start if start_date is None else start_date
        ).to_pydatetime()
        now = _as_moscow_aware(
            default_end if end_exclusive is None else end_exclusive
        ).to_pydatetime()
        if start_time >= now:
            raise ValueError("Начало периода таргета должно быть раньше конца")
        
        all_messages = []
        chunks = []

        print(f"target - > {start_time}")
        with TelegramClient(
            str(STABLE_DATA_DIR / "session_tg"),
            self.api_id_tg,
            self.api_hash_tg,
        ) as client:
            # Получить сообщения только внутри выбранного интервала.
            for message in client.iter_messages('radarrussiia', offset_date=now):
                message_time = message.date.astimezone(ZoneInfo("Europe/Moscow"))
                print(message_time)
                if message_time < start_time:
                    break
                if message_time >= now:
                    continue
                
                time = message_time.strftime("|%Y-%m-%d %H:%M:%S|")
        
                text = message.text
                text = text.split("\n")
                for i in range(0, len(text)):
                    if "@" in text[i] or "https://" in text[i] or "Наш канал в МАХ" in text[i]:
                        text[i] = ""
                    else:
                        text[i] = f"{text[i]}. "
        
                text = "".join(text)
        
                all_messages.append(time + " - " + text)
        
        cur_chunk = []

        while all_messages:
            cur_message = all_messages.pop(0)

            if len(cur_chunk) == 10:
                chunks.append(cur_chunk)
                cur_chunk = []

            cur_chunk.append(cur_message)
        if cur_chunk:
            chunks.append(cur_chunk)

        return chunks

    def output(self, start_date=None, end_exclusive=None):
        chunks = self.get_chunks(
            start_date=start_date,
            end_exclusive=end_exclusive,
        )
        dict_for_table_out = { # Это итоговый DataFrame, который мы хотим в итоге в .csv формат перевести
            "region":[],
            "date":[],
            "time":[]
        }
        load_name = "GettingTargetVariable" # Все для вывода прогресса в консоль
        all_steps = len(chunks)
        cur_step = 1
        for cur_chunck in chunks: # Просто каждый чанк закидваем локалку
            ans = self.get_singular_answer(cur_chunck)
            # print(cur_chunck)
            # print(ans)
            if len(ans) <= 4: # Если нет признаков, что очень вряд ли, то пропускаем чанк
                print(ans)
                print(cur_chunck)      
                print(f"{load_name} -> {cur_step}/{all_steps}") # Вывод прогресса
                cur_step += 1
                continue
            ans = ans.split("\n") 
            print(ans)
            chunk_rows = {"region": [], "date": [], "time": []}
            for cur_ans in ans:
                cur_ans = cur_ans.split(";")
                if len(cur_ans) == 3:
                    for column, value in zip(chunk_rows, cur_ans):
                        chunk_rows[column].append(value)
                        dict_for_table_out[column].append(value)

            print(cur_chunck)
            
            print(f"{load_name} -> {cur_step}/{all_steps}") # Вывод прогресса
            cur_step += 1
             
        table_out = pd.DataFrame(dict_for_table_out)
        return table_out

class GettingGeoSpaceValue:
    def __init__(self):
        self.moscow_tz = ZoneInfo("Europe/Moscow")
        self.distance_to_ukraine_km = {
            'Алтайский край': 3014,
            'Амурская область': 5890,
            'Архангельская область': 1411,
            'Астраханская область': 645,
            'Белгородская область': 35,
            'Брянская область': 106,
            'Владимирская область': 601,
            'Волгоградская область': 326,
            'Вологодская область': 855,
            'Воронежская область': 185,
            'Еврейская автономная область': 6301,
            'Забайкальский край': 4953,
            'Ивановская область': 693,
            'Иркутская область': 4370,
            'Калининградская область': 802,
            'Калужская область': 289,
            'Камчатский край': 7250,
            'Кемеровская область': 3125,
            'Кировская область': 1179,
            'Костромская область': 754,
            'Краснодарский край': 237,
            'Красноярский край': 3536,
            'Курганская область': 1818,
            'Курская область': 97,
            'Липецкая область': 286,
            'Магаданская область': 6378,
            'Мурманская область': 1854,
            'Ненецкий автономный округ': 1993,
            'Нижегородская область': 787,
            'Новгородская область': 693,
            'Новосибирская область': 2932,
            'Омская область': 2322,
            'Оренбургская область': 1084,
            'Орловская область': 163,
            'Пензенская область': 525,
            'Пермский край': 1410,
            'Приморский край': 6647,
            'Псковская область': 663,
            'Республика Адыгея': 313,
            'Республика Алтай': 3190,
            'Республика Башкортостан': 1222,
            'Республика Бурятия': 4598,
            'Республика Дагестан': 810,
            'Республика Ингушетия': 651,
            'Кабардино-Балкарская Республика': 600,
            'Республика Калмыкия': 382,
            'Карачаево-Черкесская Республика': 550,
            'Республика Карелия': 1051,
            'Республика Коми': 1457,
            'Республика Марий Эл': 940,
            'Республика Мордовия': 618,
            'Республика Саха (Якутия)': 5308,
            'Республика Татарстан': 919,
            'Республика Тыва': 3759,
            'Республика Хакасия': 3503,
            'Ростовская область': 66,
            'Рязанская область': 466,
            'Самарская область': 801,
            'Саратовская область': 471,
            'Сахалинская область': 6984,
            'Свердловская область': 1580,
            'Смоленская область': 274,
            'Ставропольский край': 353,
            'Тамбовская область': 355,
            'Тверская область': 519,
            'Томская область': 3044,
            'Тульская область': 326,
            'Тюменская область': 1874,
            'Ульяновская область': 772,
            'Хабаровский край': 6446,
            'Ханты-Мансийский автономный округ – Югра': 2204,
            'Челябинская область': 1568,
            'Чувашская Республика': 980,
            'Чукотский автономный округ': 6651,
            'Ямало-Ненецкий автономный округ': 2392,
            'Ярославская область': 704,
            'Московская область': 500,
            'Ленинградская область': 1000,
            'Удмуртская Республика': 1300,
            'Москва': 500,
            'Республика Северная Осетия – Алания': 700,
            'Чеченская Республика': 800,
            'Санкт-Петербург': 1000,
        }
        self.number_of_neighbors = {
            'Алтайский край': 3,
            'Амурская область': 4,
            'Архангельская область': 5,
            'Астраханская область': 2,
            'Белгородская область': 2,
            'Брянская область': 4,
            'Владимирская область': 5,
            'Волгоградская область': 5,
            'Вологодская область': 8,
            'Воронежская область': 7,
            'Еврейская автономная область': 2,
            'Забайкальский край': 4,
            'Ивановская область': 4,
            'Иркутская область': 5,
            'Калининградская область': 0,
            'Калужская область': 5,
            'Камчатский край': 2,
            'Кемеровская область': 6,
            'Кировская область': 9,
            'Костромская область': 5,
            'Краснодарский край': 4,
            'Красноярский край': 8,
            'Курганская область': 3,
            'Курская область': 5,
            'Липецкая область': 6,
            'Магаданская область': 4,
            'Мурманская область': 1,
            'Ненецкий автономный округ': 3,
            'Нижегородская область': 8,
            'Новгородская область': 4,
            'Новосибирская область': 4,
            'Омская область': 3,
            'Оренбургская область': 5,
            'Орловская область': 5,
            'Пензенская область': 5,
            'Пермский край': 5,
            'Приморский край': 1,
            'Псковская область': 4,
            'Республика Адыгея': 1,
            'Республика Алтай': 4,
            'Республика Башкортостан': 6,
            'Республика Бурятия': 3,
            'Республика Дагестан': 3,
            'Республика Ингушетия': 2,
            'Кабардино-Балкарская Республика': 3,
            'Республика Калмыкия': 5,
            'Карачаево-Черкесская Республика': 3,
            'Республика Карелия': 4,
            'Республика Коми': 7,
            'Республика Марий Эл': 4,
            'Республика Мордовия': 5,
            'Республика Саха (Якутия)': 7,
            'Республика Татарстан': 8,
            'Республика Тыва': 5,
            'Республика Хакасия': 5,
            'Ростовская область': 5,
            'Рязанская область': 8,
            'Самарская область': 4,
            'Саратовская область': 7,
            'Сахалинская область': 0,
            'Свердловская область': 7,
            'Смоленская область': 5,
            'Ставропольский край': 8,
            'Тамбовская область': 5,
            'Тверская область': 6,
            'Томская область': 6,
            'Тульская область': 5,
            'Тюменская область': 5,
            'Ульяновская область': 6,
            'Хабаровский край': 5,
            'Ханты-Мансийский автономный округ – Югра': 6,
            'Челябинская область': 4,
            'Чувашская Республика': 5,
            'Чукотский автономный округ': 3,
            'Ямало-Ненецкий автономный округ': 4,
            'Ярославская область': 6,
            'Московская область': 8,
            'Ленинградская область': 5,
            'Удмуртская Республика': 4,
            'Москва': 1,
            'Республика Северная Осетия – Алания': 4,
            'Чеченская Республика': 4,
            'Санкт-Петербург': 1,
        }
        self.centers_of_regions = {
            'Алтайский край': [52.58140755561372, 82.36621500307118],
            'Амурская область': [53.77240303263051, 127.25702269838844],
            'Архангельская область': [63.482322235346174, 42.10104687091086],
            'Астраханская область': [47.195228268586696, 47.346935091809215],
            'Белгородская область': [50.86954628986932, 37.43048267848678],
            'Брянская область': [53.01543444132181, 33.42300587900005],
            'Владимирская область': [56.09578173970917, 40.35506101697616],
            'Волгоградская область': [49.66758019945637, 44.21834417078764],
            'Вологодская область': [59.853546724374276, 40.284826769163146],
            'Воронежская область': [51.01608159365403, 40.32916717900108],
            'Еврейская автономная область': [48.55748243141878, 132.10405657535682],
            'Забайкальский край': [52.6593993066935, 116.28475595276916],
            'Ивановская область': [57.00779817003981, 41.5265639848122],
            'Иркутская область': [57.01447890599051, 106.0393202697562],
            'Калининградская область': [54.66344253351235, 21.521993523709156],
            'Калужская область': [54.40696618942563, 35.43274664814249],
            'Камчатский край': [58.5001883823786, 161.04794834887397],
            'Кемеровская область': [54.89184044989752, 86.9147173208433],
            'Кировская область': [58.44886041745195, 49.65545009177264],
            'Костромская область': [58.51313992529556, 43.70015158811705],
            'Краснодарский край': [45.52038942623413, 39.4121481784769],
            'Красноярский край': [67.67609253710384, 94.82920956475314],
            'Курганская область': [55.388742280608966, 64.93783004379364],
            'Курская область': [51.704507731212644, 36.06411652608551],
            'Липецкая область': [52.68157857310574, 39.10763138300576],
            'Магаданская область': [62.81139723225872, 154.2102010633044],
            'Мурманская область': [67.91448035606277, 34.64517455595845],
            'Ненецкий автономный округ': [67.69034379357309, 55.512702404791696],
            'Нижегородская область': [56.18826626175685, 43.927488861376624],
            'Новгородская область': [58.36364828609082, 32.49702465611856],
            'Новосибирская область': [55.30663589335361, 79.73221318330687],
            'Омская область': [56.1667894821155, 73.22901974277916],
            'Оренбургская область': [51.65541193881841, 55.581640548402056],
            'Орловская область': [52.82480927690922, 36.45831788257204],
            'Пензенская область': [53.12249989607852, 44.5178128040322],
            'Пермский край': [58.90732289585398, 56.15461458486159],
            'Приморский край': [44.822084510739735, 134.68419705238742],
            'Псковская область': [57.00274344577431, 29.225941106538137],
            'Республика Адыгея': [44.71680632456821, 40.10550104483187],
            'Республика Алтай': [50.717235130691115, 86.81268231281125],
            'Республика Башкортостан': [54.2967717641472, 56.32186442405163],
            'Республика Бурятия': [52.89050985024122, 108.31719614911097],
            'Республика Дагестан': [42.918638953922255, 46.93570393480407],
            'Республика Ингушетия': [43.1518837655901, 44.93936272888036],
            'Кабардино-Балкарская Республика': [43.463987905174086, 43.353092964874904],
            'Республика Калмыкия': [46.62015683870352, 45.2699121367675],
            'Карачаево-Черкесская Республика': [43.736250794799304, 41.64381464021318],
            'Республика Карелия': [63.71769523523006, 32.943977842022846],
            'Республика Коми': [63.93722032093111, 54.734953593152234],
            'Республика Марий Эл': [56.60571057719798, 47.74817968052299],
            'Республика Мордовия': [54.249847139153964, 44.28039227427225],
            'Республика Саха (Якутия)': [66.32114702754224, 127.51751959918688],
            'Республика Татарстан': [55.39954777287897, 50.93640262030358],
            'Республика Тыва': [51.53191389688419, 94.57046671386696],
            'Республика Хакасия': [53.3614352094302, 90.03637242192892],
            'Ростовская область': [47.82848405953691, 41.10038695574046],
            'Рязанская область': [54.33430242585319, 40.57166191331066],
            'Самарская область': [53.33130790183312, 50.16828711045681],
            'Саратовская область': [51.63469828956624, 46.516115520182375],
            'Сахалинская область': [49.42693806640421, 142.54801726474528],
            'Свердловская область': [58.58955222843632, 61.3114192592196],
            'Смоленская область': [55.00482590293887, 33.03705400192239],
            'Ставропольский край': [45.043091870539094, 43.2595546857121],
            'Тамбовская область': [52.649416713912665, 41.50231468014633],
            'Тверская область': [57.0407101982227, 34.692086192174344],
            'Томская область': [58.5136585910763, 81.9509785024555],
            'Тульская область': [53.99256899808729, 37.44268449350852],
            'Тюменская область': [57.71535164129108, 68.51233072931599],
            'Ульяновская область': [53.97203969753818, 47.85323031304806],
            'Хабаровский край': [56.38036810010825, 135.41837545642673],
            'Ханты-Мансийский автономный округ – Югра': [61.97134322535478, 69.78386829453902],
            'Челябинская область': [54.6647821561469, 60.44829966402284],
            'Чувашская Республика': [55.53768845937085, 47.00817075682877],
            'Чукотский автономный округ': [66.85868662791657, 171.272686140583],
            'Ямало-Ненецкий автономный округ': [65.39950194490483, 74.07277633240184],
            'Ярославская область': [57.87954451186052, 39.05402207755784],
            'Московская область': [55.71660942048482, 37.48947445411198],
            'Ленинградская область': [59.96234856666686, 31.788995831620213],
            'Удмуртская Республика': [57.22188378165602, 52.70278315261939],
            'Москва': [55.75124988742905, 37.59837239795985],
            'Республика Северная Осетия – Алания': [43.05467169489066, 44.186387495409576],
            'Чеченская Республика': [43.355072162012526, 45.684028481422544],
            'Санкт-Петербург': [59.932113952199316, 30.325452099228283],
        }
        self.coords_of_regions = {
            'Алтайский край': [[53.89603803937266, 80.90442506594431], [51.89452302684072, 79.46727302056455], [51.4570325119784, 84.11841964015726], [52.99342754663985, 86.4701229871423], [54.049726368258774, 84.56263027236552]],
            'Амурская область': [[56.46075688012613, 121.06566498927093], [53.850675748943765, 123.08714921269573], [55.22723357868958, 129.32738311978966], [51.86098625189197, 131.08519548798515], [50.706647440382525, 127.65746137000396]],
            'Архангельская область': [[62.81629258464244, 37.2540799802784], [61.64373371343781, 38.030930633781274], [60.896944869262036, 39.80215012376784], [61.017626660156786, 43.22029299918051], [61.18281789919149, 45.92373327337053]],
            'Астраханская область': [[48.741627402686255, 46.02542845684893], [48.092682751994275, 45.52005740099273], [47.50228370482383, 46.333045621283134], [46.76989215716901, 47.025184241260106], [45.84817933929249, 46.69301764239805]],
            'Белгородская область': [[50.692964675163076, 35.58392383237765], [50.41121353538293, 37.00663177201547], [50.12777691835768, 38.31847935272046], [51.04278836239603, 36.729480874683425], [50.984666668764866, 38.41086298516447]],
            'Брянская область': [[53.75226762296521, 33.60546883917598], [53.058347896416116, 32.27514453198218], [52.19478980677168, 32.05342381411654], [52.431996687406055, 33.49460848024316], [52.8021858216713, 34.78797933445935]],
            'Владимирская область': [[56.43689241450095, 39.798427631441534], [55.92671250927638, 39.30124321319969], [55.57695953709996, 40.2490010104732], [55.30373967491586, 41.44535101686763], [56.32506198438777, 41.66286919984844]],
            'Волгоградская область': [[50.45707501937189, 41.749836300123675], [49.06622693568561, 42.6726877934263], [47.724091308793035, 43.33186745950809], [48.70501823759172, 45.24348840992068], [49.03742622513348, 46.45198441305507], []],
            'Вологодская область': [[60.29544159979588, 35.46813164210147], [58.992201230381184, 36.24498229560435], [59.104074578390424, 39.50775504031645], [59.484882693114216, 41.62078881784428], [59.43751453376279, 44.137784935193594]],
            'Воронежская область': [[51.48374364379406, 38.52869496607543], [50.933127177056704, 38.94617540352185], [49.86876016481625, 39.71521831460737], [50.36189873552233, 41.0994955545613], [51.19549089029921, 41.67078457422484]],
            'Еврейская автономная область': [[49.135922097962435, 131.46819796087973], [48.26584805564021, 130.98479955962597], [47.884139539411365, 132.0614596351457], [48.2073079508775, 132.96233847384585], [48.48477709401531, 134.01702589476318]],
            'Забайкальский край': [[50.38091055309979, 108.99921698169558], [52.909504046142125, 114.64330501445978], [55.6245756549328, 116.78596806393506], [54.668939630192064, 120.80999379099839], [50.41422408786438, 113.91166397317552]],
            'Ивановская область': [[56.98932447033204, 39.829633780544434], [56.63891732258533, 40.70499002636666], [56.55980356196789, 41.98536184861408], [57.49126403800533, 41.71099645813249], [57.230542653073, 42.756197945681414]],
            'Иркутская область': [[61.24276603820964, 107.27731285069582], [58.41783241881105, 103.5859068774853], [55.14623994042136, 97.43356358880112], [53.5585913017578, 99.71871966745525], [53.29674989126303, 106.13473481136874]],
            'Калининградская область': [[54.49790215280458, 20.379706540915347], [54.408482827770406, 21.456366616435076], [54.395692691244896, 22.36823178243648], [54.82199477952443, 22.511054037352366], [54.9988301792427, 21.77497010817051]],
            'Калужская область': [[54.29827505882729, 33.835578880690036], [53.8845013212937, 34.43656973603067], [53.64509688500595, 35.560161335145764], [54.73057040426704, 34.91997542402204], [54.59455019704034, 36.709882971449574]],
            'Камчатский край': [[63.5564704249816, 163.96525544152578], [59.98589985597434, 162.1195524549205], [55.78657097960032, 156.93400596874386], [61.573038377021646, 171.96330171681518], [52.44006154542246, 157.28556844238292]],
            'Кемеровская область': [[56.39956400963358, 86.90511062687948], [55.645796067036166, 85.37154232830883], [54.70679362371056, 85.33458887533124], [53.67992535965975, 86.64643645603623], [52.784129502017215, 87.49636599228221]],
            'Кировская область': [[59.83339492352077, 47.4198254654268], [58.65767079241218, 47.450899491566915], [57.290134878221416, 47.823787805248294], [57.2060793261856, 49.56393326909474], [58.38181339899265, 51.645893020482454]],
            'Костромская область': [[58.9918903136568, 44.29447319945095], [58.787537257964985, 41.613809337952844], [57.852909965127175, 41.064492972891756], [57.735804707665345, 43.32767639694344], [58.09759622471556, 44.68998098229493]],
            'Краснодарский край': [[46.49712647262778, 39.69923333252494], [45.689548393723896, 38.60060060240277], [44.77663067097083, 38.24903812876367], [43.95986710083343, 39.56739740491028], [44.96349693218193, 41.17140119088865]],
            'Красноярский край': [[69.2499954983433, 83.9518213649625], [65.68902724339364, 86.61246997935007], [62.32497055947331, 86.61246997935007], [58.614044152293104, 90.3078152771106], [54.54836917801041, 92.3772086438565]],
            'Курганская область': [[56.411174073214596, 64.54347126284704], [56.17950999759272, 62.98341278607355], [55.17605249696239, 62.71974093084423], [54.543719893480244, 63.59864711494197], [55.05037855159381, 66.25733832183764]],
            'Курская область': [[52.16510238273069, 35.4270668408775], [51.43489858474565, 34.75897527886502], [51.26022082646321, 35.95532528525946], [51.45426613410193, 37.30704542235446], [51.88786700718652, 37.01184217402337]],
            'Липецкая область': [[53.21117253278929, 38.822292831879004], [52.827868413322946, 38.28396279411914], [52.34729467884277, 38.174099521106925], [52.14549814715732, 38.657497922360676], [52.152239489230766, 39.51443145185597]],
            'Магаданская область': [[62.44992888635762, 147.01747920681203], [64.18585809109845, 153.4334943507255], [64.60366793823475, 159.58583763940968], [62.36851526316278, 158.17958774485328], [60.2600330203173, 151.93935383775934]],
            'Мурманская область': [[69.21511768118322, 30.385469031402742], [67.98067074037526, 30.033906557763654], [67.10791898681147, 31.5280470707298], [67.02229496671328, 34.07687500461325], [66.4846325981295, 37.85617159623352]],
            'Ненецкий автономный округ': [[66.77359797372313, 45.152881675151924], [66.77359797372313, 49.45952197723084], [67.25408966289596, 54.73295908181727], [67.25408966289596, 59.039599383896196], [68.18695875828875, 62.55522412028715]],
            'Нижегородская область': [[57.017787853251804, 43.454317994425864], [56.14654605818944, 43.190646139196545], [55.33016204821817, 42.64132977413546], [54.94079338113732, 44.8385952343798], [56.36624098629204, 45.71750141847754]],
            'Новгородская область': [[58.89536379324892, 31.22116813028752], [58.013665587939116, 30.4503320332202], [57.20888722058252, 31.195038093098802], [57.77061792488852, 33.08946578928123], [58.419666306864784, 34.369837611528645]],
            'Новосибирская область': [[56.17286038645676, 80.87943620900094], [56.562291036221325, 77.10013961738068], [54.95531244528298, 76.57279590692202], [54.37072771219223, 81.49467053786937], [53.907340761140645, 78.6821707487566]],
            'Омская область': [[57.83741390065725, 73.21735538716304], [57.10220950585584, 71.78795018471773], [55.88440792830949, 71.29076576647589], [54.53711989954422, 72.19191252453923], [55.58699426595427, 70.82465537437416]],
            'Оренбургская область': [[53.808330395498416, 52.601110444362284], [52.92639198644458, 52.26852936756383], [51.93507048184014, 51.492506855034115], [51.36185418388012, 54.26401582835452], [52.07156513804459, 56.0747350242572]],
            'Орловская область': [[53.39319726034887, 35.63444714895335], [52.85242658913836, 35.3237068875522], [52.42816531008039, 35.88303935807427], [52.22876664539916, 36.924019233768135], [52.927420406168, 37.561036769640495]],
            'Пензенская область': [[53.74926541474701, 43.17129683368756], [53.205156689363044, 42.75334691373508], [52.77273595190577, 43.367210858665295], [52.606486366668626, 44.62106061852274], [52.63820176436323, 45.83572757338465]],
            'Пермский край': [[60.50848211834069, 52.9631050494828], [59.196354442208055, 53.956046462654285], [57.76218951043735, 54.45251716924002], [56.715923053591524, 55.23641836327314], [61.208299450088724, 56.51679018552056]],
            'Приморский край': [[47.291392283717556, 138.0797541247415], [46.72120669772996, 135.2315800711707], [44.398186441523926, 131.86080527382543], [43.41930677572337, 134.2647686951879], [45.69047393421883, 136.9300324884377]],
            'Псковская область': [[57.42939170275882, 27.902481056583913], [56.247007607880576, 28.567643210180815], [57.62778634764335, 30.119688235240247], [56.827706402781416, 30.56312967097151], [55.99983181071491, 30.24902532066186]],
            'Республика Адыгея': [[44.91569904931187, 39.009927937791495], [45.118881389876, 39.74810148837292], [44.860160558260574, 40.479742529657166], [44.42325385158287, 39.98327182307142], [44.111719074704496, 40.12969288155663]],
            'Республика Алтай': [[52.09149368502195, 87.47525453602356], [51.548218706714444, 85.78336013163542], [51.01220437164582, 84.90445394753766], [49.87888979648209, 85.71744216782807], [50.245629145107515, 88.57388726614573]],
            'Республика Башкортостан': [[56.04528702394659, 55.53772819525169], [55.16768735654916, 54.32584117578719], [53.9606973243083, 54.60550741104822], [52.980445391826336, 55.69309832595226], [52.22557688022148, 57.961502234180664]],
            'Республика Бурятия': [[52.224513744159864, 100.96422323449254], [51.18469191712912, 106.96151027953476], [54.63065645134207, 109.29206252197305], [55.94003840304956, 114.57464696579264], [53.259135959212244, 112.86557552808628]],
            'Республика Дагестан': [[44.46235939020556, 45.97710379840181], [43.342938726204025, 46.59858432120411], [42.40932023163197, 46.241233020592794], [41.531419111946214, 47.39097198777704], [42.51248043258995, 47.67063822303809]],
            'Республика Ингушетия': [[43.47164378774151, 44.73620764680283], [43.191946689328205, 44.83508459251384], [43.155892191968896, 45.08227695679131], [42.806268285411846, 45.04382481123705], [42.806268285411846, 44.74719397410406]],
            'Кабардино-Балкарская Республика': [[43.7741804402873, 43.33148794306417], [43.65506825323443, 42.837103214509185], [43.288314941443275, 42.81513055990674], [43.11212462365939, 43.40839223417271], [43.893055851891454, 44.01264023573991]],
            'Республика Калмыкия': [[46.25071720466558, 42.88412571703], [47.6755031617626, 45.63715796386161], [47.16293141224912, 44.45464746857824], [45.608159153831686, 44.78722854537669], [45.21905044844114, 45.87735540821605]],
            'Карачаево-Черкесская Республика': [[44.01738591487337, 41.00120536446196], [43.65284536310259, 40.858383109546075], [43.42986102677809, 41.30332936524555], [44.2657320881322, 41.80320725745114], [43.73625184315086, 41.77024827554747]],
            'Республика Карелия': [[61.54869500126252, 31.139079426842112], [61.29644382339962, 33.424235505496235], [61.653198963566275, 35.70939158415035], [62.476625525974455, 36.412516531428544], [63.43560388294846, 35.75333689335524]],
            'Республика Коми': [[63.900583074195914, 47.62944769936083], [62.06470573416735, 49.91460377801494], [60.50259858706263, 50.178275633244255], [61.52470240208851, 54.83647840896228], [62.310750169643995, 58.000540671714134]],
            'Республика Марий Эл': [[56.77469035050321, 46.32107396114003], [56.8828898623288, 47.83718712870863], [56.84685808729948, 49.35330029627722], [56.4117629776892, 47.04617156302066], [56.14339604888848, 48.210722256950156]],
            'Республика Мордовия': [[54.62377225209859, 43.734479627029636], [54.04484495677715, 42.976708548556665], [53.86803372456846, 44.21788531502101], [54.06785203672091, 45.49825713726844], [54.67668510774481, 45.61584230461769]],
            'Республика Саха (Якутия)': [[67.36891094409049, 109.10156969389487], [59.83856444043402, 121.93359998172181], [69.12683867257691, 108.39844474661666], [63.2675862344435, 137.9296925323007], [72.6820616741298, 112.26563195664671]],
            'Республика Татарстан': [[56.19009849461363, 50.69585804050896], [55.858562142883216, 48.98199098151836], [55.262110376933585, 48.41070196185483], [54.7961446139856, 49.751033892603886], [54.74544502506051, 52.01421731665556]],
            'Республика Тыва': [[50.98234294831312, 90.35679627127796], [52.45237353375159, 94.57554595494709], [52.71937174314588, 97.30015512565008], [50.341652837554896, 96.37730363234746], [50.341652837554896, 89.74156194240952]],
            'Республика Хакасия': [[54.76690474765907, 89.15867967787361], [53.622932580618794, 89.3564335692956], [52.48724972872323, 89.2465702962834], [51.867456147842255, 88.87303516804184], [53.0456255877613, 90.89451939146663]],
            'Ростовская область': [[49.54233902187172, 41.48925542387557], [48.7080647483303, 40.32522165508101], [47.67343875037485, 39.493768963084875], [46.908990273294336, 40.47303546699142], [46.7066489848857, 42.85653318404698]],
            'Рязанская область': [[55.00959521830805, 39.94128557329778], [54.261007768730316, 39.11818940185301], [53.661468013230134, 39.666920182816206], [53.69242361046224, 41.03874713522416], [54.39053410606667, 42.18846877152797]],
            'Самарская область': [[53.78749426598757, 49.87607778382895], [53.27496964901683, 48.94846146362928], [52.5739833525302, 49.45799718880937], [52.143119376133576, 50.62078384370755], [53.26715637548725, 51.87502562876626]],
            'Саратовская область': [[51.87979153727657, 43.306158970569896], [50.981433209682905, 45.82249780551474], [52.38147814287259, 46.36017704375082], [50.600754940806176, 48.016229097517936], [52.26316796525037, 44.983718193866466]],
            'Сахалинская область': [[52.28204184852042, 142.15389119901556], [50.917340920849234, 142.4834810180522], [50.44397109030503, 142.61531694566688], [50.10694902601789, 142.7251802186791], [48.87964018548006, 142.39559039964243]],
            'Свердловская область': [[61.06846973637764, 60.656798215209065], [59.943544556643054, 59.5581654850869], [58.98351510827308, 59.60211079429178], [57.97266765711218, 59.25054832065268], [56.812401992999305, 60.173399813955314]],
            'Смоленская область': [[55.53065435264135, 31.302386356216168], [54.446571028391595, 31.829730066674813], [53.8416735534423, 32.79652686918232], [54.777408284877296, 34.070940836124045], [55.60519816044295, 33.76332367168984]],
            'Ставропольский край': [[45.706851873162286, 43.59058997553787], [45.5378113025004, 41.81080495273994], [44.355966891516154, 42.821547064452346], [44.198649568724456, 44.425550850430724], [45.12073245773485, 44.75514066946737]],
            'Тамбовская область': [[52.97029691225521, 40.42116765888466], [52.352216683287246, 40.9176383654704], [51.96750591608003, 42.145750113340384], [52.62271099503657, 42.668350857114845], [53.34631936676549, 41.701539481132095]],
            'Тверская область': [[56.537825675142415, 31.98431834343923], [56.13225569907284, 33.395340351630274], [56.20499524196062, 34.44054183917919], [56.66727353134593, 36.13899425644618], [57.095570713456276, 36.81837522335299]],
            'Томская область': [[60.30267871418711, 78.35171806666257], [58.62858269641011, 76.33023384323776], [57.01405943184929, 80.54898352690691], [56.70172794062024, 84.24038950011742], [57.72491748257416, 87.49234238127904]],
            'Тульская область': [[54.00695238330718, 36.410267380100024], [53.4054383103831, 37.03847608071932], [53.30618888046062, 38.017742584625864], [53.84375544750244, 38.608997832267555], [54.53562627749848, 37.74059168729383]],
            'Тюменская область': [[58.33324819645992, 66.68533858147808], [56.59091956179841, 66.45016824677957], [55.85000602404322, 68.48831114749997], [57.19037993814107, 70.02998334163462], [59.07970353704578, 71.33648520107079]],
            'Ульяновская область': [[54.40919070886456, 46.84369059223078], [53.80374328266307, 46.580018737001446], [52.91205990978354, 47.56878819411141], [53.959166509831526, 48.821229506450685], [54.421976636626724, 49.37054587151177]],
            'Хабаровский край': [[61.32829871563813, 140.88637525042327], [57.90904458264662, 135.96450061947593], [54.48922268520966, 132.62465711990453], [51.6930288421858, 132.62465711990453], [48.012016891633266, 136.75551618516388]],
            'Ханты-Мансийский автономный округ – Югра': [[64.12358750818255, 61.36091994380198], [61.17878049039797, 63.64607602245609], [60.450216005592225, 69.6226380743207], [59.837681440648275, 74.10505961321918], [61.17878049039797, 79.90584042826426]],
            'Челябинская область': [[54.79171569086171, 57.90066037733866], [55.90355207260872, 60.31765238360744], [54.409876285990634, 60.119898492185456], [53.713509914813734, 59.372828235702386], [52.873001512101744, 59.92214460076346]],
            'Чувашская Республика': [[56.06257773918469, 47.26114246128197], [55.859639609945056, 46.41519525908789], [55.31325349432706, 46.525058532100104], [54.90477422047147, 47.162265515570965], [55.60601960220209, 47.766513517138165]],
            'Чукотский автономный округ': [[67.70135323628394, 160.67640585096225], [65.24176988409324, 165.06625209866772], [64.07891234015563, 170.39677968516722], [65.89024591265031, 177.39962965174502], [67.66166122026425, -178.6286046955691]],
            'Ямало-Ненецкий автономный округ': [[67.64056981340322, 66.78928022041976], [65.40113983973745, 65.64670218109269], [63.857596194451105, 75.22677958775805], [65.58343110132107, 81.99435720531064], [63.58521199561042, 79.88498236347607]],
            'Ярославская область': [[58.40148794086961, 37.95647093822155], [57.821127647775704, 38.02238890202888], [56.9926502317698, 38.59367792169241], [57.55097895081036, 40.10979108926101], [58.36693238711237, 40.17570905306834]],
            'Московская область': [[55.893883498587, 35.72292463132332], [55.41437151225044, 36.498947143853044], [55.1618547946257, 37.64450418615881], [55.267265349879814, 39.122642305263035], [55.99734931881631, 38.19880598082289]],
            'Ленинградская область': [[59.28041606148386, 28.677526565686613], [59.08906519803366, 30.65506547990652], [59.626599571402394, 32.918248903958194], [60.669435683860065, 34.59513789518864], [59.38103787776721, 34.5019158167683]],
            'Удмуртская Республика': [[58.14978137903983, 52.5061273653415], [57.47089498257073, 51.95681100028041], [57.13856604662845, 51.6491938358462], [56.52550470936395, 51.71511179965353], [56.52550470936395, 53.36306089483679]],
            'Москва': [[55.81576501867455, 37.47184840597972], [55.19580089787212, 37.06536042322606], [55.5056953741698, 37.46261004273532], [55.74042810322341, 36.99607269889306], [55.16942709287569, 37.04688369673726]],
            'Республика Северная Осетия – Алания': [[43.03539539042997, 43.680923240792254], [43.355306290125206, 44.36456212087796], [43.01851152350287, 44.572425293877], [42.79181974626276, 44.42923066358877], [42.65608405787323, 44.11974549490132]],
            'Чеченская Республика': [[43.86405314382603, 45.904440059892266], [43.52397975055493, 45.1793315279052], [43.02458386193266, 45.25118913017419], [42.684575648847606, 45.49289197416987], [43.2724159607852, 46.2637280712372]],
            'Санкт-Петербург': [[60.22150654922611, 29.590040572350826], [60.083331056681395, 30.073446260342198], [59.91675268018192, 30.40007175263124], [59.69828501932525, 30.357610442199565], [59.89546179256075, 29.766418350804706]],
        }
        self.regions = { # Каждый регион рф с тремя точками, чтобы более взвешенно было использовать вообще эти признкаи 
            "Республика Адыгея": [[44.92605894326964, 39.24149112387687], [44.898244027862106, 40.17244003556427], [44.16958498352041, 40.267162965300464]],
            "Республика Башкортостан": [[55.758911687514434, 56.19473348179365], [54.14416370746018, 55.83185569048906], [53.03134045716681, 57.646244647011976]],
            "Республика Бурятия": [[55.26631900718118, 112.36818504955477], [52.70937855394234, 109.29201340156052], [52.03867527645436, 100.94240464271897]],
            "Республика Алтай": [[51.54622246248489, 86.92197817640705], [50.39789844935198, 85.37290602509566], [50.22952213034648, 88.21836490002146]],
            "Республика Дагестан": [[44.35154961321286, 46.33741727556742], [43.409240660296355, 47.02955589636612], [42.10250497220349, 47.062514878308924]],
            "Республика Ингушетия": [[43.36747268830555, 44.7829640415739], [43.163470709353355, 44.9944508423735], [42.7957541950987, 44.83240251448809]],
            "Кабардино-Балкарская Республика": [[43.69512083788881, 42.9931123172748], [43.22257615967215, 43.43521677128595], [43.67052710278688, 44.01335336499284]],
            "Республика Калмыкия": [[47.360895499767025, 45.125811902440006], [45.610107377563345, 45.80781966533629], [46.19729931420337, 43.15492513022754]],
            "Карачаево-Черкесская Республика": [[43.770203759906714, 41.06669206311687], [44.12158741886915, 41.96332023467201], [44.040055655573404, 42.15626555135856]],
            "Республика Карелия": [[65.33491842250557, 32.72388535998275], [62.08973047207155, 32.44910929936088], [63.740661417637725, 35.499123572263706]],
            "Республика Коми": [[66.38103616460685, 61.12104044306891], [62.33880396252449, 50.88178338617377], [62.39994544458974, 57.561470393247]],
            "Республика Марий Эл": [[56.590765964996436, 46.52317815557871], [56.27489435366022, 48.27000428691696], [56.75976544904637, 49.32469170908642]],
            "Республика Мордовия": [[54.5508410569312, 43.14516397733575], [54.07659357987614, 44.72170204072522], [54.64410755651699, 45.82736821120087]],
            "Республика Саха (Якутия)": [[69.22448940216805, 120.00196571724118], [69.9631370753075, 147.96852868759876], [61.516498669603685, 127.20547436112116]],
            "Республика Северная Осетия – Алания": [[43.60558269093525, 42.88968120127323], [43.154536402971125, 43.43458487228184], [43.638454312859814, 44.29734901804549]],
            "Республика Татарстан": [[56.04519796328764, 49.39942465198553], [54.785543360549674, 50.94199177684949], [55.469495959849795, 52.941032846826275]],
            "Республика Тыва": [[51.2456491305227, 90.9298177827723], [52.70505584153469, 96.7802837002021], [52.91723210903149, 97.57009659905515]],
            "Удмуртская Республика": [[57.82402697946844, 52.911040914086705], [56.63482325199866, 52.01016204997841], [56.51378588507949, 53.48232994986269]],
            "Республика Хакасия": [[54.62767229744404, 89.80627585913277], [53.177979169220116, 90.55334613668597], [51.935717852765166, 89.19104151291246]],
            "Чеченская Республика": [[43.69884858885581, 45.315118041618575], [42.97168929014866, 46.106133629616096], [42.85099221001539, 45.34807702445181]],
            "Чувашская Республика": [[55.76091444007075, 46.57146022173601], [55.2006073036481, 47.59318868956614], [55.12529679050372, 46.362719997125566]],
            "Алтайский край": [[52.86223315038347, 80.11542036652763], [51.49903228349818, 82.663082053845], [53.127093906701724, 85.51183090670182]],
            "Краснодарский край": [[46.31074813381072, 38.909403166993144], [44.85981570064398, 40.86817893425801], [44.46706098184724, 38.836470026722644]],
            "Красноярский край": [[74.29998847221694, 97.01456646247549], [67.53176518858069, 95.08097280292598], [59.5205127706153, 93.14737914337651]],
            "Приморский край": [[46.75738726068642, 137.02473752221772], [44.889567469162984, 134.2561829642264], [43.88465655623558, 131.70735495845662]],
            "Ставропольский край": [[45.72275702555448, 41.80119723402134], [44.88826632197386, 44.503833826346195], [44.30939309256988, 43.097583892128384]],
            "Хабаровский край": [[59.575435834929976, 140.86926768531347], [55.27527372810828, 134.27747111866748], [50.56499919973235, 138.3204396795437]],
            "Амурская область": [[55.33544780217946, 124.0385448488373], [54.27169562504596, 129.75143520659714], [50.96540641472742, 128.25729465149075]],
            "Архангельская область": [[65.1659039740523, 45.73012963909546], [62.52267600266858, 39.369865141704445], [61.94924847350461, 45.5762522722231]],
            "Астраханская область": [[47.996451650924975, 46.28360173798203], [47.06180149677717, 47.73379701422113], [46.00373982615299, 47.162507966005734]],
            "Белгородская область": [[50.70516432200932, 36.257561704847966], [51.02523348077553, 37.86713427146496], [50.34758720702955, 38.633926898035924]],
            "Брянская область": [[53.532404906781885, 33.71927352280244], [52.54008508010944, 34.379416571832515], [52.527916632879034, 32.138931072094095]],
            "Владимирская область": [[56.25670566310943, 39.390950875319184], [55.53865049281861, 41.009478839197655], [56.06861785126442, 42.10726302339348]],
            "Волгоградская область": [[50.41376669402943, 42.69319275335031], [49.8603563609545, 46.13062398925347], [48.562067021068586, 43.67066135123746]],
            "Вологодская область": [[59.96750021175527, 37.20348823296598], [59.8461261395854, 40.46038792567746], [60.23686671063636, 44.53539853429153]],
            "Воронежская область": [[51.46978556132624, 38.87785855154275], [51.325384572858916, 41.472473638931845], [50.20052169201741, 40.52233291827925]],
            "Ивановская область": [[56.89212622055957, 40.26326198282266], [57.197767580974705, 42.656387481119346], [56.7554771323364, 41.90723515693676]],
            "Иркутская область": [[60.5406778103032, 107.25368170423205], [57.96338471807506, 113.1942344008328], [55.09041268145255, 103.27463225650888]],
            "Калининградская область": [[54.53921876665655, 20.700273136253113], [54.94718419610061, 21.831978564193857], [54.453727246114475, 22.159357795831678]],
            "Калужская область": [[54.95073865595242, 36.52293158694492], [54.30203094054588, 34.501447252741805], [54.13501617860586, 35.81980660113514]],
            "Камчатский край": [[62.57071306168475, 167.75149144587837], [58.93650608665844, 161.18300196570692], [55.40685742367286, 157.87289703081737]],
            "Кемеровская область": [[56.08774676808548, 86.8161402954107], [54.842223548722636, 87.54123793702705], [53.25576733902917, 88.00266370896473]],
            "Кировская область": [[59.59438316299888, 47.965072300925534], [57.9330657177474, 49.366990097657705], [59.00647919506038, 51.92048322741988]],
            "Костромская область": [[58.78528367351821, 42.07368891501816], [58.023799586146694, 43.642554172537864], [58.868880115687034, 46.272710633673825]],
            "Курганская область": [[55.99509349571171, 62.97861647640627], [54.67845844887939, 64.17356864545087], [55.45675201722766, 67.13107526383628]],
            "Курская область": [[52.009416927983594, 34.95073809904637], [51.22460330661206, 35.862196951576266], [51.674729852768046, 37.52173998737003]],
            "Ленинградская область": [[60.640763750843604, 29.779513970696268], [59.11029574446028, 30.377572463470248], [60.1979258842111, 33.965923420114095]],
            "Липецкая область": [[53.21372261741351, 39.26586165956722], [52.232786838627085, 38.368681547252386], [52.3202287168659, 40.028067772684246]],
            "Магаданская область": [[63.00735082042823, 148.05129991606253], [61.33838116323921, 154.1608707510751], [64.1346988587507, 158.8548093194384]],
            "Московская область": [[55.78778979929092, 35.91534348014906], [56.07416012861978, 37.96945356541069], [54.95330026060825, 38.871031285425765]],
            "Мурманская область": [[68.73107029769258, 31.01821842278845], [67.27343109527371, 34.67694989615024], [67.1032115130584, 39.65282469992228]],
            "Нижегородская область": [[57.658789876431584, 45.969014210689544], [56.423026625188974, 44.65841245205228], [55.31659779897297, 43.485111830034164]],
            "Новгородская область": [[58.610653483778144, 34.458415049664254], [58.83420409638191, 32.258955800568664], [57.521232017641665, 31.30469305757481]],
            "Новосибирская область": [[56.10460179544118, 77.2274756881771], [54.350557725331925, 79.6444678268982], [55.38730579310715, 82.32513183529798]],
            "Омская область": [[57.48570921604128, 71.79297544978454], [55.819174810488384, 74.78125663947608], [54.65412315208245, 71.7050848265583]],
            "Оренбургская область": [[53.23860511703638, 53.17572934224887], [51.43814948699889, 56.04839383387288], [51.484637536978205, 59.62989761563788]],
            "Орловская область": [[53.18390498093944, 35.7231062662248], [52.453109703050444, 36.419589371568065], [52.90783461951941, 37.60590674880112]],
            "Пензенская область": [[53.478249630273886, 43.12390331905676], [52.65939535041118, 44.4626489082226], [53.478249630273886, 46.28382534033108]],
            "Пермский край": [[60.425944414675605, 54.44219732332104], [58.67311410471907, 57.723452860869685], [57.2544004583039, 55.815331434143026]],
            "Псковская область": [[58.47852108082767, 28.573020668018724], [57.321664240311094, 29.382645594669803], [56.26741478175486, 30.020803739503325]],
            "Ростовская область": [[48.98707063102576, 41.265318007946135], [47.28878935897061, 40.06214288447427], [46.84751501464503, 42.60732106390148]],
            "Рязанская область": [[54.93248383606741, 40.001955980184896], [54.55782452946471, 41.99914875437534], [53.8864459354599, 40.37143664341013]],
            "Самарская область": [[54.02005615607113, 51.341132742059266], [53.1924634828399, 48.88952284825294], [52.62528001582923, 50.83390310885797]],
            "Саратовская область": [[51.780384230323456, 43.79086220921509], [50.84880362102235, 47.242527975163355], [51.81272820005476, 48.86376492583604]],
            "Сахалинская область": [[52.492986491586294, 142.28649791270425], [50.359318247120186, 142.76632643808034], [48.17859426695814, 142.38246361777948]],
            "Свердловская область": [[60.22675109531298, 60.91149351438096], [57.12196192113258, 59.021845115017186], [57.78392263340816, 64.03161063891186]],
            "Смоленская область": [[55.31957854575172, 31.62004862281214], [55.49422618091606, 34.08098607314636], [54.19117398183695, 32.76262672475303]],
            "Тамбовская область": [[53.08676859573629, 40.65210689890502], [52.97227234824915, 42.37823612237559], [52.10773062042011, 41.41363449749498]],
            "Тверская область": [[56.52450181220454, 32.4593185912604], [57.17102551073382, 34.885012644674596], [58.04457035513784, 36.59726722821744]],
            "Томская область": [[59.46392413075521, 78.29038794358524], [57.381220804663656, 81.50791126598172], [58.91459543404722, 86.48988286195049]],
            "Тульская область": [[54.48710927519623, 37.73118989138564], [53.65554174616248, 36.7094613963808], [53.492454332013764, 38.36839690977575]],
            "Тюменская область": [[58.8978780120261, 71.3221752153785], [57.97786108898316, 68.2020580908476], [55.9664657126195, 68.9930736998836]],
            "Ульяновская область": [[54.33331398613259, 49.22704472715171], [54.08917293263253, 47.20556039294859], [53.11130989249129, 47.27147836036826]],
            "Челябинская область": [[55.731613269311545, 60.56954026164204], [54.28272374436436, 60.525594950028925], [52.993151110951054, 59.75655199679949]],
            "Забайкальский край": [[50.48233599663634, 111.8537578822273], [52.55193111714264, 117.1987065428334], [55.68286595531944, 118.32002444365989]],
            "Ярославская область": [[58.18855038373426, 38.00358055737243], [58.356824152219126, 40.13683086353341], [57.21018422655442, 38.839103593952146]],
            "Москва": [[55.439786190373276, 36.903778436186656], [55.5083864500814, 37.36880897006018], [55.801293009535414, 37.642731065355555]],
            "Санкт-Петербург": [[60.18973456804848, 29.81264069743496], [59.88599518929698, 30.346582797020684], [59.88026441501149, 29.798364170708062]],
            "Еврейская автономная область": [[49.0021019273059, 132.05102059864146], [47.99661954272556, 131.56671707209063], [48.54105948361382, 134.0097593060248]],
            "Ненецкий автономный округ": [[66.64089326758548, 47.60412879330548], [67.6783978831187, 55.47549509504276], [68.42768079761849, 62.158730634253665]],
            "Ханты-Мансийский автономный округ – Югра": [[63.160349530589926, 62.93325205131236], [60.893580931179706, 69.46497418087077], [61.90859946175348, 80.66221211725662]],
            "Чукотский автономный округ": [[68.51055905518406, 164.76927100035735], [64.75592058976905, 172.02374373693084], [67.50771323171331, -179.8289253435327]],
            "Ямало-Ненецкий автономный округ": [[70.06478636293643, 70.3983911298984], [64.45283990367591, 73.65034418926862], [68.05601392799468, 79.80268781510419]],
        }

        for region, coord in self.centers_of_regions.items():
            self.coords_of_regions[region].append(coord)

        for region, list_coord in self.regions.items():
            for coord in list_coord:    
                self.coords_of_regions[region].append(coord)
            

    def is_outward(self, point1, point2):
        lat1, lon1 = point1
        lat2, lon2 = point2
        g = Geod(ellps='WGS84')
        azimuth, _, _ = g.inv(lon1, lat1, lon2, lat2)
        a_deg = (azimuth + 360) % 360
        if (a_deg >= 0 and a_deg <= 180) or (a_deg >= 350 and a_deg <= 360):
            return True 
        return False 

    def _local_xy_km(self, lat0, lon0, lat, lon):
        x = (lon - lon0) * 111.320 * math.cos(math.radians((lat0 + lat) / 2))
        y = (lat - lat0) * 110.574
        return x, y

    def _point_in_corridor(self, corridor, lat, lon):
        dx = (lon - corridor['lon0']) * 111.320 * math.cos(
            math.radians((corridor['lat0'] + lat) / 2))
        dy = (lat - corridor['lat0']) * 110.574

        along = dx * corridor['vx'] + dy * corridor['vy']
        cross = abs(dx * corridor['vy'] - dy * corridor['vx'])

        if along <= 0 or along > corridor['L_max']:
            return False
        return cross <= corridor['W'] / 2

    def _region_in_corridor(self, corridor, region):
        for p in (self.coords_of_regions.get(region) or []):
            if not p or len(p) < 2:
                continue
            if self._point_in_corridor(corridor, p[0], p[1]):
                return True
        return False

  
    def first_part(
        self,
        start_date=None,
        end_exclusive=None,
        regions=None,
    ):
        if start_date is None or end_exclusive is None:
            default_start, default_end = _get_default_period()
        else:
            default_start, default_end = None, None
        start_time = _as_moscow_hour(
            default_start if start_date is None else start_date
        )
        end_time = _as_moscow_hour(
            default_end if end_exclusive is None else end_exclusive
        )
        if start_time >= end_time:
            raise ValueError("Начало периода должно быть раньше конца периода")

        regions = list(self.coords_of_regions) if regions is None else list(regions)
        region_nature_types = {}
        with open(
            STABLE_DATA_DIR / "terrain_binary_ru.csv",
            encoding="utf-8-sig",
        ) as terrain_file:
            for line in terrain_file.readlines()[1:]:
                cur_info = line.strip().split(",")
                region_nature_types[cur_info[0]] = list(
                    map(int, cur_info[1:])
                )

        moscow_times = pd.date_range(
            start=start_time,
            end=end_time,
            freq="h",
            inclusive="left",
        )
        if not regions:
            raise ValueError("Для географических признаков не заданы регионы")

        table_first_part_out = []
        for region in regions:
            if region not in self.number_of_neighbors:
                raise ValueError(f"Неизвестный регион для геопризнаков: {region}")
            if region not in region_nature_types:
                raise ValueError(
                    f"В terrain_binary_ru.csv нет данных для региона {region}"
                )
            table_first_part_out.append(pd.DataFrame({
                "region": region,
                "date": moscow_times.strftime("%Y-%m-%d"),
                "hour": moscow_times.hour.astype("int64"),
                "neighbors": self.number_of_neighbors[region],
                "mountains": region_nature_types[region][0],
                "plato": region_nature_types[region][1], 
                'taiga': region_nature_types[region][2],
                'steppe': region_nature_types[region][3],
                'tundra': region_nature_types[region][4],
                'under_vector': 0
            }))
        table_first_part_out = pd.concat(table_first_part_out, ignore_index=True)
    
        return table_first_part_out
    
    def clean_target(self, t):
        fix = {"Башкортостан": "Республика Башкортостан",
            "Калмыкия": "Республика Калмыкия",
            "Марий Эл": "Республика Марий Эл",
            "Мордовия": "Республика Мордовия",
            "Мордовия? subject is Республика Мордовия": "Республика Мордовия",
            "Татарстан": "Республика Татарстан",
            "Республика Удмуртия": "Удмуртская Республика",
            "Республика Чувашия": "Чувашская Республика"                          
        }
        t["region"] = t["region"].replace(fix)
        t = t.drop_duplicates()
        return t
    
    def vector_part(self, schea, target, d, w):
        """Build leakage-free vector risk from one vector per regional attack episode."""
        if "hour" not in target.columns and "time" in target.columns:
            target = target.rename(columns={"time": "hour"})
        target_table = self.clean_target(target[["region", "date", "hour"]].copy())
        target_table["region"] = target_table["region"].astype("string").str.strip()
        target_table["_dt"] = (
            pd.to_datetime(target_table["date"])
            + pd.to_timedelta(pd.to_numeric(target_table["hour"]), unit="h")
        )
        target_table = (
            target_table[["region", "_dt"]]
            .drop_duplicates(["region", "_dt"])
            .sort_values(["_dt", "region"])
            .reset_index(drop=True)
        )
        target_table["_gap_h"] = (
            target_table.groupby("region")["_dt"]
            .diff()
            .dt.total_seconds()
            .div(3600)
        )
        attack_starts = (
            target_table.loc[
                target_table["_gap_h"].isna() | (target_table["_gap_h"] > 2),
                ["region", "_dt"],
            ]
            .reset_index(drop=True)
        )
        attack_start_times = pd.DatetimeIndex(attack_starts["_dt"])
        attack_start_seconds = attack_start_times.as_unit("s").asi8

        fillin_table = schea.copy()
        fillin_table["region"] = fillin_table["region"].astype("string").str.strip()
        fillin_table["date"] = pd.to_datetime(fillin_table["date"]).dt.strftime("%Y-%m-%d")
        fillin_table["hour"] = pd.to_numeric(fillin_table["hour"]).astype("int64")
        fillin_table["_dt"] = (
            pd.to_datetime(fillin_table["date"])
            + pd.to_timedelta(fillin_table["hour"], unit="h")
        )
        risk_counter = defaultdict(int)

        neighbor_table = pd.read_csv(
            STABLE_DATA_DIR / "neighbouring_regions_ru.csv",
            encoding="utf-8-sig",
        )
        from_region_to_neighbors = {}
        for region, neighbors in neighbor_table.itertuples(index=False, name=None):
            if pd.isna(neighbors) or neighbors.strip() == "-":
                from_region_to_neighbors[region] = []
            else:
                from_region_to_neighbors[region] = [
                    neighbor.strip() for neighbor in neighbors.split(";")
                ]

        from_region_to_neighbors_distance = {}
        for region, neighbors in from_region_to_neighbors.items():
            if region not in self.centers_of_regions:
                continue
            distances = [
                geodesic(
                    self.centers_of_regions[region],
                    self.centers_of_regions[neighbor],
                ).km
                for neighbor in neighbors
                if neighbor in self.centers_of_regions
            ]
            if distances:
                from_region_to_neighbors_distance[region] = distances

        excluded_regions = {
            "Псковская область",
            "Смоленская область",
            "Брянская область",
            "Курская область",
            "Белгородская область",
            "Воронежская область",
            "Ростовская область",
            "Краснодарский край",
            "Калининградская область",
        }

        for i, attack in attack_starts.iterrows():
            if i % 1000 == 0:
                print(f"GettingGeoSpaceValue -> {i}/{len(attack_starts)} attack starts")

            region = attack["region"]
            attack_dt = attack["_dt"]
            if region in excluded_regions or region not in from_region_to_neighbors_distance:
                continue

            neighbor_distances = from_region_to_neighbors_distance[region]
            max_time = max(neighbor_distances) * 1.6 / 150 + 1
            min_time = min(neighbor_distances) / 200 - 1
            neighbors = set(from_region_to_neighbors.get(region, ()))
            attack_seconds = attack_dt.to_datetime64().astype("datetime64[s]").astype("int64")

            # Only earlier attack starts are observable at prediction time.
            search_from = np.searchsorted(
                attack_start_seconds,
                attack_seconds - math.ceil(max_time * 3600),
                side="left",
            )
            for source_index in range(i - 1, search_from - 1, -1):
                source = attack_starts.iloc[source_index]
                source_region = source["region"]
                diff_seconds = attack_seconds - attack_start_seconds[source_index]
                diff_hours = diff_seconds / 3600

                if diff_hours > max_time:
                    break
                if diff_hours <= 0 or diff_hours < min_time:
                    continue
                if source_region not in neighbors or source_region not in self.centers_of_regions:
                    continue

                point_target = self.centers_of_regions[region]
                point_source = self.centers_of_regions[source_region]
                if not self.is_outward(point_source, point_target):
                    continue

                lat_target, lon_target = point_target
                lat_source, lon_source = point_source
                dx, dy = self._local_xy_km(
                    lat_source, lon_source, lat_target, lon_target
                )
                if math.hypot(dx, dy) < 50:
                    continue

                theta = math.atan2(dx, dy)
                corridor = {
                    "lat0": lat_target,
                    "lon0": lon_target,
                    "vx": math.sin(theta),
                    "vy": math.cos(theta),
                    "W": w,
                    "L_max": d,
                }

                for affected_region in self.coords_of_regions:
                    if affected_region == region:
                        continue
                    if not self._region_in_corridor(corridor, affected_region):
                        continue

                    for hours_after in range(1, 9):
                        risk_counter[
                            (affected_region, attack_dt + timedelta(hours=hours_after))
                        ] += 1

                # At most one vector is created per regional attack episode.
                break

        fillin_table["under_vector"] = [
            risk_counter.get((region, dt), 0)
            for region, dt in zip(fillin_table["region"], fillin_table["_dt"])
        ]
        fillin_table = fillin_table.drop(columns=["_dt"])
        return fillin_table 

    def output(
        self,
        target,
        d,
        w,
        start_date=None,
        end_exclusive=None,
        regions=None,
    ):
        d1 = self.first_part(
            start_date=start_date,
            end_exclusive=end_exclusive,
            regions=regions,
        )
        d2 = self.vector_part(d1, target, d, w)
        return d2


class LunarIlluminationBackfill:

    def __init__(self, input_module, db_path=None):

        # Используем исходный класс GettingLunarIllumination
        self.lunar = input_module.GettingLunarIllumination()

        self.timezone = ZoneInfo("Europe/Moscow")

        self.db_path = (
            Path(db_path)
            if db_path is not None
            else Path(__file__).resolve().parents[2]
            / "!DB"
            / "DataBase.duckdb"
        )

    def _get_regions(self, regions=None):

        if regions is not None:
            return list(regions)

        with duckdb.connect(
            str(self.db_path),
            read_only=True
        ) as con:

            result = con.execute("""
                SELECT DISTINCT region
                FROM actual
                WHERE region IS NOT NULL
                ORDER BY region
            """).fetchall()

        return [row[0] for row in result]

    def output(
        self,
        start_date="2026-10-14 00:00:00",
        end_exclusive=None,
        regions=None
    ):

        # Начало периода
        start = pd.Timestamp(start_date)

        # Конец периода — начало текущего часа по Москве
        if end_exclusive is None:
            end_exclusive = (
                datetime.now(self.timezone)
                .replace(minute=0, second=0, microsecond=0)
                .replace(tzinfo=None)
            )

        end = pd.Timestamp(end_exclusive)

        # Приводим даты к московскому времени без timezone
        if start.tzinfo is not None:
            start = (
                start.tz_convert(self.timezone)
                .tz_localize(None)
            )

        if end.tzinfo is not None:
            end = (
                end.tz_convert(self.timezone)
                .tz_localize(None)
            )

        start = start.floor("h")
        end = end.floor("h")

        if start >= end:
            raise ValueError(
                "Начало периода должно быть раньше конца периода"
            )

        # Почасовая временная шкала
        hours = pd.date_range(
            start=start,
            end=end,
            freq="h",
            inclusive="left"
        )

        regions_to_process = self._get_regions(regions)

        if not regions_to_process:
            raise ValueError(
                "В таблице actual не найдены регионы"
            )

        print(
            f"LunarIlluminationBackfill -> "
            f"{start} — {end}"
        )

        # Переводим московское время в UTC для Skyfield
        utc_hours = [
            moment.to_pydatetime()
            .replace(tzinfo=self.timezone)
            .astimezone(timezone.utc)
            for moment in hours
        ]

        # Передаём все часы одним массивом
        t = self.lunar.ts.utc(
            [moment.year for moment in utc_hours],
            [moment.month for moment in utc_hours],
            [moment.day for moment in utc_hours],
            [moment.hour for moment in utc_hours]
        )

        # Положение Земли
        earth_position = self.lunar.earth.at(t)

        # Видимое положение Луны с Земли
        moon_position = (
            earth_position
            .observe(self.lunar.moon)
            .apparent()
        )

        # Освещённость Луны
        lunar_illumination = (
            moon_position.fraction_illuminated(
                self.lunar.sun
            ) * 100
        )

        # Угол фазы Луны
        lunar_phase_angle = almanac.moon_phase(
            self.lunar.eph,
            t
        ).degrees

        # Названия фаз — из исходного класса
        lunar_phase = [
            self.lunar._get_phase_name(float(angle) % 360)
            for angle in lunar_phase_angle
        ]

        # Таблица лунных признаков
        base = pd.DataFrame({

            "date": hours.strftime("%Y-%m-%d"),

            "hour": hours.hour.astype("int64"),

            "lunar_illumination": [
                round(float(value), 3)
                for value in lunar_illumination
            ],

            "lunar_phase_angle": [
                round(float(angle) % 360, 3)
                for angle in lunar_phase_angle
            ],

            "lunar_phase": lunar_phase
        })

        # Размножаем значения для каждого региона
        frames = []

        for index, region in enumerate(
            regions_to_process,
            start=1
        ):

            frame = base.copy()
            frame.insert(0, "region", region)

            frames.append(frame)

            if index % 10 == 0 or index == len(regions_to_process):
                print(
                    f"LunarIlluminationBackfill -> "
                    f"{index}/{len(regions_to_process)}"
                )

        result = pd.concat(
            frames,
            ignore_index=True
        )

        result = result.sort_values(
            ["region", "date", "hour"]
        ).reset_index(drop=True)

        return result


class GlobalAttackLagsBackfill:

    def __init__(self, db_path=None):

        # Прежний набор окон
        self.windows = {
            "3h": 3,
            "6h": 6,
            "12h": 12,
            "1d": 24,
            "2d": 48,
            "3d": 72,
            "7d": 168,
            "30d": 720
        }

        # Длина интервала для тренда
        self.trend_interval = 3

        # Максимальная необходимая предыстория
        self.history_hours = max(
            self.windows.values()
        )

        self.timezone = ZoneInfo("Europe/Moscow")

        self.db_path = (
            Path(db_path)
            if db_path is not None
            else Path(__file__).resolve().parents[2]
            / "!DB"
            / "DataBase.duckdb"
        )

    def output(
        self,
        target,
        start_date="2026-10-14 00:00:00",
        end_exclusive=None,
        regions=None,
    ):

        # Начало периода
        start = pd.Timestamp(start_date)

        # Конец периода — начало текущего часа по Москве
        if end_exclusive is None:
            end_exclusive = (
                datetime.now(self.timezone)
                .replace(minute=0, second=0, microsecond=0)
                .replace(tzinfo=None)
            )

        end = pd.Timestamp(end_exclusive)

        # Приводим даты к московскому времени без timezone
        if start.tzinfo is not None:
            start = (
                start.tz_convert(self.timezone)
                .tz_localize(None)
            )

        if end.tzinfo is not None:
            end = (
                end.tz_convert(self.timezone)
                .tz_localize(None)
            )

        start = start.floor("h")
        end = end.floor("h")

        if start >= end:
            raise ValueError(
                "Начало периода должно быть раньше конца периода"
            )

        # Начало предыстории для расчёта 720-часового лага
        history_start = (
            start - pd.Timedelta(hours=self.history_hours)
        )

        print(
            f"GlobalAttackLagsBackfill -> "
            f"{start} — {end}"
        )

        print(
            f"Предыстория -> "
            f"{history_start} — {start}"
        )

        target_events = target.copy()
        if (
            "hour" not in target_events.columns
            and "time" in target_events.columns
        ):
            target_events = target_events.rename(columns={"time": "hour"})
        target_events = _normalize_keys(
            target_events[["region", "date", "hour"]]
        ).drop_duplicates(["region", "date", "hour"])
        target_events["_dt"] = (
            pd.to_datetime(target_events["date"])
            + pd.to_timedelta(target_events["hour"], unit="h")
        )
        target_events = target_events.loc[
            target_events["_dt"].ge(start)
            & target_events["_dt"].lt(end)
        ]
        target_hourly_counts = (
            target_events.groupby("_dt").size().astype(float)
        )

        # Берём из БД только историю до начала додепа.
        with duckdb.connect(
            str(self.db_path),
            read_only=True
        ) as con:

            hourly = con.execute(
                """
                SELECT
                    CAST(date AS DATE) AS date,
                    CAST(hour AS BIGINT) AS hour,
                    SUM(COALESCE(alert, 0)) AS alert

                FROM actual

                WHERE
                    CAST(date AS TIMESTAMP)
                    + CAST(hour AS BIGINT) * INTERVAL '1 hour' >= ?

                    AND

                    CAST(date AS TIMESTAMP)
                    + CAST(hour AS BIGINT) * INTERVAL '1 hour' < ?

                GROUP BY date, hour

                ORDER BY date, hour
                """,
                [
                    history_start.to_pydatetime(),
                    start.to_pydatetime()
                ]
            ).df()

            # Список регионов для итоговой таблицы
            regions_from_database = con.execute(
                """
                SELECT DISTINCT region
                FROM actual
                WHERE region IS NOT NULL
                ORDER BY region
                """
            ).fetchdf()["region"].tolist()

        if regions is None:
            regions = sorted(
                set(regions_from_database)
                | set(target_events["region"].dropna().tolist())
            )
        else:
            regions = list(dict.fromkeys(regions))
        if not regions:
            raise ValueError(
                "Не найдены регионы для итоговой таблицы лагов"
            )

        # Собираем временной индекс
        if not hourly.empty:

            hourly["_dt"] = (
                pd.to_datetime(hourly["date"])
                + pd.to_timedelta(
                    hourly["hour"].astype(int),
                    unit="h"
                )
            )

            database_hourly_counts = (
                hourly
                .set_index("_dt")["alert"]
                .astype(float)
            )

        else:

            database_hourly_counts = pd.Series(
                dtype=float
            )

        hourly_counts = pd.concat(
            [database_hourly_counts, target_hourly_counts]
        ).groupby(level=0).sum()

        # Непрерывная почасовая шкала,
        # включая предысторию
        all_hours = pd.date_range(
            start=history_start,
            end=end - pd.Timedelta(hours=1),
            freq="h"
        )

        # Часы без записей считаем нулевыми
        hourly_counts = hourly_counts.reindex(
            all_hours,
            fill_value=0.0
        )

        # Для часа t используем только часы до t
        previous_counts = hourly_counts.shift(1)

        rolling_features = {}

        # Рассчитываем все прежние лаги
        for name, window in self.windows.items():

            rolling_features[
                f"global_alerts_{name}"
            ] = previous_counts.rolling(
                window=window,
                min_periods=window
            ).sum()

        # Тренд за последние 3 часа
        recent_counts = previous_counts.rolling(
            window=self.trend_interval,
            min_periods=self.trend_interval
        ).sum()

        # Предыдущие 3 часа до последних трёх
        earlier_counts = hourly_counts.shift(
            self.trend_interval + 1
        ).rolling(
            window=self.trend_interval,
            min_periods=self.trend_interval
        ).sum()

        rolling_features[
            "global_attack_trend_3h"
        ] = recent_counts - earlier_counts

        # Часы, для которых создаём итоговые признаки
        output_hours = pd.date_range(
            start=start,
            end=end,
            freq="h",
            inclusive="left"
        )

        base = pd.DataFrame({

            "date": output_hours.strftime("%Y-%m-%d"),

            "hour": output_hours.hour.astype("int64"),

            "_dt": output_hours
        })

        # Подставляем рассчитанные значения лагов
        for column, values in rolling_features.items():

            base[column] = base["_dt"].map(values)

        base = base.drop(
            columns=["_dt"]
        )

        # Лаги глобальные, поэтому одинаковы для всех регионов
        frames = []

        for index, region in enumerate(
            regions,
            start=1
        ):

            frame = base.copy()
            frame.insert(0, "region", region)

            frames.append(frame)

            if index % 10 == 0 or index == len(regions):
                print(
                    f"GlobalAttackLagsBackfill -> "
                    f"{index}/{len(regions)}"
                )

        result = pd.concat(
            frames,
            ignore_index=True
        )

        result = result.sort_values(
            ["region", "date", "hour"]
        ).reset_index(drop=True)

        return result

class WeatherBackfill(GettingWeatherRate):

    def output(self, start_date, end_exclusive, regions=None):

        start = _as_moscow_hour(start_date)
        end = _as_moscow_hour(end_exclusive)
        if start >= end:
            raise ValueError("Начало периода должно быть раньше конца периода")

        if regions is None:
            regions_to_process = self.regions
        else:
            unknown_regions = set(regions) - set(self.regions)
            if unknown_regions:
                raise ValueError(
                    f"Нет погодных координат для регионов: "
                    f"{sorted(unknown_regions)}"
                )
            regions_to_process = {
                name: self.regions[name] for name in regions
            }
        if not regions_to_process:
            raise ValueError("Для загрузки погоды не заданы регионы")

        expected_times = pd.date_range(
            start=start,
            end=end,
            freq="h",
            inclusive="left",
        )
        expected_keys = set(
            zip(
                expected_times.strftime("%Y-%m-%d"),
                expected_times.hour.astype("int64"),
            )
        )
        api_start = start.strftime("%Y-%m-%d")
        api_end = (end - pd.Timedelta(hours=1)).strftime("%Y-%m-%d")
        checkpoint_path = module.STABLE_DATA_DIR / (
            "!WEATHER_BACKFILL_PROGRESS_"
            f"{start:%Y%m%d%H}_{end:%Y%m%d%H}.csv"
        )

        all_regions_frames = []
        completed_regions = set()
        if checkpoint_path.exists():
            previous = pd.read_csv(checkpoint_path)
            previous = _normalize_keys(previous)
            previous = previous[
                previous["region"].isin(regions_to_process)
            ]

            for region, region_frame in previous.groupby("region"):
                region_keys = set(
                    zip(region_frame["date"], region_frame["hour"])
                )
                if (
                    len(region_frame) == len(expected_keys)
                    and region_keys == expected_keys
                ):
                    completed_regions.add(region)
                    all_regions_frames.append(region_frame)

            print(f"Уже загружено регионов: {len(completed_regions)}")

        print(f"Начало додепа: {start}")
        print(f"Конец додепа (не включая): {end}")

        for region, points in regions_to_process.items():
            if region in completed_regions:
                print(f"Пропускаем готовый регион: {region}")
                continue
            print(f"\nОбрабатываем регион: {region}")

            if not points:
                raise ValueError(f"Для региона {region} нет погодных точек")

            point_frames = []

            for i, (latitude, longitude) in enumerate(points):

                print(f"Точка {i + 1}/3")

                params_1 = {
                    "latitude": latitude,
                    "longitude": longitude,
                    "start_date": api_start,
                    "end_date": api_end,
                    "hourly": [
                        "temperature_2m",
                        "relative_humidity_2m",
                        "surface_pressure",
                        "cloud_cover",
                        "precipitation",
                        "rain",
                        "snowfall",
                        "weather_code",
                        "wind_speed_10m",
                        "wind_direction_10m",
                        "wind_speed_100m",
                        "wind_direction_100m",
                    ],
                    "timezone": "Europe/Moscow",
                    "wind_speed_unit": "ms",
                }

                params_2 = {
                    "latitude": latitude,
                    "longitude": longitude,
                    "start_date": api_start,
                    "end_date": api_end,
                    "hourly": [
                        "wind_speed_950hPa",
                        "wind_direction_950hPa",
                        "geopotential_height_950hPa",
                        "wind_speed_900hPa",
                        "wind_direction_900hPa",
                        "geopotential_height_900hPa",
                    ],
                    "wind_speed_unit": "ms",
                    "timezone": "Europe/Moscow",
                    "models": "gfs_seamless",
                }

                response_1 = self._fetch_hourly(
                    "https://archive-api.open-meteo.com/v1/archive",
                    params_1,
                    "WeatherBackfill",
                )

                response_2_values = self._fetch_hourly_values(
                    "https://historical-forecast-api.open-meteo.com/v1/forecast",
                    params_2,
                    "WeatherBackfill",
                )

                values = [
                    response_1.Variables(j).ValuesAsNumpy()
                    for j in range(12)
                ]

                times_utc = pd.date_range(
                    start=pd.to_datetime(
                        response_1.Time(), unit="s", utc=True
                    ),
                    periods=len(values[0]),
                    freq=pd.Timedelta(
                        seconds=response_1.Interval()
                    ),
                )
                times = times_utc.tz_convert(MOSCOW_TZ).tz_localize(None)

                if any(len(v) != len(times) for v in values):
                    raise ValueError(
                        f"Несовпадение длины данных: {region}, точка {i + 1}"
                    )

                if any(len(v) != len(times) for v in response_2_values):
                    raise ValueError(
                        f"Несовпадение данных второго API: {region}"
                    )

                frame = pd.DataFrame({
                    "region": region,
                    "date": times.strftime("%Y-%m-%d"),
                    "hour": times.hour,

                    f"temperature_{i + 1}": values[0],
                    f"humidity_{i + 1}": values[1],
                    f"pressure_{i + 1}": values[2],
                    f"cloud_cover_{i + 1}": values[3],
                    f"precipitation_{i + 1}": values[4],
                    f"rain_{i + 1}": values[5],
                    f"snowfall_{i + 1}": values[6],
                    f"weather_code_{i + 1}": values[7],

                    f"wind_speed_10m_{i + 1}": values[8],
                    f"wind_dir_10m_{i + 1}_cos":
                        np.cos(np.deg2rad(values[9])),
                    f"wind_dir_10m_{i + 1}_sin":
                        np.sin(np.deg2rad(values[9])),

                    f"wind_speed_100m_{i + 1}": values[10],
                    f"wind_dir_100m_{i + 1}_cos":
                        np.cos(np.deg2rad(values[11])),
                    f"wind_dir_100m_{i + 1}_sin":
                        np.sin(np.deg2rad(values[11])),

                    f"wind_speed_500m_{i + 1}": response_2_values[0],
                    f"wind_direction_500m_{i + 1}_cos":
                        np.cos(np.deg2rad(response_2_values[1])),
                    f"wind_direction_500m_{i + 1}_sin":
                        np.sin(np.deg2rad(response_2_values[1])),

                    f"geopotential_height_950hPa_{i + 1}":
                        response_2_values[2],
                    f"wind_speed_1000m_{i + 1}":
                        response_2_values[3],
                    f"wind_direction_1000m_{i + 1}_cos":
                        np.cos(np.deg2rad(response_2_values[4])),
                    f"wind_direction_1000m_{i + 1}_sin":
                        np.sin(np.deg2rad(response_2_values[4])),

                    f"geopotential_height_900hPa_{i + 1}":
                        response_2_values[5],
                })

                frame = _normalize_keys(frame)
                frame["_datetime"] = (
                    pd.to_datetime(frame["date"])
                    + pd.to_timedelta(frame["hour"], unit="h")
                )
                frame = frame.loc[
                    frame["_datetime"].ge(start)
                    & frame["_datetime"].lt(end)
                ].drop(columns="_datetime")

                point_keys = set(zip(frame["date"], frame["hour"]))
                if (
                    len(frame) != len(expected_keys)
                    or point_keys != expected_keys
                ):
                    missing_hours = len(expected_keys - point_keys)
                    raise ValueError(
                        f"Неполные погодные данные для {region}, "
                        f"точка {i + 1}: отсутствует часов {missing_hours}"
                    )

                point_frames.append(frame)

            # Объединяем три точки региона
            region_data = point_frames[0]

            for point_frame in point_frames[1:]:
                region_data = pd.merge(
                    region_data,
                    point_frame,
                    on=["region", "date", "hour"],
                    how="inner",
                    validate="one_to_one",
                )

            region_keys = set(zip(region_data["date"], region_data["hour"]))
            if (
                len(region_data) != len(expected_keys)
                or region_keys != expected_keys
            ):
                raise ValueError(
                    f"Погодная таблица региона {region} "
                    "не покрывает весь интервал"
                )

            all_regions_frames.append(region_data)
            # Сохраняем только целые регионы, чтобы загрузку можно было продолжить.
            pd.concat(
                all_regions_frames,
                ignore_index=True
            ).to_csv(
                checkpoint_path,
                index=False,
                encoding="utf-8-sig"
            )

            print(f"Промежуточный результат сохранён: {region}")

        result = pd.concat(
            all_regions_frames,
            ignore_index=True
        )

        result = _normalize_keys(result)
        if result.duplicated(["region", "date", "hour"]).any():
            raise ValueError("В итоговой погодной таблице повторяются ключи")

        result = result.sort_values(
            ["region", "date", "hour"]
        ).reset_index(drop=True)

        print("\nДОДЕП ЗАВЕРШЁН")
        print("Размер таблицы:", result.shape)
        print("Количество регионов:", result["region"].nunique())
        print("Первые строки:")
        print(result.head())

        return result

class GettingTimeFeatures:  # Тайя делает
    def __init__(self):
        self.regions = GettingWeatherRate().regions
        
    def make_skeleton(self, start_date, end_exclusive, regions=None):
        start = _as_moscow_hour(start_date)
        end = _as_moscow_hour(end_exclusive)
        if start >= end:
            raise ValueError("Начало периода должно быть раньше конца периода")

        if regions is None:
            region_names = list(self.regions)
        else:
            region_names = list(regions)
            unknown_regions = set(region_names) - set(self.regions)
            if unknown_regions:
                raise ValueError(
                    f"Нет координат для регионов: {sorted(unknown_regions)}"
                )
        if not region_names:
            raise ValueError("Для временных признаков не заданы регионы")

        hours = pd.date_range(
            start=start,
            end=end,
            freq="h",
            inclusive="left",
        )
        skeleton = pd.DataFrame(
            index=pd.MultiIndex.from_product(
                [region_names, hours],
                names=["region", "datetime_hour"],
            )
        ).reset_index()
        skeleton["date"] = skeleton["datetime_hour"].dt.date
        skeleton["hour"] = skeleton["datetime_hour"].dt.hour
        return skeleton
    
    def add_calendar(self, df):
        d = pd.to_datetime(df["date"])
        df["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
            
        years =  d.dt.year.unique().tolist()
        ru = holidays.Russia(years=years)
        ua = holidays.Ukraine(years=years)
            
        df["is_holiday_ru"] = d.dt.date.isin(ru).astype(int)
        df["is_holiday_ua"] = d.dt.date.isin(ua).astype(int)

        
        return df
      
    def sun_features(self, lat, lon, day):
        obs = Observer(latitude=lat, longitude=lon)
        try:
            s = sun(obs, date=day, tzinfo="Europe/Moscow")
            sunset_h = s["sunset"].hour + s["sunset"].minute / 60
            sunrise_h = s["sunrise"].hour + s["sunrise"].minute / 60
            dark_h = 24 - (sunset_h - sunrise_h)
            polar = "no"
        except ValueError:
            sunset_h = None
            if 4 <= day.month <= 9:   
                polar = "day" # лето: полярный день
                dark_h = 0
            else:                            # зима: полярная ночь
                polar = "night"
                dark_h = 24
                
        return dark_h, sunset_h, polar
      
    def add_sun(self, df):
        df["_day"] = pd.to_datetime(df["date"]).dt.date        # ключ одного формата

        pairs = df[["region", "_day"]].drop_duplicates()                    # уникальные пары
        rows = []
        for region, day in pairs.itertuples(index=False):
            points = self.regions[region]
            lat_c = (points[0][0] + points[1][0] + points[2][0])/3
            lon_c = (points[0][1] + points[1][1] + points[2][1])/3
            dark_h, sunset_h, polar = self.sun_features(lat_c, lon_c, day)
            rows.append({"region": region, "_day": day,
                         "dark_h": dark_h, "sunset_h": sunset_h, "polar": polar})
        sun_table = pd.DataFrame(rows)

        df = pd.merge(df, sun_table, on=["region", "_day"], how="left")
        df["hours_to_sunset"] = np.where(df["polar"] == "day", 24,
        np.where(df["polar"] == "night", 0, df["sunset_h"] - df["hour"]))                          

        df = df.drop(columns=["_day", "sunset_h", "polar"])                         
        return df
    
    def output(self, start_date=None, end_exclusive=None, regions=None):
        if start_date is None or end_exclusive is None:
            default_start, default_end = _get_default_period()
            if start_date is None:
                start_date = default_start
            if end_exclusive is None:
                end_exclusive = default_end

        skeleton = self.make_skeleton(
            start_date=start_date,
            end_exclusive=end_exclusive,
            regions=regions,
        )
        skeleton = skeleton.drop(columns=["datetime_hour"])
        skeleton["date"] = skeleton["date"].astype(str)
        return self.add_sun(self.add_calendar(skeleton))

    def next_hour_output(self, now=None):
        if now is None:
            now = pd.Timestamp.now(tz="Europe/Moscow").tz_localize(None)
        next_hour = now.floor("h") + pd.Timedelta(hours=1)

        skeleton = self.make_skeleton(
            start_date=next_hour,
            end_exclusive=next_hour + pd.Timedelta(hours=1),
        ).drop(columns=["datetime_hour"])
        skeleton["date"] = skeleton["date"].astype(str)
        return self.add_sun(self.add_calendar(skeleton))

class GettingStrategicValue: # Тайя далает
    def __init__(self):
        self.border = [
            [52.321361, 32.487542],
            [51.12807108164261, 35.15946110018769],
            [50.300285107104294, 36.51077941068638],
            [50.04265472237186, 38.166159810880565],
            [49.57138933455493, 40.123823533690185],
            [48.31071360852094, 39.868735800192056],
            [47.24763104696261, 38.29128517944734]
        ]
    def add_distance(self, df):
        regions = GettingWeatherRate().regions
        dist = {}                                   # словарь: регион -> км
        for region in df["region"].unique():           # каждый регион по одному разу
            points = regions[region]
            lat_c = (points[0][0] + points[1][0] + points[2][0])/3
            lon_c = (points[0][1] + points[1][1] + points[2][1])/3
            dist[region] = self.dist_to_border(lat_c, lon_c)
        df["dist_to_border_km"] = df["region"].map(dist)
        return df
    
    def dist_to_border(self, lat, lon):
        distances = []
        for point in self.border:
            d = geodesic((lat, lon), (point[0], point[1])).km
            distances.append(d)
        return min(distances)
    def region_table(self, regions=None):
        available_regions = list(GettingWeatherRate().regions)
        region_names = (
            available_regions if regions is None else list(regions)
        )
        unknown_regions = set(region_names) - set(available_regions)
        if unknown_regions:
            raise ValueError(
                f"Нет стратегических данных для регионов: "
                f"{sorted(unknown_regions)}"
            )

        r = pd.read_csv(
            STABLE_DATA_DIR / "refines_of_regions.csv",
            encoding="utf-8-sig",
        )
        g = r.groupby("region").agg(npz_count=("name", "count"),
                                    npz_capacity=("capacity_mt", "sum")).reset_index()
        region_frame = pd.DataFrame({"region": region_names})
        res = pd.merge(region_frame, g, on="region", how="left")
        res = res.fillna(0)
        res = self.add_distance(res)

        return res

    def output(self, start_date=None, end_exclusive=None, regions=None):
        if start_date is None or end_exclusive is None:
            default_start, default_end = _get_default_period()
            if start_date is None:
                start_date = default_start
            if end_exclusive is None:
                end_exclusive = default_end

        time_features = GettingTimeFeatures()
        hourly = time_features.make_skeleton(
            start_date=start_date,
            end_exclusive=end_exclusive,
            regions=regions,
        ).drop(columns=["datetime_hour"])
        hourly["date"] = hourly["date"].astype(str)

        res = self.region_table(regions=regions)

        hourly = hourly.merge(
            res,
            on="region",
            how="left",
            validate="many_to_one",
        )

        return hourly


class GettingHistoricalStats:  # Тайя делает
    def __init__(self, db_path=None):
        self.windows = {
            "3h": 3,
            "6h": 6,
            "12h": 12,
            "1d": 24,
            "2d": 48,
            "3d": 72,
            "7d": 168,
            "30d": 720,
        }
        self.attack_counts = [5, 10, 20]
        self.history_hours = max(self.windows.values())
        self.db_path = (
            Path(db_path)
            if db_path is not None
            else DB_PATH
        )

    def output(
        self,
        target,
        start_date=None,
        end_exclusive=None,
        regions=None,
    ):
        if start_date is None or end_exclusive is None:
            default_start, default_end = _get_default_period(self.db_path)
            if start_date is None:
                start_date = default_start
            if end_exclusive is None:
                end_exclusive = default_end

        start = _as_moscow_hour(start_date)
        end = _as_moscow_hour(end_exclusive)
        if start >= end:
            raise ValueError("Начало периода должно быть раньше конца периода")

        if regions is None:
            regions = list(GettingWeatherRate().regions)
        else:
            regions = list(dict.fromkeys(regions))
        if not regions:
            raise ValueError("Для исторических признаков не заданы регионы")

        database_events, history_start = _load_actual_events(
            start,
            self.history_hours,
            db_path=self.db_path,
            regions=regions,
        )

        target_events = target.copy()
        if (
            "hour" not in target_events.columns
            and "time" in target_events.columns
        ):
            target_events = target_events.rename(columns={"time": "hour"})
        target_events = _normalize_keys(
            target_events[["region", "date", "hour"]]
        )
        target_datetimes = (
            pd.to_datetime(target_events["date"])
            + pd.to_timedelta(target_events["hour"], unit="h")
        )
        target_events = target_events.loc[
            target_datetimes.ge(start) & target_datetimes.lt(end)
            & target_events["region"].isin(regions)
        ]
        events = pd.concat(
            [database_events, target_events],
            ignore_index=True,
        ).drop_duplicates(["region", "date", "hour"])

        time_features = GettingTimeFeatures()
        df = _normalize_keys(
            time_features.make_skeleton(
                start_date=history_start,
                end_exclusive=end,
                regions=regions,
            ).drop(columns=["datetime_hour"])
        )
        df = self.add_frequency(df, events)
        df = self.add_intervals(df, events)

        output_datetimes = (
            pd.to_datetime(df["date"])
            + pd.to_timedelta(df["hour"], unit="h")
        )
        df = df.loc[
            output_datetimes.ge(start) & output_datetimes.lt(end)
        ].drop(columns=["alert"])
        return df.sort_values(
            ["region", "date", "hour"]
        ).reset_index(drop=True)

    def add_frequency(self, df, target):
        df = df.copy()
        target = target.copy()
        target["alert"] = 1
        df["_date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        target["_date"] = pd.to_datetime(target["date"]).dt.strftime("%Y-%m-%d")
        df = pd.merge(df, target[["region", "_date", "hour", "alert"]],
                    on=["region", "_date", "hour"], how="left")
        df["alert"] = df["alert"].fillna(0)
        df["_dt"] = pd.to_datetime(df["_date"]) + pd.to_timedelta(df["hour"], unit="h")
        df = df.sort_values(["region", "_dt"])
        for name, w in self.windows.items():
            df[f"region_alerts_{name}"] = df.groupby("region")["alert"].transform(
                lambda s: s.shift(1).rolling(w).sum()
            )                                          # твой цикл
        df = df.drop(columns=['_date','_dt'])                      # помощники
        return df
    
    def add_intervals(self, df, target):
        df = df.copy()
        t = target.copy()
        t["_dt"] = (pd.to_datetime(t["date"]) + pd.to_timedelta(t["hour"], unit="h")).astype("datetime64[ns]")
        t = t.sort_values(["region", "_dt"])

        # 1. начала атак
        t["gap"] = t.groupby("region")["_dt"].diff()
        starts = t[t["gap"] != pd.Timedelta(hours=1)].copy()

        # 2. интервалы и скользящие средние
        starts["interval_h"] = starts.groupby("region")["_dt"].diff().dt.total_seconds() / 3600
        cols = ["region", "_dt"]
        for n in self.attack_counts:
            starts[f"region_mean_int_{n}"] = starts.groupby("region")["interval_h"].transform(lambda s: s.rolling(n).mean())
            cols.append(f"region_mean_int_{n}")

        if starts.empty:
            for n in self.attack_counts:
                df[f"region_mean_int_{n}"] = np.nan
            return df

        # 3. раздать на каждый час
        df["_dt"] = (pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"], unit="h")).astype("datetime64[ns]")
        df = pd.merge_asof(df.sort_values("_dt"),
              starts[cols].sort_values("_dt"),
              on="_dt", by="region", allow_exact_matches=False)
        df = df.sort_values(["region", "_dt"]).drop(columns=["_dt"])
        return df


class GettingNeighborsValues:
    def __init__(self, db_path=None):
        self.windows = {
            "3h": 3,
            "6h": 6,
            "12h": 12,
            "1d": 24,
            "2d": 48,
            "3d": 72,
            "7d": 168,
            "30d": 720,
        }
        self.history_hours = max(self.windows.values())
        self.db_path = Path(db_path) if db_path is not None else DB_PATH

        neighbor_table = pd.read_csv(
            STABLE_DATA_DIR / "neighbouring_regions_ru.csv",
            encoding="utf-8-sig",
        )
        self.from_region_to_neighbors = {}
        for region, neighbors in neighbor_table.itertuples(
            index=False,
            name=None,
        ):
            region = str(region).strip()
            if pd.isna(neighbors) or str(neighbors).strip() == "-":
                self.from_region_to_neighbors[region] = []
            else:
                self.from_region_to_neighbors[region] = [
                    neighbor.strip()
                    for neighbor in str(neighbors).split(";")
                    if neighbor.strip()
                ]

    def output(
        self,
        target,
        start_date=None,
        end_exclusive=None,
        regions=None,
    ):
        if start_date is None or end_exclusive is None:
            default_start, default_end = _get_default_period(self.db_path)
            if start_date is None:
                start_date = default_start
            if end_exclusive is None:
                end_exclusive = default_end

        start = _as_moscow_hour(start_date)
        end = _as_moscow_hour(end_exclusive)
        if start >= end:
            raise ValueError("Начало периода должно быть раньше конца периода")

        if regions is None:
            regions = list(GettingWeatherRate().regions)
        else:
            regions = list(dict.fromkeys(regions))
        if not regions:
            raise ValueError("Для соседских признаков не заданы регионы")

        database_events, history_start = _load_actual_events(
            start,
            self.history_hours,
            db_path=self.db_path,
        )

        target_events = target.copy()
        if (
            "hour" not in target_events.columns
            and "time" in target_events.columns
        ):
            target_events = target_events.rename(columns={"time": "hour"})
        target_events = _normalize_keys(
            target_events[["region", "date", "hour"]]
        )
        target_datetimes = (
            pd.to_datetime(target_events["date"])
            + pd.to_timedelta(target_events["hour"], unit="h")
        )
        target_events = target_events.loc[
            target_datetimes.ge(start) & target_datetimes.lt(end)
        ]
        events = pd.concat(
            [database_events, target_events],
            ignore_index=True,
        ).drop_duplicates(["region", "date", "hour"])

        time_features = GettingTimeFeatures()
        df = _normalize_keys(
            time_features.make_skeleton(
                start_date=history_start,
                end_exclusive=end,
                regions=regions,
            ).drop(columns=["datetime_hour"])
        )

        region_set = set(regions)
        neighbor_rows = []
        for region, date, hour in events.itertuples(index=False, name=None):
            for neighbor in self.from_region_to_neighbors.get(region, ()):
                if neighbor != region and neighbor in region_set:
                    neighbor_rows.append((neighbor, date, hour))

        if neighbor_rows:
            neighbor_events = pd.DataFrame(
                neighbor_rows,
                columns=["region", "date", "hour"],
            )
            neighbor_events = (
                neighbor_events.groupby(
                    ["region", "date", "hour"],
                    as_index=False,
                )
                .size()
                .rename(columns={"size": "neighbor_alert"})
            )
            neighbor_events = _normalize_keys(neighbor_events)
        else:
            neighbor_events = pd.DataFrame(
                columns=["region", "date", "hour", "neighbor_alert"]
            )
            neighbor_events = _normalize_keys(neighbor_events)

        df = df.merge(
            neighbor_events,
            on=["region", "date", "hour"],
            how="left",
            validate="one_to_one",
        )
        df["neighbor_alert"] = pd.to_numeric(
            df["neighbor_alert"],
            errors="raise",
        ).fillna(0)
        df["_dt"] = (
            pd.to_datetime(df["date"])
            + pd.to_timedelta(df["hour"], unit="h")
        )
        df = df.sort_values(["region", "_dt"]).reset_index(drop=True)
        for name, window in self.windows.items():
            df[f"neighbors_alerts_{name}"] = df.groupby("region")[
                "neighbor_alert"
            ].transform(
                lambda values: values.shift(1).rolling(
                    window,
                    min_periods=window,
                ).sum()
            )

        output_datetimes = df["_dt"]
        df = df.loc[
            output_datetimes.ge(start) & output_datetimes.lt(end)
        ].drop(columns=["_dt", "neighbor_alert"])
        return df.sort_values(
            ["region", "date", "hour"]
        ).reset_index(drop=True)


if __name__ == "__main__":
    data_set_dodep = GetDodepDS()
    OUTPUT = _append_actual_rows(data_set_dodep.main())
    print(OUTPUT)
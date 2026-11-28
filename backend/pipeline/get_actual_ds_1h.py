import holidays 
import os
import time
import importlib.util

import duckdb
import openmeteo_requests
import pandas as pd
import numpy as np 
import requests_cache
from astral import Observer
from astral.sun import sun
from geopy.distance import geodesic
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from skyfield.api import load, load_file
from skyfield import almanac
from openai import OpenAI
from dotenv import load_dotenv
from telethon import TelegramClient
from retry_requests import retry

from backend.config import settings

STABLE_DATA_DIR = Path(__file__).resolve().parents[1] / "!stabledata"
DB_PATH = Path(__file__).resolve().parents[2] / "!DB" / "DataBase.duckdb"
KEY_COLUMNS = ["region", "date", "hour"]


def _normalize_hour_keys(frame, name, deduplicate=False):
    missing = set(KEY_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(
            f"Таблица {name} не содержит ключи: {sorted(missing)}"
        )

    result = frame.copy()
    result["region"] = result["region"].astype("string").str.strip()
    result["date"] = pd.to_datetime(
        result["date"],
        errors="raise",
    ).dt.strftime("%Y-%m-%d")
    result["hour"] = pd.to_numeric(
        result["hour"],
        errors="raise",
    ).astype("int64")
    if not result["hour"].between(0, 23).all():
        raise ValueError(f"В таблице {name} есть часы вне диапазона 0–23")
    if result.duplicated(KEY_COLUMNS).any():
        if deduplicate:
            result = result.drop_duplicates(KEY_COLUMNS)
        else:
            raise ValueError(
                f"В таблице {name} повторяются ключи region/date/hour"
            )
    return result


def _add_current_hour_targets(features, target):
    output = _normalize_hour_keys(features, "hourly features")
    target_keys = _normalize_hour_keys(
        target,
        "target",
        deduplicate=True,
    )[KEY_COLUMNS]
    target_keys["alert"] = 1
    output = output.merge(
        target_keys,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
    )
    output["alert"] = output["alert"].fillna(0).astype("int8")
    output[settings.target_col] = None
    return output


def _load_dodep_module():
    dodep_path = Path(__file__).with_name("get_dodep_ds.py")
    spec = importlib.util.spec_from_file_location(
        "dodep_pipeline_for_current_hour",
        dodep_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Не удалось загрузить pipeline из {dodep_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_target_history(past_hour, current_target, history_days=30):
    hour = past_hour.astimezone(ZoneInfo("Europe/Moscow")).replace(
        tzinfo=None,
        minute=0,
        second=0,
        microsecond=0,
    )
    history_start = hour - timedelta(days=history_days)
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        history = con.execute(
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
            [history_start, hour],
        ).df()

    current = current_target.copy()
    if "hour" not in current.columns and "time" in current.columns:
        current = current.rename(columns={"time": "hour"})
    current = _normalize_hour_keys(
        current,
        "target",
        deduplicate=True,
    )
    current_dt = (
        pd.to_datetime(current["date"])
        + pd.to_timedelta(current["hour"], unit="h")
    )
    current = current.loc[
        current_dt.ge(hour)
        & current_dt.lt(hour + timedelta(hours=1))
    ]

    history = _normalize_hour_keys(history, "actual history")
    return pd.concat(
        [history, current[KEY_COLUMNS]],
        ignore_index=True,
    ).drop_duplicates(KEY_COLUMNS)

class Getting1hDataSet:
    def __init__(self, past_hour=None):
        timezone = ZoneInfo("Europe/Moscow")
        if past_hour is None:
            now = datetime.now(timezone)
            past_hour = now.replace(
                minute=0,
                second=0,
                microsecond=0,
            ) - timedelta(hours=1)
        else:
            past_hour = pd.Timestamp(past_hour)
            if past_hour.tzinfo is None:
                past_hour = past_hour.tz_localize(timezone)
            else:
                past_hour = past_hour.tz_convert(timezone)
            past_hour = past_hour.to_pydatetime()

        self.past_hour = past_hour.replace(
            minute=0,
            second=0,
            microsecond=0,
        )
        current_hour = datetime.now(timezone).replace(
            minute=0,
            second=0,
            microsecond=0,
        )
        if self.past_hour >= current_hour:
            raise ValueError("past_hour должен обозначать завершённый час")
        
    def main(self):

        TARGET = GettingTargetVariable()
        table_of_target = TARGET.output(self.past_hour)
        if "hour" not in table_of_target.columns and "time" in table_of_target: table_of_target = table_of_target.rename(columns={"time": "hour"})
        table_of_target = _normalize_hour_keys(table_of_target, "target")
        self.print_message("0/8 - TARGET")

        
        STRATEGIC_FEATURES = TimeStrategicFeatures()
        table_of_strategic_features = STRATEGIC_FEATURES.hour_output(self.past_hour)
        self.print_message("1/8 - table_of_strategic_features")


        LUNAR_FEATURES = TimeLunarFeatures(regions=list(STRATEGIC_FEATURES.regions.keys()))
        table_of_lunar_features = LUNAR_FEATURES.hour_output(self.past_hour)
        self.print_message("2/8 - table_of_lunar_features")


        WEATHER_FEATURES = WeatherFeatures(STRATEGIC_FEATURES.regions)
        table_of_weather_features = WEATHER_FEATURES.hour_output(self.past_hour)
        self.print_message("3/8 - table_of_weather_features")


        dodep_pipeline = _load_dodep_module()
        TIME_FEATURES = dodep_pipeline.GettingTimeFeatures()
        table_of_time_features = TIME_FEATURES.output(
            start_date=self.past_hour,
            end_exclusive=self.past_hour + timedelta(hours=1),
            regions=list(STRATEGIC_FEATURES.regions),
        )
        self.print_message("4/8 - table_of_time_features")


        HISTORICAL_FEATURES = dodep_pipeline.GettingHistoricalStats(
            db_path=DB_PATH,
        )
        table_of_historical_features = HISTORICAL_FEATURES.output(
            table_of_target,
            start_date=self.past_hour,
            end_exclusive=self.past_hour + timedelta(hours=1),
            regions=list(STRATEGIC_FEATURES.regions),
        )
        self.print_message("5/8 - table_of_historical_features")


        GLOBAL_ATTACK_LAGS = dodep_pipeline.GlobalAttackLagsBackfill(
            db_path=DB_PATH,
        )
        table_of_global_attack_lags = GLOBAL_ATTACK_LAGS.output(
            table_of_target,
            start_date=self.past_hour,
            end_exclusive=self.past_hour + timedelta(hours=1),
            regions=list(STRATEGIC_FEATURES.regions),
        )
        self.print_message("6/8 - table_of_global_attack_lags")


        NEIGHBORS_FEATURES = dodep_pipeline.GettingNeighborsValues(
            db_path=DB_PATH,
        )
        table_of_neighbor_features = NEIGHBORS_FEATURES.output(
            table_of_target,
            start_date=self.past_hour,
            end_exclusive=self.past_hour + timedelta(hours=1),
            regions=list(STRATEGIC_FEATURES.regions),
        )
        self.print_message("7/8 - table_of_neighbor_features")


        geo_features = dodep_pipeline.GettingGeoSpaceValue()
        target_history = _load_target_history(
            self.past_hour,
            table_of_target,
        )
        table_of_geo_space_features = geo_features.output(
            target_history,
            650.0,
            700.0,
            start_date=self.past_hour,
            end_exclusive=self.past_hour + timedelta(hours=1),
            regions=list(STRATEGIC_FEATURES.regions),
        )
        self.print_message("8/8 - table_of_geo_space_features")

        output = self._merge_feature_tables(
            ("lunar", table_of_lunar_features),
            [
                ("strategic", table_of_strategic_features),
                ("weather", table_of_weather_features),
                ("time", table_of_time_features),
                ("historical", table_of_historical_features),
                ("global attack lags", table_of_global_attack_lags),
                ("neighbors", table_of_neighbor_features),
                ("geo space", table_of_geo_space_features),
            ],
        )
        output = _add_current_hour_targets(output, table_of_target)

        return dodep_pipeline._append_actual_rows(
            output,
            db_path=DB_PATH,
        )

    def _merge_feature_tables(self, base_item, feature_tables):
        base_name, base = base_item
        output = _normalize_hour_keys(base, base_name)
        for name, frame in feature_tables:
            table = _normalize_hour_keys(frame, name)
            overlapping = (
                set(output.columns) & set(table.columns) - set(KEY_COLUMNS)
            )
            if overlapping:
                raise ValueError(
                    f"В таблице {name} повторяются признаки: "
                    f"{sorted(overlapping)}"
                )

            key_check = output[KEY_COLUMNS].merge(
                table[KEY_COLUMNS],
                on=KEY_COLUMNS,
                how="outer",
                validate="one_to_one",
                indicator=True,
            )
            if not key_check["_merge"].eq("both").all():
                missing = int(key_check["_merge"].eq("left_only").sum())
                extra = int(key_check["_merge"].eq("right_only").sum())
                raise ValueError(
                    f"Ключи таблицы {name} не совпадают с {base_name}: "
                    f"отсутствуют {missing}, лишние {extra}"
                )

            output = output.merge(
                table,
                on=KEY_COLUMNS,
                how="left",
                validate="one_to_one",
            )
        return output
    
    def print_message(self, message):
        print("="*45)
        print(message)
        print("="*45)
        print()


class TimeStrategicFeatures:  # Тая ляля делала
    def __init__(self):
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
        self.border = [
                    [52.321361, 32.487542],
                    [51.12807108164261, 35.15946110018769],
                    [50.300285107104294, 36.51077941068638],
                    [50.04265472237186, 38.166159810880565],
                    [49.57138933455493, 40.123823533690185],
                    [48.31071360852094, 39.868735800192056],
                    [47.24763104696261, 38.29128517944734]
                ]     

    def add_cyclic(self, df):
            dt = pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"], unit="h")   
            df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
            df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
            df["weekday_sin"] = np.sin(2 * np.pi * dt.dt.dayofweek / 7)
            df["weekday_cos"] = np.cos(2 * np.pi * dt.dt.dayofweek / 7) # день недели
            df["season_sin"] = np.sin(2 * np.pi * dt.dt.dayofyear / 365.25)
            df["season_cos"] = np.cos(2 * np.pi * dt.dt.dayofyear / 365.25)# время года
            return df 
    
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
    def dist_to_border(self, lat, lon):
            distances = []
            for point in self.border:
                d = geodesic((lat, lon), (point[0], point[1])).km
                distances.append(d)
            return min(distances)
    def add_distance(self, df):
            regions = self.regions
            dist = {}                                   # словарь: регион -> км
            for region in df["region"].unique():           # каждый регион по одному разу
                points = regions[region]
                lat_c = (points[0][0] + points[1][0] + points[2][0])/3
                lon_c = (points[0][1] + points[1][1] + points[2][1])/3
                dist[region] = self.dist_to_border(lat_c, lon_c)
            df["dist_to_border_km"] = df["region"].map(dist)
            return df
    def region_table(self):
            r = pd.read_csv(
                STABLE_DATA_DIR / "refines_of_regions.csv",
                encoding="utf-8-sig",
            )
            g = r.groupby("region").agg(npz_count=("name", "count"),
                                        npz_capacity=("capacity_mt", "sum")).reset_index()
            regions = pd.DataFrame({"region": list(self.regions.keys())})
            res = pd.merge(regions, g, on="region", how="left")
            res = res.fillna(0)
            res = self.add_distance(res)
    
            return res
    def hour_output(self, hour):
        df = pd.DataFrame({"region": list(self.regions.keys())})
        df["date"] = hour.strftime("%Y-%m-%d")
        df["hour"] = hour.hour

        df = self.add_cyclic(df)
        df = pd.merge(df, self.region_table(), on="region", how="left")
        return df
    def range_output(self, start, end):
        hours = pd.date_range(start, end, freq="h")
        df = pd.DataFrame(index=pd.MultiIndex.from_product(
                [list(self.regions.keys()), hours], names=["region", "dt"])).reset_index()
        df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
        df["hour"] = df["dt"].dt.hour
        df = df.drop(columns=["dt"])

        df = self.add_cyclic(df)
        df = self.add_calendar(df)
        df = self.add_sun(df)
        df = pd.merge(df, self.region_table(), on="region", how="left")
        return df

class TimeLunarFeatures:       #ЕГОРЧИК Помидоррчик делал
    def __init__(self, regions):
        self.regions = regions

        # Московский часовой пояс
        self.timezone = ZoneInfo("Europe/Moscow")

        # Загружаем временную шкалу и эфемериды
        self.ts = load.timescale()
        self.eph = load_file(str(STABLE_DATA_DIR / "de421.bsp"))

    def lunar_features(self, hour):
        # Если час без часового пояса, считаем его московским временем
        if hour.tzinfo is None:
            hour = hour.replace(tzinfo=self.timezone)
        else:
            hour = hour.astimezone(self.timezone)

        # Переводим дату в формат Skyfield
        t = self.ts.from_datetime(hour)

        # Получаем угол фазы Луны
        phase_angle = almanac.moon_phase(self.eph, t).degrees

        # Рассчитываем точную освещённую долю Луны
        illumination = (
            almanac.fraction_illuminated(
                self.eph,
                "moon",
                t
            ) * 100
        )

        # Определяем название фазы
        if phase_angle < 22.5 or phase_angle >= 337.5:
            phase = "Новолуние"
        elif phase_angle < 67.5:
            phase = "Растущий серп"
        elif phase_angle < 112.5:
            phase = "Первая четверть"
        elif phase_angle < 157.5:
            phase = "Растущая выпуклая Луна"
        elif phase_angle < 202.5:
            phase = "Полнолуние"
        elif phase_angle < 247.5:
            phase = "Убывающая выпуклая Луна"
        elif phase_angle < 292.5:
            phase = "Последняя четверть"
        else:
            phase = "Убывающий серп"

        return {
            "lunar_illumination": round(illumination, 2),
            "lunar_phase_angle": round(phase_angle, 2),
            "lunar_phase": phase
        }

    def hour_output(self, hour):
        # Получаем лунные признаки для указанного часа
        lunar_data = self.lunar_features(hour)

        # Создаём таблицу со всеми регионами
        df = pd.DataFrame({
            "region": list(self.regions)
        })

        # Добавляем дату и час
        df["date"] = hour.strftime("%Y-%m-%d")
        df["hour"] = hour.hour

        # Добавляем рассчитанные лунные признаки
        for column, value in lunar_data.items():
            df[column] = value

        return df



#ПОГОДНЫЕ ПРИЗНАКИ
# Спецификации переменных Open-Meteo; индексы соответствуют порядку в hourly_vars.
_SURFACE_SPEC = [
    (0, "temperature_2m", "temperature", "plain"),
    (1, "relative_humidity_2m", "humidity", "plain"),
    (2, "surface_pressure", "pressure", "plain"),
    (3, "cloud_cover", "cloud_cover", "plain"),
    (4, "precipitation", "precipitation", "plain"),
    (5, "rain", "rain", "plain"),
    (6, "snowfall", "snowfall", "plain"),
    (7, "weather_code", "weather_code", "plain"),
    (8, "wind_speed_10m", "wind_speed_10m", "plain"),
    (9, "wind_direction_10m", "wind_dir_10m", "trig"),
    (10, "wind_speed_100m", "wind_speed_100m", "plain"),
    (11, "wind_direction_100m", "wind_dir_100m", "trig"),
]
_UPPER_SPEC = [
    (0, "wind_speed_950hPa", "wind_speed_500m", "plain"),
    (1, "wind_direction_950hPa", "wind_direction_500m", "trig"),
    (2, "geopotential_height_950hPa", "geopotential_height_950hPa", "plain"),
    (3, "wind_speed_900hPa", "wind_speed_1000m", "plain"),
    (4, "wind_direction_900hPa", "wind_direction_1000m", "trig"),
    (5, "geopotential_height_900hPa", "geopotential_height_900hPa", "plain"),
]


def _template_columns(spec):
    columns = []
    for _, _, output_name, transform in spec:
        for point_idx in range(1, 4):
            if transform == "trig":
                columns.extend([
                    f"{output_name}_{point_idx}_cos",
                    f"{output_name}_{point_idx}_sin",
                ])
            else:
                columns.append(f"{output_name}_{point_idx}")
    return columns

class WeatherFeatures:
    """
    Сбор погодных признаков за завершённый час по московскому времени.

    Приземные данные берутся из Forecast API.
    Высотные данные берутся из GFS Seamless; если они временно недоступны,
    соответствующие колонки остаются в таблице и заполняются NaN.
    """

    KEY_COLUMNS = ["region", "date", "hour"]

    def __init__(self, regions):
        if not isinstance(regions, dict) or not regions:
            raise ValueError(
                "regions должен быть непустым словарём "
                "{название региона: [[lat, lon], [lat, lon], [lat, lon]]}."
            )

        self.regions = regions
        for region, points in self.regions.items():
            if len(points) != 3:
                raise ValueError(
                    f"Для региона {region!r} ожидалось 3 точки, получено {len(points)}."
                )

        # 900 секунд — срок хранения ответа в локальном кэше,
        # а не период обновления прогноза Open-Meteo.
        cache_session = requests_cache.CachedSession(
            str(STABLE_DATA_DIR / "weather_cache_hourly"),
            expire_after=900,
        )
        retry_session = retry(
            cache_session,
            retries=5,
            backoff_factor=0.2,
        )
        self.client = openmeteo_requests.Client(session=retry_session)
        self.url = "https://api.open-meteo.com/v1/forecast"

        self.surface_vars = [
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
        ]

        self.upper_vars = [
            "wind_speed_950hPa",
            "wind_direction_950hPa",
            "geopotential_height_950hPa",
            "wind_speed_900hPa",
            "wind_direction_900hPa",
            "geopotential_height_900hPa",
        ]

    # ------------------------------------------------------------------
    # Запрос к Open-Meteo
    # ------------------------------------------------------------------
    def _fetch(
        self,
        latitudes,
        longitudes,
        hourly_vars,
        past_hours,
        model=None,
        load_name="WeatherFeatures",
    ):
        params = {
            "latitude": latitudes,
            "longitude": longitudes,
            "hourly": hourly_vars,
            "timezone": "Europe/Moscow",
            "wind_speed_unit": "ms",
            "past_hours": past_hours,
            "forecast_days": 1,
        }
        if model:
            params["models"] = model

        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                return self.client.weather_api(self.url, params=params)
            except Exception as exc:
                error = str(exc).lower()

                if "minutely api request limit exceeded" in error:
                    delay, reason = 60, "Превышен минутный лимит API"
                elif "hourly api request limit exceeded" in error:
                    delay, reason = 3600, "Превышен часовой лимит API"
                elif "timeout" in error or "timed out" in error:
                    delay, reason = min(2 ** attempt, 30), "Таймаут"
                elif any(code in error for code in [
                    "503 server error",
                    "502 server error",
                    "504 server error",
                    "500 server error",
                    "service unavailable"
                ]):
                    delay, reason = min(5 * (2 ** (attempt - 1)), 30), (
                        "Временная ошибка сервера Open-Meteo")
                else:
                    raise RuntimeError(
                        f"{load_name}: ошибка запроса Open-Meteo: {exc}"
                    ) from exc

                if attempt == max_attempts:
                    raise RuntimeError(
                        f"{load_name}: не удалось выполнить запрос после "
                        f"{max_attempts} попыток. Последняя ошибка: {exc}"
                    ) from exc

                print(
                    f"{load_name}: {reason}; повтор "
                    f"{attempt + 1}/{max_attempts} через {delay} сек."
                )
                time.sleep(delay)

        raise RuntimeError(f"{load_name}: не удалось получить ответ API.")

    # ------------------------------------------------------------------
    # Приведение целевого времени к часовому поясу Москвы
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_hour(hour):
        if not isinstance(hour, (datetime, pd.Timestamp)):
            raise TypeError("hour должен быть datetime или pandas.Timestamp.")

        if hour.tzinfo is None:
            hour = hour.replace(tzinfo=ZoneInfo("Europe/Moscow"))
        else:
            hour = hour.astimezone(ZoneInfo("Europe/Moscow"))

        hour = hour.replace(minute=0, second=0, microsecond=0)

        now = datetime.now(ZoneInfo("Europe/Moscow"))
        current_floored = now.replace(
            minute=0,
            second=0,
            microsecond=0,
        )

        # Запрашиваем только полностью завершившиеся часы.
        if hour >= current_floored:
            raise ValueError(
                f"Час {hour:%Y-%m-%d %H}:00 МСК ещё не завершён "
                "или находится в будущем. Запрашивайте прошедший час."
            )

        hours_ago = int(
            (current_floored - hour).total_seconds() // 3600
        )

        # Ограничение проекта для оперативного режима.
        # Это защитный предел данного класса, а не утверждение о максимуме API.
        if hours_ago > 48:
            raise ValueError(
                f"Запрошенный час старше установленного проектом лимита "
                f"в 48 часов: {hour:%Y-%m-%d %H}:00 МСК."
            )

        # Запас нужен, чтобы API вернул целевой час в часовом массиве.
        past_hours = max(hours_ago + 2, 2)
        return hour, past_hours

    # ------------------------------------------------------------------
    # Преобразование почасового ответа одной координатной точки в DataFrame
    # ------------------------------------------------------------------
    def _parse_hourly(self, hourly, region, point_idx, spec):
        times = pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left",
        ).tz_convert("Europe/Moscow")

        data = {
            "region": region,
            "date": times.strftime("%Y-%m-%d"),
            "hour": times.hour,
        }

        for var_idx, api_name, output_name, transform in spec:
            values = np.asarray(
                hourly.Variables(var_idx).ValuesAsNumpy()
            )

            if len(values) != len(times):
                raise ValueError(
                    f"{region}, точка {point_idx}, признак {api_name}: "
                    f"длина массива ({len(values)}) не совпадает "
                    f"с количеством временных меток ({len(times)})."
                )

            if transform == "trig":
                radians = np.deg2rad(values)
                data[f"{output_name}_{point_idx}_cos"] = np.cos(radians)
                data[f"{output_name}_{point_idx}_sin"] = np.sin(radians)
            else:
                data[f"{output_name}_{point_idx}"] = values

        return pd.DataFrame(data)

    # ------------------------------------------------------------------
    # Сбор данных по всем регионам и координатным точкам
    # ------------------------------------------------------------------
    def _fetch_all(
        self,
        hourly_vars,
        spec,
        past_hours,
        model=None,
        load_name="Weather",
    ):
        all_frames = []

        for region, points in self.regions.items():
            latitudes = ",".join(str(point[0]) for point in points)
            longitudes = ",".join(str(point[1]) for point in points)

            responses = self._fetch(
                latitudes,
                longitudes,
                hourly_vars,
                past_hours,
                model=model,
                load_name=f"{load_name}/{region}",
            )

            if len(responses) != len(points):
                raise ValueError(
                    f"{region}: API вернул {len(responses)} ответов "
                    f"для {len(points)} координатных точек."
                )

            point_frames = []
            for point_idx, response in enumerate(responses, start=1):
                hourly = response.Hourly()
                if hourly is None:
                    raise ValueError(
                        f"{region}, точка {point_idx}: API не вернул hourly-данные."
                    )

                point_frames.append(
                    self._parse_hourly(
                        hourly,
                        region,
                        point_idx,
                        spec,
                    )
                )

            region_df = point_frames[0]
            for other_df in point_frames[1:]:
                region_df = pd.merge(
                    region_df,
                    other_df,
                    on=self.KEY_COLUMNS,
                    how="inner",
                    validate="one_to_one",
                )

            all_frames.append(region_df)

        if not all_frames:
            raise ValueError("Не удалось получить данные ни по одному региону.")

        result = pd.concat(all_frames, ignore_index=True)

        if result.duplicated(self.KEY_COLUMNS).any():
            duplicates = result.loc[
                result.duplicated(self.KEY_COLUMNS, keep=False),
                self.KEY_COLUMNS,
            ]
            raise ValueError(
                "После загрузки обнаружены повторяющиеся ключи "
                f"(region/date/hour):\n{duplicates.head(10)}"
            )

        return result

    # ------------------------------------------------------------------
    # Приземные признаки за один целевой час
    # ------------------------------------------------------------------
    def _surface_features(self, hour):
        hour, past_hours = self._normalize_hour(hour)
        target_date = hour.strftime("%Y-%m-%d")
        target_hour = hour.hour

        df = self._fetch_all(
            self.surface_vars,
            _SURFACE_SPEC,
            past_hours,
            load_name="Surface",
        )

        df = df[
            (df["date"] == target_date)
            & (df["hour"] == target_hour)
        ].copy()

        if df.empty:
            raise ValueError(
                f"Нет приземных данных за {target_date} "
                f"{target_hour:02d}:00 МСК."
            )

        received_regions = set(df["region"].unique())
        expected_regions = set(self.regions)
        missing_regions = expected_regions - received_regions

        if missing_regions:
            raise ValueError(
                "Приземные данные получены не по всем регионам. "
                f"Отсутствуют: {sorted(missing_regions)}"
            )

        if df.duplicated(self.KEY_COLUMNS).any():
            raise ValueError(
                "В приземных данных есть повторяющиеся записи "
                "по ключу region/date/hour."
            )

        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Высотные признаки за один целевой час
    # ------------------------------------------------------------------
    def _upper_air_features(self, hour):
        hour, past_hours = self._normalize_hour(hour)
        target_date = hour.strftime("%Y-%m-%d")
        target_hour = hour.hour

        df = self._fetch_all(
            self.upper_vars,
            _UPPER_SPEC,
            past_hours,
            model="gfs_seamless",
            load_name="UpperAir",
        )

        df = df[
            (df["date"] == target_date)
            & (df["hour"] == target_hour)
        ].copy()

        if df.empty:
            raise ValueError(
                f"Нет высотных данных за {target_date} "
                f"{target_hour:02d}:00 МСК. Возможно, GFS ещё "
                "не рассчитала этот срок."
            )

        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Публичный метод: признаки за один завершённый час
    # ------------------------------------------------------------------
    def hour_output(self, hour):
        hour, _ = self._normalize_hour(hour)

        surface_df = self._surface_features(hour)
        result = surface_df.copy()

        try:
            upper_df = self._upper_air_features(hour)

            result = pd.merge(
                surface_df,
                upper_df,
                on=self.KEY_COLUMNS,
                how="left",
                validate="one_to_one",
            )
            print(
                f"{hour:%Y-%m-%d %H}:00 МСК: "
                "приземные и высотные признаки объединены."
            )

        except (ValueError, RuntimeError) as exc:
            # Отсутствие высотных данных не отменяет приземные.
            # Но ошибки приземных данных сюда не попадают: они проверены выше.
            print(
                f"Предупреждение: высотные данные за "
                f"{hour:%Y-%m-%d %H}:00 МСК недоступны: {exc}"
            )
            for column in _template_columns(_UPPER_SPEC):
                if column not in result.columns:
                    result[column] = np.nan

        # Гарантируем полный набор колонок.
        for column in _template_columns(_SURFACE_SPEC):
            if column not in result.columns:
                result[column] = np.nan
        for column in _template_columns(_UPPER_SPEC):
            if column not in result.columns:
                result[column] = np.nan

        # Фиксируем порядок: ключи, приземные, затем высотные признаки.
        expected_columns = (
            self.KEY_COLUMNS
            + _template_columns(_SURFACE_SPEC)
            + _template_columns(_UPPER_SPEC)
        )
        result = result[expected_columns]

        # Финальные проверки таблицы погоды.
        expected_regions = set(self.regions)
        actual_regions = set(result["region"].unique())

        if actual_regions != expected_regions:
            raise ValueError(
                "Итоговая погодная таблица содержит не все регионы. "
                f"Отсутствуют: {sorted(expected_regions - actual_regions)}"
            )

        if result.duplicated(self.KEY_COLUMNS).any():
            raise ValueError(
                "Итоговая погодная таблица содержит дубликаты "
                "по region/date/hour."
            )

        if len(result) != len(self.regions):
            raise ValueError(
                f"Ожидалось {len(self.regions)} строк (по одной на регион), "
                f"получено {len(result)}."
            )

        return result.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Публичный метод: признаки за диапазон часов [start, end]
    # ------------------------------------------------------------------
    def range_output(self, start, end):
        if start.tzinfo is None:
            start = start.replace(tzinfo=ZoneInfo("Europe/Moscow"))
        else:
            start = start.astimezone(ZoneInfo("Europe/Moscow"))

        if end.tzinfo is None:
            end = end.replace(tzinfo=ZoneInfo("Europe/Moscow"))
        else:
            end = end.astimezone(ZoneInfo("Europe/Moscow"))

        start = start.replace(minute=0, second=0, microsecond=0)
        end = end.replace(minute=0, second=0, microsecond=0)

        if end < start:
            raise ValueError("Параметр end не может быть раньше start.")

        now = datetime.now(ZoneInfo("Europe/Moscow"))
        current_floored = now.replace(
            minute=0,
            second=0,
            microsecond=0,
        )
        if end >= current_floored:
            raise ValueError(
                "Диапазон содержит текущий незавершённый или будущий час."
            )

        hours_ago = int(
            (current_floored - start).total_seconds() // 3600
        )
        if hours_ago > 48:
            raise ValueError(
                "Диапазон начинается дальше установленного проектом "
                "48-часового ограничения."
            )

        past_hours = max(hours_ago + 2, 2)

        surface_df = self._fetch_all(
            self.surface_vars,
            _SURFACE_SPEC,
            past_hours,
            load_name="RangeSurface",
        )

        try:
            upper_df = self._fetch_all(
                self.upper_vars,
                _UPPER_SPEC,
                past_hours,
                model="gfs_seamless",
                load_name="RangeUpperAir",
            )
            result = pd.merge(
                surface_df,
                upper_df,
                on=self.KEY_COLUMNS,
                how="left",
                validate="one_to_one",
            )
        except (ValueError, RuntimeError) as exc:
            print(
                f"Предупреждение: высотные данные за диапазон "
                f"недоступны ({exc}). Колонки будут заполнены NaN."
            )
            result = surface_df.copy()
            for column in _template_columns(_UPPER_SPEC):
                if column not in result.columns:
                    result[column] = np.nan

        dt_series = (
            pd.to_datetime(result["date"])
            + pd.to_timedelta(result["hour"], unit="h")
        )
        start_naive = start.replace(tzinfo=None)
        end_naive = end.replace(tzinfo=None)

        result = result[
            (dt_series >= start_naive)
            & (dt_series <= end_naive)
        ].copy()

        if result.empty:
            raise ValueError(
                f"Нет данных за диапазон {start} — {end}."
            )

        if result.duplicated(self.KEY_COLUMNS).any():
            raise ValueError(
                "В range_output обнаружены дубликаты region/date/hour."
            )

        return result.reset_index(drop=True)



class GettingTargetVariable: 
    def __init__(self):
        load_dotenv()

        api_id = os.getenv("API_ID_TG")
        self.api_hash_tg = os.getenv("API_HASH_TG")
        if not api_id or not self.api_hash_tg:
            raise RuntimeError(
                "Для Telegram задайте API_ID_TG и API_HASH_TG в .env"
            )
        try:
            self.api_id_tg = int(api_id)
        except ValueError as exc:
            raise RuntimeError("API_ID_TG должен быть числом") from exc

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

        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Модель вернула пустой ответ для Telegram-чанка")
        return content.strip()
        
    def get_chunks(self, p_hour):
        p_hour = self._normalize_past_hour(p_hour)
    
        now = p_hour + timedelta(hours=1)
        end = p_hour 
        
        all_messages = []
        chunks = []
        
        with TelegramClient(
            str(STABLE_DATA_DIR / "session_tg"),
            self.api_id_tg,
            self.api_hash_tg,
        ) as client:
            # Получить сообщения за последний час
            for message in client.iter_messages('radarrussiia', offset_date=now):
                message_time = message.date.astimezone(ZoneInfo("Europe/Moscow"))
        
                if message_time < end:
                    break
                if message_time >= now:
                    continue
                
                time = message_time.strftime("|%Y-%m-%d %H:%M:%S|")
        
                text = message.text
                if not text:
                    continue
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

    def output(self, past_hour): # Тут просто собирается воедино взаимодействие с локальной нейросетью и разбиение на чанки тг паблика
        chunks = self.get_chunks(past_hour)
        dict_for_table_out = {
            "region":[],
            "date":[],
            "hour":[]
        }
        load_name = "GettingTargetVariable"
        all_steps = len(chunks)
        for cur_step, cur_chunk in enumerate(chunks, start=1):
            answer = self.get_singular_answer(cur_chunk)
            lines = [
                line.strip().strip("`").strip()
                for line in answer.splitlines()
                if line.strip()
            ]
            lines = [line for line in lines if line]
            if not lines or (
                len(lines) == 1 and lines[0].upper() == "NONE"
            ):
                print(f"{load_name} -> {cur_step}/{all_steps}")
                continue

            for line in lines:
                parts = [part.strip() for part in line.split(";")]
                if len(parts) != 3:
                    raise ValueError(
                        f"Некорректная строка от модели: {line!r}"
                    )
                region, date, hour = parts
                try:
                    parsed_date = pd.Timestamp(date).strftime("%Y-%m-%d")
                    parsed_hour = int(hour)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Некорректная дата или час от модели: {line!r}"
                    ) from exc
                if not 0 <= parsed_hour <= 23:
                    raise ValueError(
                        f"Час от модели вне диапазона 0–23: {line!r}"
                    )
                dict_for_table_out["region"].append(region)
                dict_for_table_out["date"].append(parsed_date)
                dict_for_table_out["hour"].append(parsed_hour)

            print(f"{load_name} -> {cur_step}/{all_steps}")

        table_out = pd.DataFrame(dict_for_table_out)
        table_out = _normalize_hour_keys(
            table_out,
            "target",
            deduplicate=True,
        )
        target_hour = self._normalize_past_hour(past_hour)
        target_dt = (
            pd.to_datetime(table_out["date"])
            + pd.to_timedelta(table_out["hour"], unit="h")
        )
        table_out = table_out.loc[
            target_dt.ge(target_hour.replace(tzinfo=None))
            & target_dt.lt(
                target_hour.replace(tzinfo=None) + timedelta(hours=1)
            )
        ]
        return table_out.drop_duplicates(KEY_COLUMNS).reset_index(drop=True)

    @staticmethod
    def _normalize_past_hour(past_hour):
        timezone = ZoneInfo("Europe/Moscow")
        if not isinstance(past_hour, (datetime, pd.Timestamp)):
            raise TypeError("past_hour должен быть datetime или Timestamp")
        if past_hour.tzinfo is None:
            past_hour = past_hour.replace(tzinfo=timezone)
        else:
            past_hour = past_hour.astimezone(timezone)
        return past_hour.replace(
            minute=0,
            second=0,
            microsecond=0,
        )

if __name__ == "__main__":
    data_set_1h = Getting1hDataSet()
    OUTPUT = data_set_1h.main()
    OUTPUT.to_csv(STABLE_DATA_DIR / "1h_lags.csv", index=False)
    print(OUTPUT)

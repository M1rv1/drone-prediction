
import pandas as pd
import numpy as np
import importlib.util
from pathlib import Path


# Загружаем исходный класс Миши
source = Path(__file__).with_name("!_get_input_ds.py")

spec = importlib.util.spec_from_file_location("input_ds", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

GettingWeatherRate = module.GettingWeatherRate


class WeatherBackfill(GettingWeatherRate):

    def output(self, start_date, end_date, regions=None):

        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)

        if start > end:
            raise ValueError("Дата начала позже даты окончания")

        print(f"Начало додепа: {start}")
        print(f"Конец додепа: {end}")

        # API работает по московским календарным датам,
        # а исходные метки сохраняем в UTC
        api_start = start.strftime("%Y-%m-%d")
        api_end = end.strftime("%Y-%m-%d")
        regions_to_process = (
            self.regions if regions is None
            else {name: self.regions[name] for name in regions}
        )

        checkpoint_path = (
            module.STABLE_DATA_DIR / "!WEATHER_BACKFILL_PROGRESS_744.csv"
        )

        all_regions_frames = []
        completed_regions = set()

        if checkpoint_path.exists():
            previous = pd.read_csv(checkpoint_path)

            if not previous.empty:
                counts = previous.groupby("region").size()
                completed_regions = set(
                    counts[counts == 744].index
                )

                previous = previous[
                    previous["region"].isin(completed_regions)
                ]

                all_regions_frames.append(previous)

            print(f"Уже загружено регионов: {len(completed_regions)}")

        for region, points in regions_to_process.items():
            if region in completed_regions:
                print(f"Пропускаем готовый регион: {region}")
                continue
            print(f"\nОбрабатываем регион: {region}")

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

                # Исходные временные метки в UTC
                values = [
                    response_1.Variables(j).ValuesAsNumpy()
                    for j in range(12)
                ]

                times = pd.date_range(
                    start=pd.to_datetime(
                        response_1.Time(), unit="s", utc=True
                    ),
                    periods=len(values[0]),
                    freq=pd.Timedelta(
                        seconds=response_1.Interval()
                    ),
                ).tz_localize(None)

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

                # Оставляем только нужный интервал
                frame["_datetime"] = pd.to_datetime(frame["date"]) + pd.to_timedelta(
                    frame["hour"], unit="h"
                )

                frame = frame[
                    frame["_datetime"].between(start, end)
                ].drop(columns="_datetime")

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

            all_regions_frames.append(region_data)
 # Сохраняем промежуточный результат после каждого региона
            checkpoint_path = (
                module.STABLE_DATA_DIR / "!WEATHER_BACKFILL_PROGRESS_744.csv"
            )

            pd.concat(
                all_regions_frames,
                ignore_index=True
            ).to_csv(
                checkpoint_path,
                index=False,
                encoding="utf-8-sig"
            )

            print(f"Промежуточный результат сохранён: {region}")
        print(
            f"{region}: готово, "
            f"{len(region_data)} временных строк"
        )

        result = pd.concat(
            all_regions_frames,
            ignore_index=True
        )

        result = result.sort_values(
            ["region", "date", "hour"]
        ).reset_index(drop=True)

        print("\nДОДЕП ЗАВЕРШЁН")
        print("Размер таблицы:", result.shape)
        print("Количество регионов:", result["region"].nunique())
        print("Первые строки:")
        print(result.head())

        return result


if __name__ == "__main__":

    weather = WeatherBackfill()


    result = weather.output(
    "2026-10-13 21:00",
    "2026-11-13 20:00",
)

    # Сохраняем отдельно, не трогая оригинальный CSV
    output_path = (
        module.STABLE_DATA_DIR / "!WEATHER_BACKFILL_ALL_744.csv"
    )

    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\nФайл сохранён: {output_path}")

# drone prediction

Проект для прогнозирования появления воздушной опасности со стороны БПЛА по регионам Российской Федерации на настраиваемый горизонт (20 часов по умолчанию).

python -m backend.model.initial_training

python -m backend.main     

docker compose -f deploy/docker-compose.yml up -d --build --no-deps --force-recreate drone-frontend

Платформа состоит из backend-сервиса на FastAPI, модели CatBoost, базы DuckDB и веб-интерфейса тепловой карты.

- API: `http://localhost:8000`
- Документация Swagger: `http://localhost:8000/docs`
- Документация ReDoc: `http://localhost:8000/redoc`
- Фронтенд в Docker: порт `3000` по умолчанию

## Возможности

- почасовое получение признаков;
- прогноз вероятности угрозы для регионов;
- автоматическое сохранение прогнозов в DuckDB;
- почасовый запуск фонового пайплайна;
- ежедневная проверка качества модели;
- еженедельное принудительное переобучение;
- REST API для карты и мониторинга;
- запуск через Docker Compose;
- хранение базы, модели и постоянных данных вне Docker-образа.

## Структура проекта

```text
drone-prediction/
|-- !DB/                         # файлы DuckDB
|-- backend/
|   |-- api/                     # REST-маршруты и схемы ответов
|   |-- db/                      # подключение и миграции DuckDB
|   |-- model/                   # модель CatBoost и порог классификации
|   |-- orchestrator/            # почасовый цикл и переобучение
|   |-- pipeline/                # сбор признаков и исторических данных
|   |-- !stabledata/             # постоянные данные, кэш и сессии
|   |-- config.py                # настройки приложения
|   |-- main.py                  # точка входа FastAPI
|   `-- requirements.txt         # Python-зависимости
|-- deploy/
|   |-- Dockerfile
|   |-- docker-compose.yml
|   |-- nginx.conf
|   `-- drone-prediction.service
`-- frontend/
    |-- Dockerfile
    |-- app.js
    |-- index.html
    `-- styles.css
```

## Требования

### Локальный запуск

- Python 3.12 или новее;
- `pip`;
- зависимости из `backend/requirements.txt`;
- доступ к Telegram API и OpenAI-совместимому API;
- доступ к Open-Meteo.

Для обучения на GPU нужна видеокарта NVIDIA и совместимые драйверы. Для запуска без GPU задайте `CATBOOST_TASK_TYPE=CPU`.

### Docker

- Docker Engine;
- Docker Compose v2;
- переменная `FRONTEND_PORT` необязательна.

## Быстрый запуск

Выполнять команды из корня проекта.

### Локально в Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Через Docker

```powershell
docker compose -f deploy/docker-compose.yml up -d --build
```

Проверка сервисов:

```powershell
docker compose -f deploy/docker-compose.yml ps
curl http://localhost:8000/api/v1/health
```

Остановка:

```powershell
docker compose -f deploy/docker-compose.yml down
```

## Настройки

Настройки загружаются из `backend/.env`. Файл `.env` не должен попадать в Git.

```env
API_ID_TG=
API_HASH_TG=
OPENAI_API_KEY=
OPENAI_BASE_URL=
OPENAI_MODEL=gpt-6-luna
DB_PATH=C:\абсолютный\путь\к\проекту\!DB\DataBase.duckdb
HORIZON_HOURS=20

CATBOOST_TASK_TYPE=GPU
CATBOOST_DEVICES=0

RISK_LOW_THRESHOLD=0.3
RISK_MEDIUM_THRESHOLD=0.6
```

Основные параметры:

| Параметр | Значение по умолчанию | Назначение |
|---|---:|---|
| `DB_PATH` | `!DB/DataBase.duckdb` | Путь к базе DuckDB |
| `API_ID_TG` | нет | Telegram API ID |
| `API_HASH_TG` | нет | Telegram API hash |
| `OPENAI_API_KEY` | нет | Ключ OpenAI-совместимого API |
| `OPENAI_MODEL` | `gpt-6-luna` | Модель для обработки Telegram-текстов |
| `HORIZON_HOURS` | `20` | Горизонт прогнозирования |
| Целевая переменная | `will_start_next_<HORIZON_HOURS>h` | Имя формируется автоматически из горизонта |
| `CATBOOST_TASK_TYPE` | `GPU` | Устройство CatBoost: `GPU` или `CPU` |
| `CATBOOST_DEVICES` | `0` | Номер GPU |
| `HOURLY_CYCLE_MINUTE` | `5` | Минута запуска почасового пайплайна |
| `DAILY_RETRAIN_HOUR` | `3` | Час ежедневной проверки переобучения |
| `WEEKLY_RETRAIN_DAY` | `0` | День недельного переобучения, понедельник = `0` |
| `WEEKLY_RETRAIN_HOUR` | `4` | Час недельного переобучения |
| `RISK_LOW_THRESHOLD` | `0.3` | Верхняя граница уровня `low` |
| `RISK_MEDIUM_THRESHOLD` | `0.6` | Верхняя граница уровня `medium` |
| `WEATHER_CACHE_EXPIRE_SECONDS` | `900` | Время жизни кэша погоды |

Не сохранять в репозиторий ключи, Telegram-сессии и файлы базы данных.

## Запуск и жизненный цикл

При запуске backend:

1. создаёт необходимые таблицы DuckDB;
2. собирает исторические признаки, если таблица `actual` пуста;
3. обучает начальную модель, если отсутствуют файл модели или порога;
4. догружает свежие данные;
5. запускает планировщик задач.

| Задача | Расписание по Москве | Назначение |
|---|---|---|
| `hourly_cycle` | каждый час в минуту `05` | обновление признаков, оценка прогнозов и создание новых |
| `daily_retrain_check` | ежедневно в `03:00` | проверка качества и условное переобучение |
| `weekly_retrain` | понедельник в `04:00` | принудительное переобучение |

## Ручные операции

Выполнять из корня проекта.

### Почасовой цикл

```powershell
python -m backend.orchestrator.hourly_cycle --force
```

### Переобучение

```powershell
python -m backend.orchestrator.retrain --force
```

Без `--force` переобучение выполняется по настроенным проверкам качества и расписанию.

### Догрузка недавних данных

```powershell
python -m backend.orchestrator.append_recent
```

Для тестирования и восстановления можно использовать административные методы:

- `POST /admin/trigger-hourly`;
- `POST /admin/trigger-retrain?force=true`;
- `POST /admin/trigger-append-recent`;
- `GET /admin/scheduler/jobs`.

Перед публикацией API в интернет административные методы нужно закрыть авторизацией или убрать.

## Pipeline прогнозирования

Целевая переменная формируется автоматически: `will_start_next_<HORIZON_HOURS>h`.

Она принимает значение `1`, если в регионе считается начавшейся угроза после периода не менее трех часов без прежних событий. Целевая переменная строится на основе данных Telegram.

Признаки формируются из:

- погодных данных Open-Meteo;
- данных об тревогах за разные временные интервалы;
- географии и соседних регионов;
- лунной фазы и освещенности;
- календарных признаков;
- экспоненциальных весов по времени.

Постоянные данные находятся в `backend/!stabledata/`:

- справочники регионов;
- соседние регионы и географические данные;
- файл эфемерид `de421.bsp`;
- кэш погоды;
- Telegram-сессия;
- журналы и промежуточные данные.

Docker Compose монтирует `backend/!stabledata/` внутрь контейнера как `/app/backend/!stabledata`, поэтому данные сохраняются при пересборке образа.

### Модель

- файл модели: `backend/model/air_prediction_will_start_next_<HORIZON_HOURS>h.cbm`;
- порог классификации: `backend/model/threshold_will_start_next_<HORIZON_HOURS>h.json`.

При переобучении эти файлы должны оставаться синхронизированными.
При изменении `HORIZON_HOURS` backend добавляет соответствующий столбец таргета,
заполняет готовые исторические метки из `alert` и обучает отдельную модель.

Из обучения исключены четыре приграничных региона:

- Белгородская область;
- Краснодарский край;
- Ростовская область;
- Воронежская область.

Признаки для них всё равно могут рассчитываться и попадать в результаты API.

## База данных DuckDB

Основной файл базы: `!DB/DataBase.duckdb`.

### Таблица `actual`

Содержит обучающую выборку и актуальные признаки.

Первичный ключ:

```text
(region, date, hour)
```

Основные поля:

| Поле | Тип | Назначение |
|---|---|---|
| `region` | `VARCHAR` | Название региона |
| `date` | `DATE` | Дата по Москве |
| `hour` | `BIGINT` | Час от `0` до `23` |
| `alert` | `INT8` | Факт опасности |
| `will_start_next_<HORIZON_HOURS>h` | `INT8` | Целевая переменная для настроенного горизонта |
| `exp_time_weight` | `DOUBLE` | Экспоненциальный вес строки |

Дополнительные признаки добавляются pipeline динамически.

### Таблица `predictions`

Хранит прогнозы для тепловой карты.

Первичный ключ:

```text
(region, forecast_date, forecast_hour, model_version)
```

Вероятность находится в диапазоне от `0` до `1` и обозначает вероятность начала опасности в следующие `HORIZON_HOURS` часов.

### Таблица `metrics_log`

Хранит метрики качества:

- precision;
- recall;
- PR-AUC;
- пороги модели.

### Таблица `retrain_log`

Хранит историю переобучения: причину запуска, статус, версию модели и тестовые метрики.

## REST API

Базовый префикс: `/api/v1`.

### Получить последние прогнозы

```http
GET /api/v1/predictions
```

Если дата и час не указаны, используется самый свежий доступный прогноз.

### Прогноз за конкретное время

```http
GET /api/v1/predictions?forecast_date=2026-11-26&forecast_hour=12
```

### Прогноз по одному региону

```http
GET /api/v1/predictions?forecast_date=2026-11-26&forecast_hour=12&region=Курская%20область
```

Параметры запроса:

| Параметр | Тип | Назначение |
|---|---|---|
| `forecast_date` | `YYYY-MM-DD` | Дата прогнозирования |
| `forecast_hour` | `0`–`23` | Час прогнозирования |
| `region` | строка | Точное название региона |
| `model_version` | строка | Конкретная версия модели |

Пример ответа:

```json
{
  "model_version": "20261126_120500",
  "forecast_for": "2026-11-26T12:00:00+03:00",
  "predictions": [
    {
      "region": "Курская область",
      "probability": 0.847,
      "risk_level": "high"
    }
  ]
}
```

Уровни риска:

- `low` — вероятность ниже `0.3`;
- `medium` — вероятность от `0.3` до `0.6` без верхней границы;
- `high` — вероятность от `0.6`.

Другие методы:

| Метод | Назначение |
|---|---|
| `GET /` | Информация о сервисе |
| `GET /api/v1/health` | Состояние базы и последнего прогноза |
| `GET /api/v1/metrics?window_days=7` | Метрики за окно в днях |
| `GET /api/v1/retrain/status` | История и статус переобучения |
| `GET /api/v1/regions` | Список регионов в базе |
| `GET /docs` | Swagger UI |
| `GET /redoc` | ReDoc |

## Docker-развертывание

Compose-задача включает два сервиса:

- `drone-api` — backend на порту `8000`;
- `drone-frontend` — сайт на порту `3000` по умолчанию.

Постоянные каталоги:

| Путь на хосте | Путь в контейнере |
|---|---|
| `!DB/` | `/app/!DB` |
| `backend/model/` | `/app/backend/model` |
| `backend/!stabledata/` | `/app/backend/!stabledata` |

Сборка и запуск:

```powershell
docker compose -f deploy/docker-compose.yml up -d --build
```

Проверка конфигурации:

```powershell
docker compose -f deploy/docker-compose.yml config --quiet
```

Просмотр логов:

```powershell
docker compose -f deploy/docker-compose.yml logs -f drone-api
```

Изменение порта фронтенда:

```powershell
$env:FRONTEND_PORT="8080"
docker compose -f deploy/docker-compose.yml up -d
```

## Инициализация базы

Инициализация выполняется автоматически при запуске backend. Для ручного запуска:

```powershell
python -m backend.db.migrations
```

## Заглушка хостинга сайта на VPS

> Раздел для будущего публикационного окружения. Конфигурация домена, SSL-сертификата и публичных DNS-записей настраивается отдельно.

Планируемая схема:

```text
Пользователь
    |
    | HTTPS
    v
Nginx на VPS
    |-- /           -> frontend-контейнер
    `-- /api/v1/*   -> drone-api:8000
```

Текущий репозиторий содержит шаблоны `deploy/nginx.conf` и `deploy/drone-prediction.service`. Перед публикацией нужно заполнить доменное имя, получить сертификат HTTPS и добавить ограничение административных endpoints.

Минимальная проверка после установки на сервере:

```bash
curl -I https://example-domain.invalid/
curl https://example-domain.invalid/api/v1/health
docker compose -f deploy/docker-compose.yml ps
```

Вместо `example-domain.invalid` следует использовать реальный домен сервиса.

## Мониторинг и устранение проблем

### Проверка health endpoint

```powershell
curl http://localhost:8000/api/v1/health
```

Endpoint сообщает состояние базы, наличие последнего прогнозирования и версию модели.

### Предупреждение Compose о `version`

Атрибут `version` в `deploy/docker-compose.yml` не нужен для Docker Compose v2 и должен быть удалён.

### CatBoost не использует GPU

Проверьте драйверы NVIDIA и задайте `CATBOOST_TASK_TYPE=CPU` на CPU-хосте.

### API не возвращает прогнозы

Проверьте:

1. `/api/v1/health`;
2. таблицу `predictions`;
3. наличие файла модели и порога;
4. логи почасового цикла.

### Нет данных Telegram или погоды

Проверьте API-ключи, сетевой доступ, файлы в `backend/!stabledata/` и содержимое кэша погоды.

### Ошибка блокировки DuckDB

Запись в DuckDB должна выполняться в scheduler-пайплайне одним процессом. В REST API следует использовать чтение без записи.

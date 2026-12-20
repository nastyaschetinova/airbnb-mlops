# Airbnb MLOps

Курсовой проект ML/DLOps: предсказание цены за ночь для объявлений Inside Airbnb (Лондон).

## Задача

Регрессия: по характеристикам объявления предсказать цену за ночь

Признаки:
- числовые: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`;
- категориальные: `neighbourhood_cleansed`, `property_type`, `room_type`.

## Данные

Подготовленный CSV лежит в Yandex Object Storage: бакет `mlops26-course-bucket`, ключ `prepared/listings.csv`.
Данные читаются напрямую из S3 через boto3, скачивать вручную ничего не нужно.

Файл содержит три снимка Inside Airbnb London. Разбиение — по времени, по колонке `snapshot_date`:

| Снимок | Часть | Назначение |
| --- | --- | --- |
| 2026-03-21 | train | обучение |
| 2026-06-19 | validation | выбор модели и гиперпараметров |
| 2026-09-17 | test | финальная оценка |


## Модель

`sklearn.Pipeline`:
1. `ColumnTransformer`: медианное заполнение пропусков в числовых признаках; OneHotEncoder для категорий (редкие `property_type` < 20 объявлений объединяются в одну категорию).
2. `TransformedTargetRegressor`: модель обучается на `log1p(price)`, предсказания возвращаются в фунтах через `expm1`.
3. `RandomForestRegressor(n_estimators=200, max_features=0.5, min_samples_leaf=1)` — лучшая по validation среди Ridge, RandomForest и HistGradientBoosting (см. `01-training.ipynb`)

## Структура проекта

```
airbnb-mlops/
├── 01-training.ipynb     # EDA, очистка, сравнение моделей, выбор по validation
├── 02_pipeline.ipynb     # sklearn Pipeline, сохранение и загрузка model.pkl
├── 03_mlflow.ipynb.      # MLflow - запись экспериментов и сравнение
├── docker/
│   ├── Dockerfile               # образ для обучения
│   ├── api.Dockerfile           # образ для API
│   ├── requirements_docker.txt  # зависимости обучения
│   └── requirements_api.txt     # зависимости API
├── src/
│   ├── __init__.py       # делает src пакетом
│   ├── data.py           # чтение CSV из S3, временное разбиение по snapshot_date
│   ├── train.py          # обучение Pipeline, метрики, сохранение model.pkl
│   └── app.py            # FastAPI: GET /health, POST /predict
│   └── predict.py        # предсказания на июнь и сентябрь
├── tests/
│   ├── __init__.py
│   ├── conftest.py           # фикстуры
│   ├── test_api.py           # тест POST /predict через FastAPI TestClient
│   └── test_artifact.py      # тест сохранения/загрузки Pipeline с совпадением предсказаний
│   ├── test_data.py          # тест чтения/подготовки данных на небольшом наборе
│   └── test_pipeline.py      # тест преобразований и количества предсказаний Pipeline
├── predictions/          # CSV с предсказаниями для Streamlit 
├── .github/workflows/tests.yml         # CI: pytest при push и pull request
├── streamlit_app.py      # streamlit приложение
├── compose.yaml          # сервисы train и api с общим volume
├── requirements.txt      # зависимости для локальной работы
├── .env.example          # шаблон переменных окружения
├── pytest.ini         
└── README.md
```

## Установка

```bash
git clone https://github.com/nastyaschetinova/airbnb-mlops.git
cd airbnb-mlops
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Настройка доступа к S3

Ключи передаются через переменные окружения и не хранятся в коде и в Git. Скопируйте шаблон и заполните ключи:

```bash
cp .env.example .env
```

## Запуск ноутбуков

Откройте ноутбуки в VS Code или Jupyter, выберите ядро `.venv` и выполните *Restart → Run All*, по порядку:

1. `01-training.ipynb` — EDA, сравнение моделей и подбор гиперпараметров (обучение на марте, выбор по июню), финальная оценка на сентябре.
2. `02_pipeline.ipynb` — лучшая модель в едином sklearn Pipeline, сохранение в `model.pkl` и загрузка без повторного обучения.

## Обучение без Docker

```bash
python -m src.train
```

Модель сохранится в model.pkl, метрики — в metrics.json

## Docker Batch, Docker API и Docker Compose

1. Запустите:
   ```bash
   docker compose up --build
   ```

- **train**: читает данные из S3, делит по снимкам, обучает Pipeline, выводит метрики на validation и test, сохраняет `model.pkl` в Docker volume `model-data` и завершается с кодом 0
- **api**: стартует только после успешного завершения train, загружает `model.pkl` из того же volume и поднимает API на порту 8000


```bash
docker compose down -v
docker compose up --build
```

### Пример запроса

Проверка, что модель загружена:

```bash
curl http://localhost:8000/health
```



## MLflow

В каждом эксперименте логируются гиперпараметры, метрики MAE / MedianAE / RMSE / R² на validation и test и обученный Pipeline, как артефакт
Эксперименты сохраняются в `mlflow.db` и `mlruns/` и не хранятся в Git


## Тесты

Тесты запускаются локально без S3-ключей, полного обучения и Docker: данные — маленькая таблица из 6 объявлений, S3-клиент подменяется mock-объектом, модель — RandomForest из 10 деревьев, API проверяется через FastAPI `TestClient`.

```bash
pip install -r requirements.txt
pytest
```

| Файл | Что проверяет |
| --- | --- |
| `tests/conftest.py` | фикстуры: таблица объявлений, обученный Pipeline, `model.pkl` во временной папке |
| `tests/test_data.py` | фильтр цены, разбиение по снимкам, чтение CSV из S3 (mock), ошибка без ключей |
| `tests/test_pipeline.py` | число предсказаний, заполнение пропусков, медианы по train, незнакомые категории, batch = одиночный вызов |
| `tests/test_artifact.py` | сохранение и загрузка Pipeline через pickle, совпадение предсказаний |
| `tests/test_api.py` | POST /predict: корректный запрос → 200, неверные данные → 422, подменная модель |


## CI: GitHub Actions

Workflow `.github/workflows/tests.yml` запускается при каждом push и pull request:
ставит Python 3.15 и зависимости из `requirements.txt`, затем выполняет `pytest`


## Streamlit: анализ предсказаний

Приложение сравнивает предсказания модели на базовой и новой выборке:
число объектов, статистики предсказанной цены, распределение предсказаний по ценовым интервалам, средняя цена по типу жилья, MAE / MedianAE, фильтр по типу жилья

1. Подготовить CSV с предсказаниями:
   ```bash
   python -m src.train
   python -m src.predict
   ```
   Файлы появятся в `predictions/`: `predictions_june.csv`, `predictions_september.csv`.
2. Запустить приложение:
   ```bash
   streamlit run app.py
   ```
   Подготовленные CSV загружаются автоматически, также можно загрузить свои файлы (обязательна колонка `prediction`)
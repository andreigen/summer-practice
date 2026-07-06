# YouTube ML Project: ETL-пайплайн и прогноз просмотров

Проект реализует учебное задание по практике: извлечение данных из CSV и YouTube API/mock, очистка и feature engineering, сохранение в SQLite и Parquet, EDA, обучение ML-моделей и REST API `/predict`.

> Важно: оригинальный Kaggle `Youtube_Data.csv` не был приложен вместе с заданием. В `raw/Youtube_Data.csv` лежит синтетический демонстрационный CSV с теми же 376 строками, 15 столбцами и распределениями категорий, чтобы проект запускался сразу. Для финальной сдачи замените этот файл на настоящий CSV с Kaggle и перезапустите ETL/ML.

## Структура

```text
youtube_ml_project/
├── raw/                  # исходный CSV и mock-статистика каналов
├── data/                 # youtube.db и features.parquet
├── src/                  # ETL, обучение модели, Flask API
├── models/               # model.joblib, scaler.joblib, features.joblib, metrics.json
├── notebooks/            # 01_eda.ipynb и 02_ml.ipynb с выводами
├── results/              # SQL-таблицы и метрики моделей
├── report/               # draft отчёта в Markdown и PDF
├── requirements.txt
└── README.md
```

## Быстрый запуск

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
python src/etl_pipeline.py --mock
python src/train_model.py
python src/api.py
```

Проверка сервиса:

```bash
curl http://127.0.0.1:5000/health
```

Пример прогноза:

```bash
curl -X POST http://127.0.0.1:5000/predict   -H "Content-Type: application/json"   -d '{
    "title": "Official Gameplay Trailer and First Look",
    "duration_sec": 180,
    "tags": "gaming,trailer,update",
    "category": "Gaming",
    "publish_hour": 18,
    "publish_dayofweek": 1,
    "subscriber_count": 1000000,
    "channel_video_count": 500,
    "channel_total_views": 200000000
  }'
```

## ETL

`src/etl_pipeline.py` выполняет полный цикл:

1. читает `raw/Youtube_Data.csv`;
2. получает статистику каналов из YouTube API или `raw/channel_stats_mock.csv`;
3. удаляет константные столбцы `definition`, `caption`, `favorite_count`;
4. парсит `published_at` и `duration`;
5. объединяет данные через LEFT JOIN по `channel_id`;
6. создаёт признаки: `duration_sec`, `log_duration`, `title_length`, `title_word_count`, `title_upper_ratio`, `has_tags`, `tag_count`, `publish_hour`, `publish_dayofweek`, `engagement_rate`, `comment_rate`, `log_subscribers`, `log_channel_videos`, `log_channel_total_views`;
7. сохраняет `data/youtube.db` и `data/features.parquet`;
8. выполняет 3 обязательных SQL-запроса и сохраняет результаты в `results/`.

Запуск с реальным YouTube API:

```bash
export YOUTUBE_API_KEY="ваш_ключ"
python src/etl_pipeline.py
```

Запуск без API-ключа:

```bash
python src/etl_pipeline.py --mock
```

## ML-постановка и контроль data leakage

Задача решается как регрессия: предсказывается `log1p(view_count)`. Это устойчивее для тяжёлого хвоста просмотров. Признаки `like_count`, `comment_count`, `engagement_rate`, `comment_rate`, `like_to_comment` не используются в модели, потому что при прогнозе до публикации они недоступны и приводят к data leakage.

`src/train_model.py` обучает Ridge, RandomForest, GradientBoosting и RandomForest с GridSearchCV. Метрики сохраняются в `results/model_metrics.csv`, лучшая модель — в `models/model.joblib`.

## EDA и отчёт

- `notebooks/01_eda.ipynb`: распределения, корреляции, вовлечённость, теги, письменные выводы.
- `notebooks/02_ml.ipynb`: постановка задачи, признаки без утечки, кросс-валидация, метрики, Predicted vs Actual, feature importance.
- `report/report.md` и `report/report.pdf`: черновик отчёта по структуре задания.

## Позиционирование в трендах ИИ

Проект относится к предиктивной аналитике контента. Классический табличный подход прозрачен, быстро запускается и хорошо подходит для учебной демонстрации ETL+ML. Ограничение — отсутствие мультимодальных признаков: обложек, аудио, текста описания и поведения аудитории. Современные альтернативы используют эмбеддинги заголовков и обложек (BERT/CLIP), глубокие рекомендательные системы и LLM для оценки привлекательности контента.

## Вопросы для защиты: краткие ответы

1. Константные признаки имеют нулевую дисперсию и не дают модели информации; их удаляют для чистоты пайплайна.
2. `like_count` нельзя использовать для прогноза до публикации: это будущая информация относительно момента прогноза.
3. `log(view_count)` снижает влияние выбросов и делает распределение ближе к нормальному.
4. LEFT JOIN сохраняет все видео; INNER JOIN потерял бы строки каналов, по которым API не вернул данные.
5. R2 показывает долю объяснённой дисперсии; на маленьком датасете умеренный R2 может быть нормальным.
6. 376 строк — мало, поэтому нужна кросс-валидация и осторожная интерпретация метрик.
7. API-признаки задают базовый масштаб канала и часто попадают в важные признаки.
8. Тренд ИИ — переход от табличных признаков к мультимодальным эмбеддингам и рекомендательным системам.

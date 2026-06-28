import logging
import time
import requests
import pandas as pd


log = logging.getLogger(__name__)


def load_csv(path: str = "raw/Youtube_Data.csv") -> pd.DataFrame:
    """
    Загружает исходный CSV-файл.
    """
    df = pd.read_csv(path, on_bad_lines="skip", engine="python")

    log.info("CSV загружен: %s строк, %s столбцов", df.shape[0], df.shape[1])
    log.info("Столбцы CSV: %s", list(df.columns))

    return df


def fetch_channel_stats(channel_ids: list[str], api_key: str) -> pd.DataFrame:
    """
    Получает статистику каналов через YouTube Data API v3.

    Возвращает:
    - channel_id
    - subscriber_count
    - channel_total_views
    - channel_video_count
    """
    base_url = "https://www.googleapis.com/youtube/v3/channels"

    params = {
        "part": "statistics",
        "id": ",".join(channel_ids),
        "key": api_key,
        "maxResults": 50,
    }

    for attempt in range(3):
        try:
            response = requests.get(base_url, params=params, timeout=10)
            response.raise_for_status()
            items = response.json().get("items", [])
            break
        except requests.exceptions.Timeout:
            log.warning("Timeout при запросе API. Попытка %s из 3", attempt + 1)
            time.sleep(5)
        except requests.exceptions.HTTPError as error:
            log.error("HTTP-ошибка YouTube API: %s", error)
            raise
    else:
        raise RuntimeError("Не удалось получить данные из YouTube API после 3 попыток")

    records = []

    for item in items:
        stats = item.get("statistics", {})

        records.append(
            {
                "channel_id": item["id"],
                "subscriber_count": int(stats.get("subscriberCount", 0)),
                "channel_total_views": int(stats.get("viewCount", 0)),
                "channel_video_count": int(stats.get("videoCount", 0)),
            }
        )

    df = pd.DataFrame(records)

    log.info("API: получена статистика для %s каналов", len(df))

    return df


def fetch_channel_stats_mock(channel_ids: list[str]) -> pd.DataFrame:
    """
    Mock-заглушка на случай, если API-ключа нет.

    Для финальной защиты лучше использовать настоящий API.
    Но mock позволяет разрабатывать и проверять пайплайн без ключа.
    """
    records = []

    for i, channel_id in enumerate(channel_ids):
        records.append(
            {
                "channel_id": channel_id,
                "subscriber_count": 100_000 + i * 500_000,
                "channel_total_views": 10_000_000 + i * 50_000_000,
                "channel_video_count": 100 + i * 50,
            }
        )

    df = pd.DataFrame(records)

    log.warning("Используется mock-статистика каналов, а не реальный YouTube API")
    log.info("Mock API: создана статистика для %s каналов", len(df))

    return df
import logging
import re

import numpy as np
import pandas as pd


log = logging.getLogger(__name__)


CATEGORY_MAP = {
    1: "Film & Entertainment",
    2: "Other",
    10: "Music",
    20: "Gaming",
    24: "Other",
}


CONSTANT_COLS = ["definition", "caption", "favorite_count"]


def iso_duration_to_seconds(value) -> float:
    """
    Превращает ISO 8601 duration в секунды.

    Пример:
    PT4M49S -> 289 секунд
    PT1H2M3S -> 3723 секунды
    """
    if pd.isna(value):
        return np.nan

    value = str(value)

    hours = int(match.group(1)) if (match := re.search(r"(\d+)H", value)) else 0
    minutes = int(match.group(1)) if (match := re.search(r"(\d+)M", value)) else 0
    seconds = int(match.group(1)) if (match := re.search(r"(\d+)S", value)) else 0

    return hours * 3600 + minutes * 60 + seconds


def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Удаляет константные столбцы и исправляет типы.
    """
    df = df.copy()

    existing_constant_cols = [col for col in CONSTANT_COLS if col in df.columns]
    df = df.drop(columns=existing_constant_cols)

    log.info("Удалены константные столбцы: %s", existing_constant_cols)

    for col in ["view_count", "like_count", "comment_count", "category_id"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")

    df["duration_sec"] = df["duration"].apply(iso_duration_to_seconds)

    df["category"] = df["category_id"].map(CATEGORY_MAP).fillna("Other")

    df["title"] = df["title"].fillna("")
    df["description"] = df["description"].fillna("")

    log.info("Типы исправлены. Форма данных: %s", df.shape)

    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Обрабатывает пропуски.
    """
    df = df.copy()
    n_before = len(df)

    # Без целевой переменной view_count модель обучить невозможно.
    df = df.dropna(subset=["view_count"])

    # Если нет даты или длительности, такие строки лучше удалить.
    df = df.dropna(subset=["published_at", "duration_sec"])

    log.info("Пропусков в tags: %s", df["tags"].isna().sum())
    log.info("Удалено строк после обработки пропусков: %s", n_before - len(df))

    return df


def merge_channel_stats(
    videos_df: pd.DataFrame,
    channel_stats_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Объединяет основной датасет с данными каналов.
    Используем LEFT JOIN, чтобы не потерять видео.
    """
    n_before = len(videos_df)

    df = videos_df.merge(channel_stats_df, on="channel_id", how="left")

    for col in ["subscriber_count", "channel_total_views", "channel_video_count"]:
        df[col] = df[col].fillna(0).astype(int)

    assert len(df) == n_before, "После LEFT JOIN изменилось число строк"

    log.info("Merge выполнен. Было строк: %s, стало строк: %s", n_before, len(df))

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Создаёт признаки для EDA и ML.
    """
    df = df.copy()

    safe_views = df["view_count"].replace(0, np.nan)

    # Эти признаки полезны для EDA, но в основной ML-модели их лучше не использовать,
    # если задача — предсказывать просмотры до публикации.
    df["engagement_rate"] = df["like_count"] / safe_views
    df["comment_rate"] = df["comment_count"] / safe_views
    df["like_to_comment"] = df["like_count"] / (df["comment_count"] + 1)

    # Признаки заголовка
    df["title_length"] = df["title"].str.len()
    df["title_word_count"] = df["title"].str.split().str.len()
    df["title_upper_ratio"] = df["title"].apply(
        lambda text: sum(1 for char in text if char.isupper()) / max(len(text), 1)
    )

    # Признаки тегов
    df["has_tags"] = df["tags"].notna().astype(int)
    df["tag_count"] = df["tags"].fillna("").apply(
        lambda text: 0 if text == "" else len(text.split(","))
    )

    # Временные признаки
    df["publish_hour"] = df["published_at"].dt.hour
    df["publish_dayofweek"] = df["published_at"].dt.dayofweek

    # Длительность
    df["log_duration"] = np.log1p(df["duration_sec"])

    # Признаки канала из второго источника
    df["log_subscribers"] = np.log1p(df["subscriber_count"])
    df["log_channel_total_views"] = np.log1p(df["channel_total_views"])
    df["log_channel_videos"] = np.log1p(df["channel_video_count"])

    log.info("Feature engineering завершён. Форма данных: %s", df.shape)

    return df
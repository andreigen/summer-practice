"""Transform stage: cleaning, typing, merge and feature engineering."""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CATEGORY_MAP = {
    1: "Film & Entertainment",
    2: "Other",  # Autos & Vehicles: only one row in the assignment dataset
    10: "Music",
    20: "Gaming",
    24: "Other",  # Entertainment: only one row in the assignment dataset
}
CONSTANT_COLS = ["definition", "caption", "favorite_count"]


def iso8601_duration_to_seconds(value: object) -> float | None:
    """Convert YouTube ISO-8601 duration such as PT4M49S to seconds."""
    if pd.isna(value):
        return None
    text = str(value)
    hours = int(m.group(1)) if (m := re.search(r"(\d+)H", text)) else 0
    minutes = int(m.group(1)) if (m := re.search(r"(\d+)M", text)) else 0
    seconds = int(m.group(1)) if (m := re.search(r"(\d+)S", text)) else 0
    return hours * 3600 + minutes * 60 + seconds


def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove constants, fix numeric/date types, parse duration and map category.
    """
    df = df.copy()
    existing_constants = [c for c in CONSTANT_COLS if c in df.columns]
    df = df.drop(columns=existing_constants)
    log.info("Removed constant columns: %s", existing_constants)

    for col in ["category_id", "view_count", "like_count", "comment_count"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    df["duration_sec"] = df["duration"].apply(iso8601_duration_to_seconds)
    df["category"] = df["category_id"].map(CATEGORY_MAP).fillna("Other")

    log.info("Types fixed. Shape: %s", df.shape)
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Check missing values and handle them explicitly."""
    df = df.copy()
    n_before = len(df)
    key_cols = [c for c in ["view_count", "like_count", "comment_count", "duration_sec", "published_at"] if c in df]
    nulls = df[key_cols].isna().sum()
    if nulls.any():
        log.warning("Missing values in key columns: %s", nulls[nulls > 0].to_dict())
    df = df.dropna(subset=["view_count", "duration_sec", "published_at"])
    log.info("Missing tags: %s (%.1f%%)", df["tags"].isna().sum(), df["tags"].isna().mean() * 100)
    log.info("Rows removed: %s", n_before - len(df))
    return df


def merge_channel_stats(videos: pd.DataFrame, channel_stats: pd.DataFrame) -> pd.DataFrame:
    """LEFT JOIN videos with channel-level statistics."""
    n_before = len(videos)
    df = videos.merge(channel_stats, on="channel_id", how="left")
    missing = df["subscriber_count"].isna().sum() if "subscriber_count" in df else len(df)
    if missing > 0:
        log.warning("%s videos have no channel data; filling channel stats with zeros", missing)
    for col in ["subscriber_count", "channel_total_views", "channel_video_count"]:
        if col not in df:
            df[col] = 0
        df[col] = df[col].fillna(0).astype(int)
    assert len(df) == n_before, "LEFT JOIN changed row count"
    log.info("Merge done: %s rows", len(df))
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create ML features from video metadata and channel statistics."""
    df = df.copy()
    safe_views = df["view_count"].replace(0, np.nan)
    df["engagement_rate"] = df["like_count"] / safe_views
    df["comment_rate"] = df["comment_count"] / safe_views
    df["like_to_comment"] = df["like_count"] / (df["comment_count"] + 1)

    df["title"] = df["title"].fillna("")
    df["title_length"] = df["title"].str.len()
    df["title_word_count"] = df["title"].str.split().str.len().fillna(0)
    df["title_upper_ratio"] = df["title"].apply(
        lambda t: sum(1 for c in str(t) if c.isupper()) / max(len(str(t)), 1)
    )

    df["has_tags"] = df["tags"].notna().astype(int)
    df["tag_count"] = df["tags"].str.split(",").str.len().fillna(0).astype(int)

    df["publish_hour"] = df["published_at"].dt.hour
    df["publish_dayofweek"] = df["published_at"].dt.dayofweek
    df["log_duration"] = np.log1p(df["duration_sec"].fillna(0))

    df["log_subscribers"] = np.log1p(df["subscriber_count"].fillna(0))
    df["log_channel_videos"] = np.log1p(df["channel_video_count"].fillna(0))
    df["log_channel_total_views"] = np.log1p(df["channel_total_views"].fillna(0))

    log.info("Feature engineering done. Shape: %s", df.shape)
    return df

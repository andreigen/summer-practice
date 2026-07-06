"""Extract stage: CSV + YouTube Data API v3 (or local mock)."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def load_csv(path: str = "raw/Youtube_Data.csv") -> pd.DataFrame:
    """
    Load the raw CSV dataset.

    The raw file is treated as immutable input. on_bad_lines='skip' and
    engine='python' make the loader robust to malformed quoted text fields.
    """
    df = pd.read_csv(path, on_bad_lines="skip", engine="python")
    log.info("CSV loaded: %s rows, %s columns", df.shape[0], df.shape[1])
    log.info("Columns: %s", list(df.columns))
    return df


def fetch_channel_stats(channel_ids: Iterable[str], api_key: str) -> pd.DataFrame:
    """
    Request channel statistics from YouTube Data API v3.

    Returns: channel_id, subscriber_count, channel_total_views, channel_video_count.
    YouTube allows up to 50 channel IDs per request, so the assignment dataset
    can be fetched in a single request.
    """
    base_url = "https://www.googleapis.com/youtube/v3/channels"
    ids_joined = ",".join(sorted(set(channel_ids)))
    params = {
        "part": "statistics",
        "id": ids_joined,
        "key": api_key,
        "maxResults": 50,
    }

    last_error = None
    items = []
    for attempt in range(3):
        try:
            response = requests.get(base_url, params=params, timeout=10)
            response.raise_for_status()
            items = response.json().get("items", [])
            break
        except requests.exceptions.Timeout as exc:
            last_error = exc
            log.warning("Attempt %s: timeout, waiting 5 sec...", attempt + 1)
            time.sleep(5)
        except requests.exceptions.HTTPError as exc:
            log.error("HTTP error: %s", exc)
            raise
    else:
        raise RuntimeError(f"YouTube API did not respond after 3 attempts: {last_error}")

    records = []
    for item in items:
        stats = item.get("statistics", {})
        records.append({
            "channel_id": item["id"],
            # hiddenSubscriberCount=True means subscriberCount can be absent.
            "subscriber_count": int(stats.get("subscriberCount", 0)),
            "channel_total_views": int(stats.get("viewCount", 0)),
            "channel_video_count": int(stats.get("videoCount", 0)),
        })
    df = pd.DataFrame(records)
    log.info("API: received statistics for %s channels", len(df))
    return df


def fetch_channel_stats_mock(
    channel_ids: Iterable[str] | None = None,
    path: str = "raw/channel_stats_mock.csv",
) -> pd.DataFrame:
    """
    Deterministic local fallback for development and protection defence demo.

    If raw/channel_stats_mock.csv exists, the function reads it. Otherwise it
    builds deterministic pseudo-statistics for the channel IDs from the CSV.
    """
    mock_path = Path(path)
    if mock_path.exists():
        df = pd.read_csv(mock_path)
        if channel_ids is not None:
            ids = set(channel_ids)
            df = df[df["channel_id"].isin(ids)].copy()
        log.info("Mock channel stats loaded: %s channels", len(df))
        return df[["channel_id", "subscriber_count", "channel_total_views", "channel_video_count"]]

    ids = sorted(set(channel_ids or []))
    records = []
    for i, cid in enumerate(ids):
        seed = sum(ord(c) for c in cid)
        subscribers = 100_000 + (seed * 7919) % 50_000_000
        video_count = 50 + (seed * 173) % 10_000
        total_views = subscribers * (20 + (seed % 120))
        records.append({
            "channel_id": cid,
            "subscriber_count": int(subscribers),
            "channel_total_views": int(total_views),
            "channel_video_count": int(video_count),
        })
    df = pd.DataFrame(records)
    log.info("Generated mock channel stats: %s channels", len(df))
    return df

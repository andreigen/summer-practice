"""One-command ETL pipeline.

Run from project root:
    python src/etl_pipeline.py --mock
or with the real YouTube API:
    YOUTUBE_API_KEY=... python src/etl_pipeline.py
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from extract import fetch_channel_stats, fetch_channel_stats_mock, load_csv
from load import run_sql_reports, save_to_parquet, save_to_sqlite
from transform import engineer_features, fix_types, handle_missing, merge_channel_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def main(output: str = "data/features.parquet", use_mock: bool = False) -> None:
    print("=== YouTube ETL Pipeline ===")
    Path("data").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    print("\n[1/5] Extract: CSV...")
    videos = load_csv("raw/Youtube_Data.csv")

    print("\n[2/5] Extract: YouTube API / mock...")
    channel_ids = videos["channel_id"].dropna().unique().tolist()
    api_key = os.environ.get("YOUTUBE_API_KEY", "")
    if use_mock or not api_key:
        print("  Using mock channel statistics (no API key or --mock was passed)")
        channel_stats = fetch_channel_stats_mock(channel_ids)
    else:
        channel_stats = fetch_channel_stats(channel_ids, api_key)

    print("\n[3/5] Transform: types, constants, missing values, merge...")
    videos = fix_types(videos)
    videos = handle_missing(videos)
    videos = merge_channel_stats(videos, channel_stats)

    print("\n[4/5] Transform: feature engineering...")
    videos = engineer_features(videos)

    print("\n[5/5] Load: SQLite, Parquet and SQL reports...")
    save_to_sqlite(videos, channel_stats, "data/youtube.db")
    save_to_parquet(videos, output)
    run_sql_reports("data/youtube.db", "results")

    print(f"\nDone: {len(videos)} rows, {videos.shape[1]} columns -> {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/features.parquet")
    parser.add_argument("--mock", action="store_true", help="Use local mock instead of YouTube API")
    args = parser.parse_args()
    main(args.output, args.mock)

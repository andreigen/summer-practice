"""Load stage: SQLite, Parquet and SQL reporting."""
from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

SQL_QUERIES = {
    "01_category_engagement": """
        SELECT
            category,
            COUNT(*) AS video_count,
            ROUND(AVG(view_count)) AS avg_views,
            ROUND(AVG(engagement_rate), 4) AS avg_engagement_rate,
            ROUND(AVG(CAST(duration_sec AS FLOAT) / 60), 1) AS avg_duration_min
        FROM ml_features
        GROUP BY category
        ORDER BY avg_views DESC;
    """,
    "02_tags_vs_no_tags": """
        SELECT
            has_tags,
            COUNT(*) AS video_count,
            ROUND(AVG(view_count)) AS avg_views,
            ROUND(AVG(like_count)) AS avg_likes
        FROM ml_features
        GROUP BY has_tags;
    """,
    "03_ml_feature_sample": """
        SELECT
            video_id, view_count, like_count, comment_count,
            duration_sec, engagement_rate, comment_rate,
            title_length, title_word_count, has_tags, tag_count,
            publish_hour, category,
            subscriber_count, channel_video_count
        FROM ml_features
        WHERE view_count > 0
          AND duration_sec > 0
          AND engagement_rate IS NOT NULL
        LIMIT 20;
    """,
}


def save_to_sqlite(videos_df: pd.DataFrame, channel_df: pd.DataFrame, db_path: str = "data/youtube.db") -> None:
    """Save enriched videos and channel statistics to SQLite."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        videos_df.to_sql("ml_features", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_cat ON ml_features(category)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chan ON ml_features(channel_id)")
        channel_df.to_sql("channel_stats", conn, if_exists="replace", index=False)
        conn.commit()
    finally:
        conn.close()
    log.info("SQLite saved: %s", db_path)
    log.info("  ml_features: %s rows", len(videos_df))
    log.info("  channel_stats: %s rows", len(channel_df))


def save_to_parquet(df: pd.DataFrame, path: str = "data/features.parquet") -> None:
    """Save final feature dataset to Parquet."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="snappy", index=False)
    size_kb = os.path.getsize(path) / 1024
    log.info("Parquet: %s rows -> %s (%.1f KB)", len(df), path, size_kb)


def run_sql_reports(db_path: str = "data/youtube.db", output_dir: str = "results") -> dict[str, pd.DataFrame]:
    """Run required SQL queries and save their results as CSV files."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    outputs = {}
    try:
        for name, query in SQL_QUERIES.items():
            result = pd.read_sql_query(query, conn)
            result.to_csv(Path(output_dir) / f"{name}.csv", index=False)
            outputs[name] = result
            log.info("SQL report saved: %s rows -> %s", len(result), name)
    finally:
        conn.close()
    return outputs

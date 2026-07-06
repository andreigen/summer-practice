"""Flask REST API for view prediction.

Run from project root:
    python src/api.py

Example:
    curl -X POST http://127.0.0.1:5000/predict \
      -H "Content-Type: application/json" \
      -d '{"title":"Official gameplay trailer","duration_sec":180,"tags":"game,trailer","category":"Gaming","subscriber_count":1000000}'
"""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

model = joblib.load(MODEL_DIR / "model.joblib")
scaler = joblib.load(MODEL_DIR / "scaler.joblib")
features = joblib.load(MODEL_DIR / "features.joblib")
metadata = joblib.load(MODEL_DIR / "metadata.joblib") if (MODEL_DIR / "metadata.joblib").exists() else {"uses_scaler": False}


def build_row(data: dict) -> pd.DataFrame:
    title = str(data.get("title", ""))
    tags = str(data.get("tags", "") or "")
    duration_sec = float(data.get("duration_sec", 0) or 0)
    category = str(data.get("category", "Gaming"))

    row = {f: 0.0 for f in features}
    row.update({
        "duration_sec": duration_sec,
        "log_duration": np.log1p(duration_sec),
        "title_length": len(title),
        "title_word_count": len(title.split()),
        "title_upper_ratio": sum(c.isupper() for c in title) / max(len(title), 1),
        "has_tags": 1 if tags else 0,
        "tag_count": len([t for t in tags.split(",") if t.strip()]) if tags else 0,
        "publish_hour": int(data.get("publish_hour", 18) or 18),
        "publish_dayofweek": int(data.get("publish_dayofweek", 1) or 1),
        "log_subscribers": np.log1p(float(data.get("subscriber_count", 0) or 0)),
        "log_channel_videos": np.log1p(float(data.get("channel_video_count", 0) or 0)),
        "log_channel_total_views": np.log1p(float(data.get("channel_total_views", 0) or 0)),
    })
    cat_col = f"category_{category}"
    if cat_col in row:
        row[cat_col] = 1.0
    return pd.DataFrame([row])[features].fillna(0)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": metadata.get("best_model", "unknown")})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True, silent=True) or {}
    X = build_row(data)
    X_pred = scaler.transform(X) if metadata.get("uses_scaler", False) else X
    log_pred = float(model.predict(X_pred)[0])
    predicted_views = max(0, int(np.expm1(log_pred)))
    return jsonify({
        "predicted_views": predicted_views,
        "log_views": round(log_pred, 4),
        "model": metadata.get("best_model", "unknown"),
        "features_used": len(features),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)

from __future__ import annotations

import threading
from pathlib import Path
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Response

from app.core.session_store import get_session
from app.core.config import BACKEND_DIR
from app.kafka.producer import send_to_kafka
from app.kafka.consumer import run_consumer

router = APIRouter(prefix="/kafka", tags=["Kafka"])

# Simple in-process background consumer thread (dev-friendly)
_consumer_thread: threading.Thread | None = None
_consumer_lock = threading.Lock()


def _start_consumer_thread():
    global _consumer_thread
    with _consumer_lock:
        if _consumer_thread is not None and _consumer_thread.is_alive():
            return False
        _consumer_thread = threading.Thread(target=run_consumer, daemon=True)
        _consumer_thread.start()
        return True


@router.post("/consume/start")
def start_consumer():
    started = _start_consumer_thread()
    return {"message": "Consumer started" if started else "Consumer already running"}


# Backwards-compatible alias (older frontend used /kafka/consume)
@router.post("/consume")
def consume():
    started = _start_consumer_thread()
    return {"message": "Consumer started" if started else "Consumer already running"}


@router.post("/produce/{session_id}")
def produce(session_id: str):
    """
    Produce data to Kafka.
    Preference order:
      1) df_final (if exists)
      2) df_current (last processed scope)
      3) df_raw (uploaded dataset)
    """
    session = get_session(session_id)
    df = session.get("df_final") or session.get("df_current") or session.get("df_raw")
    if df is None:
        raise HTTPException(status_code=400, detail="No dataset found for this session")
    try:
        send_to_kafka(df)
        return {"message": "Data sent to Kafka", "rows": int(df.shape[0])}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Kafka produce failed: {e}")


# Compatibility endpoint: POST /kafka  with {"dataset_id": "..."}
@router.post("")
def produce_body(payload: dict):
    session_id = payload.get("dataset_id") or payload.get("session_id")
    if not session_id:
        raise HTTPException(status_code=400, detail="dataset_id is required")
    return produce(str(session_id))


# Use a stable absolute path so listing works even if the server CWD changes.
BATCH_DIR = BACKEND_DIR / "consumed_batches"
BATCH_PATTERN = re.compile(r"^batch_\d+\.csv$")


@router.get("/batches")
def list_batches(response: Response):
    """
    List batch CSVs created by the Kafka consumer (consumer.py writes into ./consumed_batches).
    """
    # Browsers sometimes cache GET responses; this endpoint is for polling.
    response.headers["Cache-Control"] = "no-store"
    if not BATCH_DIR.exists():
        return {"batches": [], "count": 0, "last_updated": datetime.now(timezone.utc).isoformat()}

    files = [p.name for p in BATCH_DIR.glob("batch_*.csv") if p.is_file()]
    # sort numerically by batch index if possible
    def _key(name: str):
        m = re.search(r"batch_(\d+)\.csv", name)
        return int(m.group(1)) if m else 10**9

    files = sorted(files, key=_key)
    return {"batches": files, "count": len(files), "last_updated": datetime.now(timezone.utc).isoformat()}


@router.get("/batches/{batch_name}")
def get_batch(batch_name: str, response: Response, limit: int = Query(default=200, ge=1, le=5000)):
    """
    Return a preview of a specific batch.
    """
    if not BATCH_PATTERN.match(batch_name):
        raise HTTPException(status_code=400, detail="Invalid batch filename")

    batch_path = BATCH_DIR / batch_name
    if not batch_path.exists():
        raise HTTPException(status_code=404, detail="Batch not found")

    try:
        df = pd.read_csv(batch_path)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to read batch CSV: {e}")

    # Browsers sometimes cache GET responses; this endpoint is for polling.
    response.headers["Cache-Control"] = "no-store"

    preview = df.head(limit).replace([np.nan, np.inf, -np.inf], None).to_dict(orient="records")

    return {
        "batch_name": batch_name,
        "rows": preview,
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "column_names": df.columns.tolist(),
    }

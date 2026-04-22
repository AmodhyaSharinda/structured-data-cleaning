from fastapi import APIRouter, HTTPException, Query
from pathlib import Path
import numpy as np
import pandas as pd

from app.core.session_store import get_session
from app.core.config import BACKEND_DIR

from app.services.dependency_service import identify_id_columns, analyze_column_dependencies
from app.services.issue_detection_service import detect_issues
from app.services.quality_service import calculate_quality_score
from app.services.model_service import train_models_with_dependencies
from app.services.fix_service import build_fixes_dataframe

router = APIRouter(prefix="/process", tags=["Processing"])


def _nan_to_none(obj):
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_nan_to_none(v) for v in obj]
    return obj


@router.post("/{session_id}")
def process_data(session_id: str, batch_name: str | None = Query(default=None, description="Optional consumed batch filename to process")):
    """
    Runs the full cleaning pipeline on:
      - the uploaded dataset (default), OR
      - a Kafka-consumed batch file (if batch_name is provided)

    Returns:
      issues + fixes + quality report + a small preview of the processed data.
    """
    session = get_session(session_id)

    rules_df: pd.DataFrame | None = session.get("rules_df")

    # Determine scope (dataset vs batch)
    scope = "dataset"
    df: pd.DataFrame | None = session.get("df_raw")

    if batch_name:
        scope = "batch"
        # Use a stable absolute path so this works regardless of server CWD.
        batch_dir = BACKEND_DIR / "consumed_batches"
        batch_path = batch_dir / batch_name
        if not batch_path.exists():
            raise HTTPException(status_code=404, detail=f"Batch file not found: {batch_name}")
        try:
            df = pd.read_csv(batch_path)
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Failed to read batch CSV: {e}")

        session["current_batch_name"] = batch_name

    if df is None:
        raise HTTPException(status_code=400, detail="No dataset uploaded for this session")

    # Store current dataframe for downstream /fixes
    session["df_current"] = df
    session["current_scope"] = scope

    # 1) IDs + dependencies
    id_cols = identify_id_columns(df)
    non_id_cols = [c for c in df.columns if c not in id_cols]
    deps = analyze_column_dependencies(df, non_id_cols)

    # 2) Issues
    issues_df = detect_issues(df, rules_df)

    # 3) Quality
    quality_report = calculate_quality_score(df, issues_df, rules_df)

    # 4) Models (keep server-side only)
    models = train_models_with_dependencies(df, deps, id_cols)

    # 5) Fixes (DataFrame)
    fixes_df = build_fixes_dataframe(df, issues_df, models, rules_df)

    session["id_cols"] = id_cols
    session["dependencies"] = deps
    session["issues_df"] = issues_df
    session["quality_report"] = quality_report
    session["models"] = models
    session["fixes_df"] = fixes_df

    issues_list = issues_df.replace({np.nan: None}).to_dict(orient="records")
    fixes_list = fixes_df.replace({np.nan: None}).to_dict(orient="records")

    rows_preview = df.head(200).replace([np.nan, np.inf, -np.inf], None).to_dict(orient="records")

    payload = {
        "dataset_name": session.get("dataset_name"),
        "scope": scope,
        "batch_name": batch_name,
        "issues_detected": int(len(issues_list)),
        "quality_score": float(quality_report["total_score"]),
        "quality_report": quality_report,
        "issues": issues_list,
        "fixes": fixes_list,
        "rows": rows_preview,
    }
    return _nan_to_none(payload)

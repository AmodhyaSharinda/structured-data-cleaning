# app/api/routes/rules.py
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.core.session_store import get_session
from app.services.rule_extraction_service import extract_rules
import numpy as np

router = APIRouter(prefix="/rules", tags=["Rules"])

@router.post("/{session_id}")
async def upload_rules(session_id: str, file: UploadFile = File(...)):
    session = get_session(session_id)
    df = session.get("df_raw")
    if df is None:
        raise HTTPException(status_code=400, detail="Upload dataset first")

    rules_df = extract_rules(file, df.columns.tolist())
    session["rules_df"] = rules_df

    # after rules_df is created
    rules_preview = []
    if rules_df is not None:
        rules_clean = rules_df.replace([np.nan, np.inf, -np.inf], None)
        rules_preview = rules_clean.to_dict(orient="records")

    return {
        "message": "Rules extracted successfully",
        "rules_preview": rules_preview,
    }
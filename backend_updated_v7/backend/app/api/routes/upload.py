from fastapi import APIRouter, UploadFile, File
import pandas as pd
import uuid
from app.core.session_store import get_session
from app.utils.file_utils import read_file
import numpy as np

router = APIRouter(prefix="/upload", tags=["Upload"])

@router.post("/dataset")
async def upload_dataset(file: UploadFile = File(...)):
    session_id = str(uuid.uuid4())
    df = read_file(file)

    # Replace NaN and infinite values with None so JSON can serialize
    df_clean = df.replace([np.nan, np.inf, -np.inf], None)

    session = get_session(session_id)
    session["df_raw"] = df
    session["dataset_name"] = file.filename or "uploaded_dataset"

    return {
        "dataset_name": session["dataset_name"],
        "session_id": session_id,
        "Actual_rows": df_clean.to_dict(orient="records"),  # ✅ no NaN / inf
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": df.columns.tolist()
    }
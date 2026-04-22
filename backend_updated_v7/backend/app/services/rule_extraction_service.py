# app/services/rule_extraction_service.py
import os
import csv
from io import StringIO, BytesIO
from typing import List, Optional

import pandas as pd
from fastapi import HTTPException

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

try:
    from groq import Groq
except Exception:
    Groq = None


EXPECTED_COLS = ["Column", "dtype", "min", "max", "allowed_values", "constraints"]


def decode_bytes(raw_bytes: bytes) -> str:
    encodings = ["utf-8", "latin-1", "cp1252", "iso-8859-1"]
    for enc in encodings:
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1", errors="replace")


def read_pdf_text(raw_bytes: bytes) -> str:
    if PdfReader is None:
        raise HTTPException(status_code=500, detail="pypdf not installed on backend")
    reader = PdfReader(BytesIO(raw_bytes))
    pages = []
    for p in reader.pages:
        t = p.extract_text()
        if t:
            pages.append(t)
    return "\n".join(pages).strip()


def build_extraction_prompt(doc_text: str, columns: List[str]) -> str:
    return f"""Extract data validation rules from this document and output ONLY a CSV table with one row per column.

Dataset columns: {', '.join(columns)}

Document:
{doc_text[:3000]}

Output CSV format (no other text, no headers, just data):
Column,dtype,min,max,allowed_values,constraints

Instructions:
- Column: exact column name from the dataset columns list above
- dtype: 'integer', 'float', 'categorical', 'text', or 'boolean'
- min: numeric minimum value for integer/float columns (leave blank for categorical/text/boolean)
- max: numeric maximum value for integer/float columns (leave blank for categorical/text/boolean)
- allowed_values: pipe-separated list of valid values for categorical columns only, like "Male|Female|Other" (leave blank for numeric columns)
- constraints: additional constraints for numeric columns, like "positive", "negative", "non-negative", "non-positive" (leave blank if none)

Only include columns that have rules mentioned in the document. Leave fields blank if not specified.
"""


def _get_groq_client() -> Groq:
    if Groq is None:
        raise HTTPException(status_code=500, detail="groq python package not installed on backend")
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not set on backend")
    return Groq(api_key=api_key)


def _choose_groq_model(client: Groq) -> str:
    candidates = ["llama-3.3-70b-versatile", "llama-3.2-90b-vision-preview", "llama-3.1-8b-instant"]
    try:
        available = [m["id"] for m in client.models.list()]
        for c in candidates:
            if c in available:
                return c
        return available[0] if available else candidates[0]
    except Exception:
        return candidates[0]


def _parse_llm_csv(csv_text: str) -> pd.DataFrame:
    # Try pandas first
    try:
        df = pd.read_csv(StringIO(csv_text), on_bad_lines="skip")
    except Exception:
        df = None

    if df is None or df.empty:
        # Manual parse fallback
        lines = csv_text.split("\n")
        data = []
        for line in lines:
            if not line.strip():
                continue
            reader = csv.reader([line], delimiter=",")
            try:
                row = next(reader)
            except Exception:
                continue
            if len(row) >= 6:
                data.append(row[:6])

        if not data:
            raise HTTPException(status_code=422, detail="Could not parse CSV response from Groq")

        df = pd.DataFrame(data, columns=EXPECTED_COLS)

    # If columns not correct, assume no header and force names
    if not all(c in df.columns for c in EXPECTED_COLS):
        try:
            df = pd.read_csv(StringIO(csv_text), header=None, names=EXPECTED_COLS, on_bad_lines="skip")
        except Exception:
            # Manual parse without header
            lines = csv_text.split("\n")
            data = []
            for line in lines:
                if not line.strip():
                    continue
                reader = csv.reader([line], delimiter=",")
                try:
                    row = next(reader)
                except Exception:
                    continue
                row = row[:6] + [""] * (6 - len(row))
                data.append(row)
            df = pd.DataFrame(data, columns=EXPECTED_COLS)

    return df


def extract_rules(upload_file, columns: List[str]) -> Optional[pd.DataFrame]:
    """
    FastAPI backend version of your Streamlit logic:
    1) Try parse as direct CSV (from bytes)
    2) Else extract text from PDF / decode bytes
    3) Call Groq to generate CSV
    4) Robust parse into EXPECTED_COLS dataframe
    """
    # Read bytes once
    raw_bytes = upload_file.file.read()

    # 1) Try parse direct CSV first (same idea as your Streamlit code)
    try:
        doc_text = decode_bytes(raw_bytes)
        rules_df = pd.read_csv(StringIO(doc_text), on_bad_lines="skip")
        if len(rules_df.columns) >= 6 and all(col in rules_df.columns for col in EXPECTED_COLS[: len(rules_df.columns)]):
            return rules_df
    except Exception:
        pass

    # 2) Reset not needed (we already have raw_bytes); extract text for LLM
    content_type = getattr(upload_file, "content_type", None)
    filename = getattr(upload_file, "filename", "") or ""
    is_pdf = (content_type == "application/pdf") or filename.lower().endswith(".pdf")

    try:
        if is_pdf:
            doc_text = read_pdf_text(raw_bytes)
        else:
            doc_text = decode_bytes(raw_bytes)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to read rules document: {e}")

    if not doc_text.strip():
        return None

    # 3) Groq extraction
    client = _get_groq_client()
    groq_model = _choose_groq_model(client)
    prompt = build_extraction_prompt(doc_text, columns)

    try:
        resp = client.chat.completions.create(
            model=groq_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=2000,
        )
        csv_text = resp.choices[0].message.content.strip()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Groq rule extraction failed: {e}")

    # 4) Parse CSV robustly
    rules_df = _parse_llm_csv(csv_text)
    return rules_df
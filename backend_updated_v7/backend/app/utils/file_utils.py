import pandas as pd


def read_file(file):
    """
    Read an uploaded file into a pandas DataFrame.

    Supported:
      - .csv
      - .xlsx / .xls
    """
    name = (file.filename or "").lower()

    if name.endswith(".csv"):
        return pd.read_csv(file.file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(file.file)

    raise ValueError("Unsupported file format (expected .csv, .xlsx, or .xls)")

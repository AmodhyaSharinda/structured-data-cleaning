# backend/app/services/dependency_service.py

import numpy as np
import pandas as pd

from typing import Dict, List

from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import chi2_contingency, spearmanr


def identify_id_columns(df: pd.DataFrame) -> List[str]:
    """
    Streamlit-equivalent logic:
    - If 'id' in column name -> ID
    - If uniqueness ratio > 0.95 -> ID
    - If integer-like and mostly increment-by-1 -> ID
    """
    id_columns: List[str] = []

    if df is None or df.empty:
        return id_columns

    n = len(df)

    for col in df.columns:
        col_lower = str(col).lower()

        # 1) Name-based check
        if "id" in col_lower:
            id_columns.append(col)
            continue

        # 2) Uniqueness ratio check
        try:
            uniqueness = df[col].nunique(dropna=True) / n if n > 0 else 0
            if uniqueness > 0.95:
                id_columns.append(col)
                continue
        except Exception:
            pass

        # 3) Sequential integer check
        try:
            # Try to coerce to numeric
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(series) > 1:
                # check if near-integer
                if np.all(np.isclose(series % 1, 0)):
                    diffs = series.sort_values().diff().dropna()
                    if len(diffs) > 0:
                        ratio_inc1 = (diffs == 1).sum() / len(diffs)
                        if ratio_inc1 > 0.9:
                            id_columns.append(col)
                            continue
        except Exception:
            pass

    # dedupe, keep order
    seen = set()
    out = []
    for c in id_columns:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out


def analyze_column_dependencies(
    df: pd.DataFrame,
    non_id_cols: List[str],
    threshold: float = 0.1,
) -> Dict[str, List[str]]:
    """
    Streamlit-equivalent:
    For each target_col:
      - Compare with each predictor_col (within non_id_cols, excluding target itself)
      - Use:
          - object vs object: chi-square p-value -> score = 1 - p_value
          - numeric vs numeric: abs(spearman correlation)
          - mixed: mutual_info_regression on label-encoded variable
      - keep predictors with score > threshold
      - sort descending by score
      - output list of predictor columns
    """
    dependencies: Dict[str, List[str]] = {}

    if df is None or df.empty or not non_id_cols:
        return {c: [] for c in (non_id_cols or [])}

    for target_col in non_id_cols:
        dependent_cols = []

        target_data = df[target_col].dropna()
        if len(target_data) < 10:
            dependencies[target_col] = []
            continue

        target_is_obj = df[target_col].dtype == "object"

        for predictor_col in non_id_cols:
            if predictor_col == target_col:
                continue

            valid_idx = df[[target_col, predictor_col]].dropna().index
            if len(valid_idx) < 10:
                continue

            X = df.loc[valid_idx, predictor_col]
            y = df.loc[valid_idx, target_col]

            predictor_is_obj = df[predictor_col].dtype == "object"

            try:
                score = 0.0

                # object vs object -> chi-square
                if target_is_obj and predictor_is_obj:
                    contingency = pd.crosstab(X, y)
                    # If contingency is too small or degenerate, skip
                    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
                        continue
                    chi2, p_value, _, _ = chi2_contingency(contingency)
                    score = float(1.0 - p_value)

                # target object, predictor numeric -> mutual info regression
                elif target_is_obj and not predictor_is_obj:
                    # Encode target categories
                    le = LabelEncoder()
                    y_enc = le.fit_transform(y.astype(str))
                    x_num = pd.to_numeric(X, errors="coerce").values.reshape(-1, 1)
                    # mutual_info_regression expects numeric y
                    score = float(mutual_info_regression(x_num, y_enc, discrete_features=False)[0])

                # target numeric, predictor object -> mutual info regression
                elif (not target_is_obj) and predictor_is_obj:
                    le = LabelEncoder()
                    x_enc = le.fit_transform(X.astype(str)).reshape(-1, 1)
                    y_num = pd.to_numeric(y, errors="coerce")
                    score = float(mutual_info_regression(x_enc, y_num, discrete_features=True)[0])

                # numeric vs numeric -> spearman
                else:
                    x_num = pd.to_numeric(X, errors="coerce")
                    y_num = pd.to_numeric(y, errors="coerce")
                    # drop any NaNs produced by coercion
                    tmp = pd.DataFrame({"x": x_num, "y": y_num}).dropna()
                    if len(tmp) < 10:
                        continue
                    corr = spearmanr(tmp["x"], tmp["y"])[0]
                    if pd.isna(corr):
                        continue
                    score = float(abs(corr))

                if score > threshold:
                    dependent_cols.append((predictor_col, score))

            except Exception:
                # match your Streamlit "try/except: pass" behavior
                pass

        dependent_cols.sort(key=lambda x: x[1], reverse=True)
        dependencies[target_col] = [col for col, _ in dependent_cols]

    return dependencies
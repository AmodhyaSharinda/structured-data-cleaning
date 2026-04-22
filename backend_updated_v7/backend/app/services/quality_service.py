# backend/app/services/quality_service.py

from __future__ import annotations
import numpy as np
import pandas as pd


def calculate_quality_score(df: pd.DataFrame, issues_df: pd.DataFrame, rules_df: pd.DataFrame | None = None) -> dict:
    total_cells = int(df.shape[0] * df.shape[1])
    total_rows = int(df.shape[0])

    if total_cells == 0:
        return {
            "total_score": 0.0,
            "grade": "F (Critical)",
            "color": "#e74c3c",
            "completeness": {"score": 0.0, "percentage": 0.0, "missing_count": 0, "missing_percentage": 0.0},
            "validity": {"score": 0.0, "percentage": 0.0, "outlier_count": 0, "outlier_percentage": 0.0},
            "consistency": {"score": 0.0, "duplicate_rows": 0, "duplicate_percentage": 0.0, "low_variance_columns": 0},
            "total_cells": 0,
            "total_rows": total_rows,
            "total_issues": int(len(issues_df)),
        }

    missing_issues = issues_df[issues_df["issue_type"] == "missing"]
    missing_count = int(len(missing_issues))
    missing_percentage = (missing_count / total_cells) * 100.0

    if missing_percentage == 0:
        completeness_score = 40
    elif missing_percentage < 1:
        completeness_score = 35
    elif missing_percentage < 5:
        completeness_score = 30
    elif missing_percentage < 10:
        completeness_score = 20
    elif missing_percentage < 20:
        completeness_score = 10
    else:
        completeness_score = max(0, 40 - (missing_percentage * 2))

    outlier_issues = issues_df[issues_df["issue_type"].isin(["outlier", "invalid"])]
    outlier_count = int(len(outlier_issues))
    outlier_percentage = (outlier_count / total_cells) * 100.0

    if outlier_percentage == 0:
        validity_score = 40
    elif outlier_percentage < 1:
        validity_score = 35
    elif outlier_percentage < 5:
        validity_score = 25
    elif outlier_percentage < 10:
        validity_score = 15
    elif outlier_percentage < 20:
        validity_score = 5
    else:
        validity_score = max(0, 40 - (outlier_percentage * 2))

    duplicate_rows = int(df.duplicated().sum())
    duplicate_percentage = (duplicate_rows / total_rows) * 100.0 if total_rows else 0.0

    low_variance_cols = 0
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].nunique(dropna=True) == 1 and len(df[col].dropna()) > 0:
            low_variance_cols += 1

    consistency_score = 20
    consistency_score -= min(10, duplicate_percentage * 2)
    consistency_score -= min(5, low_variance_cols * 2)
    consistency_score = max(0, consistency_score)

    raw_total_score = float(completeness_score + validity_score + consistency_score)
    # Keep the scale realistic for streaming-quality workflows: even a fully cleaned batch
    # should not present as a perfect 100/100 because upstream noise and drift still exist.
    total_score = min(95.0, raw_total_score)

    if total_score >= 85:
        grade, color = "A (Excellent)", "#27ae60"
    elif total_score >= 72:
        grade, color = "B (Good)", "#2ecc71"
    elif total_score >= 58:
        grade, color = "C (Fair)", "#f39c12"
    elif total_score >= 40:
        grade, color = "D (Poor)", "#e67e22"
    else:
        grade, color = "F (Critical)", "#e74c3c"

    return {
        "total_score": round(total_score, 1),
        "grade": grade,
        "color": color,
        "completeness": {
            "score": round(float(completeness_score), 1),
            "percentage": round(100.0 - missing_percentage, 1),
            "missing_count": missing_count,
            "missing_percentage": round(float(missing_percentage), 2),
        },
        "validity": {
            "score": round(float(validity_score), 1),
            "percentage": round(100.0 - outlier_percentage, 1),
            "outlier_count": outlier_count,
            "outlier_percentage": round(float(outlier_percentage), 2),
        },
        "consistency": {
            "score": round(float(consistency_score), 1),
            "duplicate_rows": duplicate_rows,
            "duplicate_percentage": round(float(duplicate_percentage), 2),
            "low_variance_columns": int(low_variance_cols),
        },
        "total_cells": total_cells,
        "total_rows": total_rows,
        "total_issues": int(len(issues_df)),
    }


# Backwards-compatible alias your route imports as `calculate_quality`
def calculate_quality(df: pd.DataFrame, issues_df: pd.DataFrame, rules_df: pd.DataFrame | None = None) -> dict:
    return calculate_quality_score(df, issues_df, rules_df)
# backend/app/services/issue_detection_service.py

from __future__ import annotations

import numpy as np
import pandas as pd


def detect_issues_rules_only(df: pd.DataFrame, rules_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Detect data quality issues (Streamlit-equivalent).

    Output columns:
      ['row','column','issue_type','current_value','rule_violated']

    Issue types:
      - missing: NaN / None
      - outlier: numeric values violating min/max rules OR statistical outliers (IQR) when no min/max rules exist
      - invalid: categorical values not in allowed_values
    """
    issues: list[dict] = []

    if df is None or df.empty:
        return pd.DataFrame(columns=["row", "column", "issue_type", "current_value", "rule_violated"])

    # --------------------
    # 1) Missing values
    # --------------------
    for col in df.columns:
        missing_idx = df[df[col].isna()].index.tolist()
        for idx in missing_idx:
            issues.append(
                {
                    "row": int(idx),
                    "column": col,
                    "issue_type": "missing",
                    "current_value": None,
                    "rule_violated": None,
                }
            )

    # --------------------
    # 2) Rule checks (min/max/allowed_values)
    # --------------------
    cols_with_minmax: set[str] = set()

    if rules_df is not None and "Column" in rules_df.columns:
        for _, rule in rules_df.iterrows():
            col = rule.get("Column")
            if not isinstance(col, str) or col not in df.columns:
                continue

            # min
            if pd.notna(rule.get("min")):
                try:
                    min_val = float(rule["min"])
                    s = pd.to_numeric(df[col], errors="coerce")
                    violating_idx = df[(s.notna()) & (s < min_val)].index.tolist()
                    for idx in violating_idx:
                        issues.append(
                            {
                                "row": int(idx),
                                "column": col,
                                "issue_type": "outlier",
                                "current_value": df.loc[idx, col],
                                "rule_violated": f"Below minimum: {min_val}",
                            }
                        )
                    cols_with_minmax.add(col)
                except Exception:
                    pass

            # max
            if pd.notna(rule.get("max")):
                try:
                    max_val = float(rule["max"])
                    s = pd.to_numeric(df[col], errors="coerce")
                    violating_idx = df[(s.notna()) & (s > max_val)].index.tolist()
                    for idx in violating_idx:
                        issues.append(
                            {
                                "row": int(idx),
                                "column": col,
                                "issue_type": "outlier",
                                "current_value": df.loc[idx, col],
                                "rule_violated": f"Above maximum: {max_val}",
                            }
                        )
                    cols_with_minmax.add(col)
                except Exception:
                    pass

            # allowed values
            if pd.notna(rule.get("allowed_values")):
                allowed = [v.strip() for v in str(rule["allowed_values"]).split("|") if v.strip()]
                if allowed:
                    violating_idx = df[(df[col].notna()) & (~df[col].isin(allowed))].index.tolist()
                    for idx in violating_idx:
                        issues.append(
                            {
                                "row": int(idx),
                                "column": col,
                                "issue_type": "invalid",
                                "current_value": df.loc[idx, col],
                                "rule_violated": f"Not in allowed values: {', '.join(allowed)}",
                            }
                        )

    # --------------------
    # 3) Statistical outlier detection (IQR)
    #    - Only for numeric columns without min/max rules
    # --------------------
    for col in df.columns:
        # Skip if rules specify min/max for this column
        if col in cols_with_minmax:
            continue

        if not pd.api.types.is_numeric_dtype(df[col]):
            # try to treat mixed types as numeric (like strings of numbers)
            s_all = pd.to_numeric(df[col], errors="coerce")
            if s_all.notna().sum() < 10:
                continue
            s = s_all.dropna()
        else:
            s = pd.to_numeric(df[col], errors="coerce").dropna()

        if len(s) <= 10:
            continue

        try:
            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            if iqr == 0:
                continue

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            s_all = pd.to_numeric(df[col], errors="coerce")
            mask = s_all.notna()
            outlier_mask = mask & ((s_all < lower) | (s_all > upper))
            outlier_idx = df[outlier_mask].index.tolist()

            for idx in outlier_idx:
                issues.append(
                    {
                        "row": int(idx),
                        "column": col,
                        "issue_type": "outlier",
                        "current_value": df.loc[idx, col],
                        "rule_violated": f"Statistical outlier (IQR): outside [{lower:.2f}, {upper:.2f}]",
                    }
                )
        except Exception:
            pass

    if issues:
        return pd.DataFrame(issues)

    return pd.DataFrame(columns=["row", "column", "issue_type", "current_value", "rule_violated"])


# Backwards-compatible alias your route currently imports as `detect_issues`
def detect_issues(df: pd.DataFrame, rules_df: pd.DataFrame | None = None) -> pd.DataFrame:
    return detect_issues_rules_only(df, rules_df)

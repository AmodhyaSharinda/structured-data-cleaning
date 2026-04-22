# backend/app/services/fix_service.py
from __future__ import annotations

from typing import Any
import math
import numpy as np
import pandas as pd

# Optional XAI dependencies (keep backend usable even if not installed)
try:
    import shap  # type: ignore
except Exception:  # pragma: no cover
    shap = None  # type: ignore

try:
    from lime.lime_tabular import LimeTabularExplainer  # type: ignore
except Exception:  # pragma: no cover
    LimeTabularExplainer = None  # type: ignore


# -----------------------------------------------------------------------------
# Casting & constraints
# -----------------------------------------------------------------------------
def cast_to_dtype_from_rules(value: Any, col: str, rules_df: pd.DataFrame | None, df: pd.DataFrame) -> Any:
    """Cast a value to the type specified by rules (preferred) or the dataframe dtype."""
    try:
        if value is None:
            return None

        # Rules-specified dtype
        if rules_df is not None and "Column" in rules_df.columns and "dtype" in rules_df.columns:
            rule = rules_df[rules_df["Column"] == col]
            if len(rule) > 0:
                rule_dtype = str(rule.iloc[0].get("dtype", "")).lower().strip()
                if rule_dtype in {"integer", "int"}:
                    return int(round(float(value)))
                if rule_dtype in {"float", "double", "number"}:
                    return float(value)
                if rule_dtype in {"boolean", "bool"}:
                    if isinstance(value, str):
                        return value.strip().lower() in {"true", "1", "yes", "y"}
                    return bool(value)
                # categorical / text
                return str(value)

        # Fallback: dataframe dtype
        if col in df.columns:
            if pd.api.types.is_integer_dtype(df[col]):
                return int(round(float(value)))
            if pd.api.types.is_float_dtype(df[col]):
                return float(value)
            if pd.api.types.is_bool_dtype(df[col]):
                if isinstance(value, str):
                    return value.strip().lower() in {"true", "1", "yes", "y"}
                return bool(value)

        return value
    except Exception:
        return value


def _apply_numeric_constraints(pred: Any, constraints: str) -> Any:
    """Apply simple sign constraints to numeric predictions (Streamlit-equivalent)."""
    if pred is None:
        return None
    if not isinstance(pred, (int, float, np.number)):
        return pred

    try:
        v = float(pred)
    except Exception:
        return pred

    c = (constraints or "").lower()

    # IMPORTANT: keep logic equivalent to test.py
    if "positive" in c and "non-positive" not in c and "non-negative" not in c:
        if v <= 0:
            return abs(v) + 1 if v != 0 else 1
    elif "negative" in c and "non-negative" not in c and "non-positive" not in c:
        if v >= 0:
            return -abs(v) - 1 if v != 0 else -1
    elif "non-negative" in c:
        if v < 0:
            return 0
    elif "non-positive" in c:
        if v > 0:
            return 0

    return pred


def _get_constraints(rules_df: pd.DataFrame | None, col: str) -> str:
    if rules_df is None or "Column" not in rules_df.columns or "constraints" not in rules_df.columns:
        return ""
    rule = rules_df[rules_df["Column"] == col]
    if len(rule) == 0:
        return ""
    return str(rule.iloc[0].get("constraints", "") or "")


# -----------------------------------------------------------------------------
# XAI (SHAP + LIME)
# -----------------------------------------------------------------------------
def generate_shap_explanation(X_row: pd.DataFrame, pipeline, predictor_cols: list[str]) -> str | None:
    """
    SHAP explanation for tree models inside our sklearn Pipeline.
    Returns markdown-ish text or None if SHAP unavailable/fails.
    """
    if shap is None:
        return "SHAP not available on backend (install `shap`)."

    try:
        pre = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]

        X_transformed = pre.transform(X_row)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_transformed)

        # Build feature names aligned to transformed matrix
        feature_names: list[str] = []
        for name, trans, cols in pre.transformers_:
            if name == "num":
                feature_names.extend(list(cols))
            elif name == "cat":
                try:
                    ohe = trans.named_steps["onehot"]
                    feature_names.extend(list(ohe.get_feature_names_out(cols)))
                except Exception:
                    # fallback
                    feature_names.extend([f"{c}_(encoded)" for c in cols])

        # shap_values can be list (classification) or ndarray (regression)
        if isinstance(shap_values, list):
            shap_vals = shap_values[0][0]
        else:
            shap_vals = shap_values[0]

        if shap_vals is None or len(shap_vals) == 0:
            return None

        top_indices = np.argsort(np.abs(shap_vals))[-5:][::-1]
        lines = ["**SHAP shows top feature impacts:**"]
        for i, idx in enumerate(top_indices, 1):
            if idx >= len(feature_names):
                continue
            feat = feature_names[idx]
            impact = "increases" if shap_vals[idx] > 0 else "decreases"
            strength = float(abs(shap_vals[idx]))
            lines.append(f"{i}. `{feat}` {impact} prediction (impact: {strength:.3f})")
        return "\n".join(lines)
    except Exception:
        return None


def generate_lime_explanation(
    df: pd.DataFrame,
    X_row: pd.DataFrame,
    pipeline,
    predictor_cols: list[str],
    label_encoder,
) -> str | None:
    """
    LIME explanation text (local). Returns text or None.
    """
    if LimeTabularExplainer is None:
        return "LIME not available on backend (install `lime`)."

    try:
        pre = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]

        X_train = df[predictor_cols].dropna()
        if len(X_train) == 0:
            return None
        if len(X_train) > 100:
            X_train = X_train.sample(100, random_state=42)

        X_train_transformed = pre.transform(X_train)

        # Feature names aligned to transformed matrix
        feature_names: list[str] = []
        for name, trans, cols in pre.transformers_:
            if name == "num":
                feature_names.extend(list(cols))
            elif name == "cat":
                try:
                    ohe = trans.named_steps["onehot"]
                    feature_names.extend(list(ohe.get_feature_names_out(cols)))
                except Exception:
                    feature_names.extend([f"{c}_(encoded)" for c in cols])

        mode = "classification" if label_encoder is not None else "regression"
        explainer = LimeTabularExplainer(
            X_train_transformed,
            mode=mode,
            feature_names=feature_names,
            discretize_continuous=True,
        )

        predict_fn = model.predict_proba if label_encoder is not None else model.predict

        X_instance = pre.transform(X_row)
        exp = explainer.explain_instance(X_instance[0], predict_fn, num_features=5)

        lines = ["**LIME shows local feature contributions:**"]
        for feat, weight in exp.as_list()[:5]:
            direction = "supports" if weight > 0 else "opposes"
            lines.append(f"- {feat} {direction} this prediction (weight: {float(weight):.3f})")
        return "\n".join(lines)
    except Exception:
        return None


def generate_combined_xai_explanation(
    df: pd.DataFrame,
    row: int,
    col: str,
    X_row: pd.DataFrame,
    pipeline,
    predictor_cols: list[str],
    label_encoder,
    xai_method: str = "both",
) -> str:
    """
    Creates a combined explanation (header + optional SHAP/LIME).
    """
    explanations: list[str] = []

    # Header: show some predictor values
    current_values = {pc: df.loc[row, pc] if pc in df.columns else None for pc in predictor_cols}
    header = f"**ML Prediction based on {len(predictor_cols)} dependent columns:**\n"
    shown = predictor_cols[:5]
    header += "\n".join([f"- `{c}` = {current_values.get(c)}" for c in shown])
    if len(predictor_cols) > 5:
        header += f"\n- ... and {len(predictor_cols) - 5} more"
    explanations.append(header)

    if xai_method in {"shap", "both"}:
        shap_exp = generate_shap_explanation(X_row, pipeline, predictor_cols)
        if shap_exp:
            explanations.append("\n---\n### SHAP Analysis\n" + shap_exp)

    if xai_method in {"lime", "both"}:
        lime_exp = generate_lime_explanation(df, X_row, pipeline, predictor_cols, label_encoder)
        if lime_exp:
            explanations.append("\n---\n### LIME Analysis\n" + lime_exp)

    return "\n".join(explanations)


def ml_predict_with_xai(
    df: pd.DataFrame,
    row: int,
    col: str,
    column_models: dict,
    rules_df: pd.DataFrame | None = None,
    xai_method: str = "both",
) -> tuple[Any, str]:
    """
    Predicts a replacement value for df[row, col] using the trained model (if available),
    and returns a human-readable explanation (SHAP/LIME if available).
    """
    if not column_models or col not in column_models:
        return None, "No ML model available for this column."

    info = column_models[col]
    pipeline = info.get("pipeline")
    label_encoder = info.get("label_encoder")
    predictor_cols = info.get("predictor_cols") or []

    if pipeline is None or not predictor_cols:
        return None, "No ML model/predictors available."

    if row not in df.index:
        return None, "Row not found."

    try:
        X_row = df.loc[[row], predictor_cols]

        pred = pipeline.predict(X_row)[0]

        # decode categorical targets
        if label_encoder is not None:
            pred = label_encoder.inverse_transform([int(pred)])[0]
        else:
            # numeric constraint alignment (if rules specify)
            constraints = _get_constraints(rules_df, col)
            if constraints:
                pred = _apply_numeric_constraints(pred, constraints)

        pred = cast_to_dtype_from_rules(pred, col, rules_df, df)
        xai_text = generate_combined_xai_explanation(
            df=df,
            row=row,
            col=col,
            X_row=X_row,
            pipeline=pipeline,
            predictor_cols=predictor_cols,
            label_encoder=label_encoder,
            xai_method=xai_method,
        )
        return pred, xai_text
    except Exception as e:
        return None, f"Prediction failed: {e}"


# -----------------------------------------------------------------------------
# Alternatives generation (rules-aware)
# -----------------------------------------------------------------------------
def _dedupe_alternatives(alts: list[dict]) -> list[dict]:
    """Deduplicate alternatives by their 'value' while preserving order."""
    seen = set()
    out = []
    for a in alts:
        v = a.get("value")
        key = v if isinstance(v, (int, float, str, bool, type(None))) else repr(v)
        if key in seen:
            continue
        seen.add(key)
        out.append(a)
    return out


def generate_alternatives_from_rules(df: pd.DataFrame, row: int, col: str, rules_df: pd.DataFrame | None) -> list[dict]:
    """
    Generate up to 3 alternative values for a cell, using:
      - rules allowed_values (for categoricals)
      - min/max-bounded statistics (median/q25/q75)
      - fallback statistics (median/mean/mode)

    Each alternative:
      {'value': ..., 'method': 'mean'|'median'|'mode'|'q25'|'q75'|'allowed_value'}
    """
    alternatives: list[dict] = []

    if col not in df.columns:
        return alternatives

    # Try rule-based logic first
    if rules_df is not None and "Column" in rules_df.columns:
        rule = rules_df[rules_df["Column"] == col]
        if len(rule) > 0:
            rule = rule.iloc[0]

            # 1) allowed_values (categorical)
            if pd.notna(rule.get("allowed_values")):
                allowed = [v.strip() for v in str(rule["allowed_values"]).split("|") if v.strip()]
                if allowed:
                    # Prefer most frequent allowed values present in data
                    try:
                        value_counts = df[col].value_counts(dropna=True)
                    except Exception:
                        value_counts = pd.Series(dtype=int)

                    for val in value_counts.index.tolist():
                        if val in allowed:
                            alternatives.append(
                                {"value": cast_to_dtype_from_rules(val, col, rules_df, df), "method": "allowed_value"}
                            )
                        if len(alternatives) >= 3:
                            break

                    # If still not enough, fill from allowed list
                    if len(alternatives) < 3:
                        existing = {a["value"] for a in alternatives}
                        for val in allowed:
                            casted = cast_to_dtype_from_rules(val, col, rules_df, df)
                            if casted in existing:
                                continue
                            alternatives.append({"value": casted, "method": "allowed_value"})
                            existing.add(casted)
                            if len(alternatives) >= 3:
                                break

                    return _dedupe_alternatives(alternatives)[:3]

            # 2) numeric bounded stats (median/q25/q75 within min/max)
            if df[col].dtype != "object":
                min_val = None
                max_val = None
                try:
                    if pd.notna(rule.get("min")):
                        min_val = float(rule.get("min"))
                    if pd.notna(rule.get("max")):
                        max_val = float(rule.get("max"))
                except Exception:
                    min_val = None
                    max_val = None

                if min_val is not None or max_val is not None:
                    s = pd.to_numeric(df[col], errors="coerce").dropna()
                    if min_val is not None:
                        s = s[s >= min_val]
                    if max_val is not None:
                        s = s[s <= max_val]

                    if len(s) > 0:
                        alternatives.append(
                            {"value": cast_to_dtype_from_rules(float(s.median()), col, rules_df, df), "method": "median"}
                        )
                        q25 = float(s.quantile(0.25))
                        q75 = float(s.quantile(0.75))
                        alternatives.append({"value": cast_to_dtype_from_rules(q25, col, rules_df, df), "method": "q25"})
                        alternatives.append({"value": cast_to_dtype_from_rules(q75, col, rules_df, df), "method": "q75"})
                        alternatives = _dedupe_alternatives(alternatives)
                        return alternatives[:3]

    # Fallback if no rules or not enough information
    if df[col].dtype == "object":
        mode_vals = df[col].mode(dropna=True)
        for mv in mode_vals.tolist()[:3]:
            alternatives.append({"value": cast_to_dtype_from_rules(mv, col, rules_df, df), "method": "mode"})
    else:
        numeric = pd.to_numeric(df[col], errors="coerce")
        median_val = numeric.median()
        mean_val = numeric.mean()
        mode_vals = numeric.mode()

        if pd.notna(median_val):
            alternatives.append(
                {"value": cast_to_dtype_from_rules(float(median_val), col, rules_df, df), "method": "median"}
            )
        if pd.notna(mean_val):
            alternatives.append({"value": cast_to_dtype_from_rules(float(mean_val), col, rules_df, df), "method": "mean"})

        for mv in mode_vals.tolist():
            alternatives.append({"value": cast_to_dtype_from_rules(mv, col, rules_df, df), "method": "mode"})
            if len(alternatives) >= 3:
                break

    # Apply constraints filtering (numeric only)
    constraints = _get_constraints(rules_df, col)
    if constraints and df[col].dtype != "object":
        def _ok(v: Any) -> bool:
            if not isinstance(v, (int, float, np.number)):
                return False
            x = float(v)
            c = constraints.lower()
            if "positive" in c and "non-positive" not in c and "non-negative" not in c:
                return x > 0
            if "negative" in c and "non-negative" not in c and "non-positive" not in c:
                return x < 0
            if "non-negative" in c:
                return x >= 0
            if "non-positive" in c:
                return x <= 0
            return True

        alternatives = [a for a in alternatives if _ok(a.get("value"))]

    alternatives = _dedupe_alternatives(alternatives)
    return alternatives[:3]


# -----------------------------------------------------------------------------
# Fixes dataframe + apply fixes
# -----------------------------------------------------------------------------
def build_fixes_dataframe(
    df: pd.DataFrame,
    issues_df: pd.DataFrame,
    column_models: dict | None = None,
    rules_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build a dataframe of fix suggestions for each issue, including:
      - ML suggestion + XAI explanation
      - alternatives (method + value)
      - cap suggestion (min/max boundary)
    """
    column_models = column_models or {}
    fixes: list[dict] = []

    if issues_df is None or issues_df.empty:
        return pd.DataFrame(
            columns=[
                "row",
                "column",
                "issue_type",
                "current_value",
                "rule_violated",
                "ml_suggestion",
                "alternatives",
                "cap_suggestion",
                "xai_explanation",
            ]
        )

    for _, issue in issues_df.iterrows():
        row = int(issue.get("row"))
        col = str(issue.get("column"))
        issue_type = str(issue.get("issue_type"))
        current_val = issue.get("current_value")
        rule_violated = issue.get("rule_violated", None)

        # ML suggestion + SHAP/LIME explanation
        ml_suggestion, xai_explanation = ml_predict_with_xai(
            df=df,
            row=row,
            col=col,
            column_models=column_models,
            rules_df=rules_df,
            xai_method="both",
        )

        # Alternatives (rules-aware)
        alternatives = generate_alternatives_from_rules(df, row, col, rules_df)

        # Remove alternatives that duplicate ML suggestion (compare by value)
        if ml_suggestion is not None:
            alternatives = [a for a in alternatives if a.get("value") != ml_suggestion]

        alternatives = _dedupe_alternatives(alternatives)

        # Cap-to-boundary suggestion for numeric outliers with min/max rules
        cap_suggestion = None
        if issue_type == "outlier" and rules_df is not None and "Column" in rules_df.columns:
            rule_row = rules_df[rules_df["Column"] == col]
            if len(rule_row) > 0:
                r = rule_row.iloc[0]
                try:
                    v = pd.to_numeric(pd.Series([current_val]), errors="coerce").iloc[0]
                except Exception:
                    v = np.nan
                try:
                    rmin = pd.to_numeric(pd.Series([r.get("min")]), errors="coerce").iloc[0]
                except Exception:
                    rmin = np.nan
                try:
                    rmax = pd.to_numeric(pd.Series([r.get("max")]), errors="coerce").iloc[0]
                except Exception:
                    rmax = np.nan

                if pd.notna(v) and pd.notna(rmin) and v < rmin:
                    cap_suggestion = cast_to_dtype_from_rules(rmin, col, rules_df, df)
                elif pd.notna(v) and pd.notna(rmax) and v > rmax:
                    cap_suggestion = cast_to_dtype_from_rules(rmax, col, rules_df, df)

        # Normalize current_value (JSON-safe)
        if isinstance(current_val, float) and (math.isnan(current_val) or math.isinf(current_val)):
            current_val = None

        fixes.append(
            {
                "row": row,
                "column": col,
                "issue_type": issue_type,
                "current_value": current_val,
                "rule_violated": rule_violated,
                "ml_suggestion": ml_suggestion,
                "alternatives": alternatives,  # list of {value, method}
                "cap_suggestion": cap_suggestion,
                "xai_explanation": xai_explanation,
            }
        )

    return pd.DataFrame(fixes)


def apply_fixes(df: pd.DataFrame, selections, rules_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Apply user selections to a dataframe.

    Accepted formats:
      1) list of {row, column, value}
      2) dict with keys like "{row}_{column}" -> value

    Special:
      - if value == "DELETE" then that entire row is removed
    """
    df_fixed = df.copy()
    if selections is None:
        return df_fixed

    rows_to_delete: set[int] = set()

    def _set_cell(r: int, c: str, v: Any):
        # Sentinels used by the UI
        if isinstance(v, str):
            vv = v.strip().upper()
            # Explicit "do nothing" option (lets users keep a value even if auto-fix is enabled)
            if vv in {"KEEP", "SKIP"}:
                return
            # Delete whole row
            if vv == "DELETE":
                rows_to_delete.add(int(r))
                return

        if c not in df_fixed.columns:
            return

        # Clean obvious string-nulls
        if isinstance(v, str) and v.strip().lower() in {"none", "null", "nan"}:
            v = None

        # Cast using rules / dtype
        v_cast = cast_to_dtype_from_rules(v, c, rules_df, df_fixed)
        try:
            df_fixed.loc[int(r), c] = v_cast
        except Exception:
            # ignore bad assignments
            pass

    if isinstance(selections, list):
        for item in selections:
            try:
                r = int(item.get("row"))
                c = str(item.get("column"))
                v = item.get("value", None)
                _set_cell(r, c, v)
            except Exception:
                continue

    elif isinstance(selections, dict):
        for key, v in selections.items():
            try:
                if isinstance(key, str) and "_" in key:
                    row_str, c = key.split("_", 1)
                    r = int(row_str)
                    _set_cell(r, c, v)
            except Exception:
                continue

    # Row deletions after all edits
    if rows_to_delete:
        df_fixed = df_fixed.drop(index=list(rows_to_delete), errors="ignore").reset_index(drop=True)

    return df_fixed

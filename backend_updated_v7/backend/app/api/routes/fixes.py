from __future__ import annotations

from fastapi import APIRouter, HTTPException
import numpy as np
import pandas as pd

from app.core.session_store import get_session
from app.services.fix_service import apply_fixes, cast_to_dtype_from_rules, build_fixes_dataframe
from app.services.issue_detection_service import detect_issues
from app.services.quality_service import calculate_quality_score

router = APIRouter(prefix="/fixes", tags=["Fixes"])


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _is_missing(val) -> bool:
    try:
        return val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val)))
    except Exception:
        return val is None


def _parse_selections(selections) -> tuple[dict[tuple[int, str], object], list[dict]]:
    """Accept list[{row,column,value}] or dict{"{row}_{col}": value}."""
    user_sel_map: dict[tuple[int, str], object] = {}
    user_sel_list: list[dict] = []

    if isinstance(selections, list):
        for it in selections:
            try:
                r = int(it.get("row"))
                c = str(it.get("column"))
                v = it.get("value")
                user_sel_map[(r, c)] = v
                user_sel_list.append({"row": r, "column": c, "value": v})
            except Exception:
                continue

    elif isinstance(selections, dict):
        for k, v in selections.items():
            try:
                if isinstance(k, str) and "_" in k:
                    r_str, c = k.split("_", 1)
                    r = int(r_str)
                    user_sel_map[(r, str(c))] = v
                    user_sel_list.append({"row": r, "column": str(c), "value": v})
            except Exception:
                continue

    return user_sel_map, user_sel_list


def _get_active_df(session: dict) -> pd.DataFrame | None:
    df_current = session.get("df_current")
    if isinstance(df_current, pd.DataFrame):
        return df_current
    df_raw = session.get("df_raw")
    if isinstance(df_raw, pd.DataFrame):
        return df_raw
    return None


def _dedupe_selection_items(items: list[dict]) -> list[dict]:
    seen: set[tuple[int, str]] = set()
    out: list[dict] = []
    for it in items or []:
        try:
            key = (int(it.get("row")), str(it.get("column")))
        except Exception:
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append({"row": key[0], "column": key[1], "value": it.get("value")})
    return out


def _changed_cells(before_df: pd.DataFrame, after_df: pd.DataFrame, keys: list[tuple[int, str]]) -> set[tuple[int, str]]:
    changed: set[tuple[int, str]] = set()
    for r, c in keys:
        try:
            if c not in before_df.columns or c not in after_df.columns:
                continue
            before = before_df.loc[int(r), c]
            after = after_df.loc[int(r), c]
            if pd.isna(before) and pd.isna(after):
                continue
            if pd.isna(before) != pd.isna(after) or before != after:
                changed.add((int(r), str(c)))
        except Exception:
            continue
    return changed


def _get_rule_row(rules_df: pd.DataFrame | None, col: str) -> dict | None:
    if rules_df is None or "Column" not in rules_df.columns:
        return None
    rr = rules_df[rules_df["Column"] == col]
    if len(rr) == 0:
        return None
    return rr.iloc[0].to_dict()


def _parse_allowed_values(rule_row: dict | None) -> list[str]:
    if not rule_row:
        return []
    av = rule_row.get("allowed_values")
    if av is None or (isinstance(av, float) and np.isnan(av)):
        return []
    allowed = [v.strip() for v in str(av).split("|") if v.strip()]
    return allowed


def _get_min_max(rule_row: dict | None):
    if not rule_row:
        return None, None
    try:
        mn = rule_row.get("min")
        mn = None if mn is None or (isinstance(mn, float) and np.isnan(mn)) else float(mn)
    except Exception:
        mn = None
    try:
        mx = rule_row.get("max")
        mx = None if mx is None or (isinstance(mx, float) and np.isnan(mx)) else float(mx)
    except Exception:
        mx = None
    return mn, mx


def _coerce_numeric(v):
    try:
        if v is None:
            return None
        if isinstance(v, (int, float, np.number)):
            if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                return None
            return float(v)
        x = pd.to_numeric(pd.Series([v]), errors="coerce").iloc[0]
        if pd.isna(x) or np.isinf(x):
            return None
        return float(x)
    except Exception:
        return None


def _iqr_bounds(df: pd.DataFrame, col: str):
    """Compute IQR bounds for numeric outlier detection (same logic as detect_issues)."""
    try:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) <= 10:
            return None
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0:
            return None
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        return lower, upper
    except Exception:
        return None


def _is_candidate_valid_for_issue(
    df: pd.DataFrame,
    row: int,
    col: str,
    candidate: object,
    issue_type: str,
    rules_df: pd.DataFrame | None,
    iqr_cache: dict[str, tuple[float, float] | None],
) -> bool:
    """Fast, local validation: ensure the candidate resolves the detected issue."""

    if _is_missing(candidate):
        return False

    # Cast to expected dtype before checking
    cand = cast_to_dtype_from_rules(candidate, col, rules_df, df)
    rule_row = _get_rule_row(rules_df, col)

    if issue_type == "invalid":
        allowed = _parse_allowed_values(rule_row)
        # If no allowed values are defined, we can't validate; accept candidate.
        if not allowed:
            return True
        return str(cand) in allowed

    # missing/outlier: numeric checks if column is numeric-ish
    mn, mx = _get_min_max(rule_row)
    x = _coerce_numeric(cand)
    if x is None:
        # non-numeric candidate for a numeric issue is invalid
        # (for missing on object columns, x will be None but that's fine)
        if issue_type == "missing" and df[col].dtype == "object":
            return True
        return False

    # min/max rules (strongest)
    if mn is not None and x < mn:
        return False
    if mx is not None and x > mx:
        return False

    # Statistical outlier bounds (only relevant when no min/max rules exist)
    if issue_type == "outlier" and mn is None and mx is None:
        if col not in iqr_cache:
            iqr_cache[col] = _iqr_bounds(df, col)
        b = iqr_cache.get(col)
        if b is not None:
            lower, upper = b
            if x < lower or x > upper:
                return False

    return True


def _auto_select_unreviewed_fixes(
    fixes_df: pd.DataFrame | None,
    user_sel_map: dict[tuple[int, str], object],
    df: pd.DataFrame,
    rules_df: pd.DataFrame | None,
) -> list[dict]:
    """Auto-select one fix per issue when the user did not pick anything.

    Priority:
      1) ML suggestion
      2) Cap-to-boundary suggestion
      3) Alternatives (mean/median/q25/...)
      4) Rule-based fallback (min/max boundary or allowed value)

    We validate candidates so the auto-fix actually resolves the issue.
    """

    auto_applied: list[dict] = []
    if not isinstance(fixes_df, pd.DataFrame) or len(fixes_df) == 0:
        return auto_applied

    iqr_cache: dict[str, tuple[float, float] | None] = {}

    for _, fx in fixes_df.iterrows():
        try:
            r = int(fx.get("row"))
            c = str(fx.get("column"))
            issue_type = str(fx.get("issue_type") or "")
            key = (r, c)

            # Respect explicit user choice (including KEEP/DELETE)
            if key in user_sel_map:
                continue

            candidates: list[object] = []
            ml = fx.get("ml_suggestion")
            if not _is_missing(ml):
                candidates.append(ml)

            cap = fx.get("cap_suggestion")
            if not _is_missing(cap):
                candidates.append(cap)

            alts = fx.get("alternatives")
            if isinstance(alts, list):
                for a in alts:
                    if isinstance(a, dict):
                        candidates.append(a.get("value"))
                    else:
                        candidates.append(a)

            # Rule-based fallback candidates
            rule_row = _get_rule_row(rules_df, c)
            allowed = _parse_allowed_values(rule_row)
            if allowed:
                candidates.extend(allowed)

            mn, mx = _get_min_max(rule_row)
            if mn is not None:
                candidates.append(mn)
            if mx is not None:
                candidates.append(mx)

            # Generic fallback: mode / median
            if c in df.columns:
                if df[c].dtype == "object":
                    try:
                        m = df[c].mode(dropna=True)
                        if len(m) > 0:
                            candidates.append(m.iloc[0])
                    except Exception:
                        pass
                    candidates.append("")  # non-null placeholder improves completeness
                else:
                    try:
                        s = pd.to_numeric(df[c], errors="coerce")
                        med = s.median()
                        if pd.notna(med):
                            candidates.append(float(med))
                    except Exception:
                        pass
                    candidates.append(0)

            chosen = None
            for cand in candidates:
                if _is_missing(cand):
                    continue
                if _is_candidate_valid_for_issue(df, r, c, cand, issue_type, rules_df, iqr_cache):
                    chosen = cand
                    break

            if not _is_missing(chosen):
                auto_applied.append({"row": r, "column": c, "value": chosen})
        except Exception:
            continue

    return auto_applied


def _compute_before_quality(session: dict, df: pd.DataFrame, rules_df: pd.DataFrame | None):
    """Quality BEFORE is based on detected issues."""
    issues_df_before = session.get("issues_df")
    quality_report_before = session.get("quality_report")

    if issues_df_before is None or quality_report_before is None:
        issues_df_before = detect_issues(df, rules_df)
        quality_report_before = calculate_quality_score(df, issues_df_before, rules_df)

    return issues_df_before, quality_report_before


def _build_response(
    df_out: pd.DataFrame,
    issues_df_before: pd.DataFrame,
    quality_report_before: dict,
    rules_df: pd.DataFrame | None,
    auto_applied_count: int,
    message: str,
    preview_only: bool = False,
    auto_apply_unreviewed: bool | None = None,
    dataset_name: str | None = None,
):
    """Shared response format for preview + apply."""

    issues_df_after = detect_issues(df_out, rules_df)
    quality_report_after = calculate_quality_score(df_out, issues_df_after, rules_df)

    rows_preview = df_out.head(200).replace([np.nan, np.inf, -np.inf], None).to_dict(orient="records")

    resp = {
        "message": message,
        "dataset_name": dataset_name,
        "rows": rows_preview,
        "preview_only": bool(preview_only),

        # Backwards-compatible fields
        "quality_score": float(quality_report_after["total_score"]),
        "quality_report": quality_report_after,
        "issues_detected": int(len(issues_df_after)),

        # Detailed before/after
        "quality_score_before": float(quality_report_before["total_score"]),
        "quality_report_before": quality_report_before,
        "issues_detected_before": int(len(issues_df_before)),

        "quality_score_after": float(quality_report_after["total_score"]),
        "quality_report_after": quality_report_after,
        "issues_detected_after": int(len(issues_df_after)),

        "quality_delta": float(quality_report_after["total_score"] - quality_report_before["total_score"]),
        "auto_applied_count": int(auto_applied_count),
    }

    if auto_apply_unreviewed is not None:
        resp["auto_apply_unreviewed"] = bool(auto_apply_unreviewed)

    return resp


# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------

@router.post("/{session_id}")
def apply_selected_fixes(session_id: str, payload: dict):
    """Apply user-selected fixes (optionally auto-apply for unreviewed issues)."""

    payload_session_id = payload.get("dataset_id") or payload.get("session_id")
    if payload_session_id and str(payload_session_id) != str(session_id):
        raise HTTPException(status_code=400, detail="session_id mismatch between URL and payload")

    selections = payload.get("selections")
    # If enabled, any issue the user didn't explicitly address will be repaired automatically.
    # If disabled, the user must provide selections for ALL issues.
    auto_apply_unreviewed = payload.get("auto_apply_unreviewed", True)

    session = get_session(session_id)
    df = _get_active_df(session)
    rules_df = session.get("rules_df")

    if df is None:
        raise HTTPException(status_code=400, detail="No dataset loaded for this session")

    issues_df_before, quality_report_before = _compute_before_quality(session, df, rules_df)

    fixes_df = session.get("fixes_df")
    user_sel_map, user_sel_list = _parse_selections(selections)

    # When auto-apply is OFF, enforce that the user addressed every issue.
    if not bool(auto_apply_unreviewed):
        missing = []
        if isinstance(fixes_df, pd.DataFrame) and len(fixes_df) > 0:
            for _, fx in fixes_df.iterrows():
                try:
                    r = int(fx.get("row"))
                    c = str(fx.get("column"))
                    if (r, c) not in user_sel_map:
                        missing.append((r, c))
                except Exception:
                    continue
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Auto-apply is OFF. Please select fixes for all issues ({len(missing)} missing).",
            )


    auto_applied: list[dict] = []
    if bool(auto_apply_unreviewed):
        auto_applied = _dedupe_selection_items(_auto_select_unreviewed_fixes(fixes_df, user_sel_map, df, rules_df))

    merged_selections = _dedupe_selection_items(user_sel_list + auto_applied)

    # 1) Apply manual + auto selections for the current scope/batch.
    df_before_apply = df.copy()
    df_work = apply_fixes(df, merged_selections, rules_df=rules_df)

    # 2) Safety net: if issues remain, auto-fix them too. Count only UNIQUE cells that actually changed.
    extra_auto_applied: list[dict] = []
    auto_changed_keys: set[tuple[int, str]] = _changed_cells(
        df_before_apply,
        df_work,
        [(int(it["row"]), str(it["column"])) for it in auto_applied],
    )
    for _ in range(3):
        issues_remaining = detect_issues(df_work, rules_df)
        if issues_remaining is None or len(issues_remaining) == 0:
            break
        models = session.get("models") or {}
        fixes_remaining = build_fixes_dataframe(df_work, issues_remaining, models, rules_df)
        more = _dedupe_selection_items(_auto_select_unreviewed_fixes(fixes_remaining, {}, df_work, rules_df))
        if not more:
            break
        before_loop = df_work.copy()
        df_work = apply_fixes(df_work, more, rules_df=rules_df)
        changed_now = _changed_cells(
            before_loop,
            df_work,
            [(int(it["row"]), str(it["column"])) for it in more],
        )
        if not changed_now:
            break
        auto_changed_keys.update(changed_now)
        extra_auto_applied.extend(more)

    message = "Fixes applied successfully"
    session["df_final"] = df_work

    resp = _build_response(
        df_out=df_work,
        issues_df_before=issues_df_before,
        quality_report_before=quality_report_before,
        rules_df=rules_df,
        auto_applied_count=len(auto_changed_keys),
        message=message,
        preview_only=False,
        auto_apply_unreviewed=bool(auto_apply_unreviewed),
        dataset_name=session.get("dataset_name"),
    )

    # Store for later use
    session["issues_df_final"] = detect_issues(df_work, rules_df)
    session["quality_report_final"] = resp.get("quality_report_after")

    return resp


@router.post("/{session_id}/preview")
def preview_fixes(session_id: str, payload: dict):
    """Preview fixes (no commit). Used for inactivity auto-fix approval flow."""

    payload_session_id = payload.get("dataset_id") or payload.get("session_id")
    if payload_session_id and str(payload_session_id) != str(session_id):
        raise HTTPException(status_code=400, detail="session_id mismatch between URL and payload")

    selections = payload.get("selections")
    auto_apply_unreviewed = payload.get("auto_apply_unreviewed", True)

    session = get_session(session_id)
    df = _get_active_df(session)
    rules_df = session.get("rules_df")

    if df is None:
        raise HTTPException(status_code=400, detail="No dataset loaded for this session")

    issues_df_before, quality_report_before = _compute_before_quality(session, df, rules_df)

    fixes_df = session.get("fixes_df")
    user_sel_map, user_sel_list = _parse_selections(selections)

    auto_applied: list[dict] = []
    if bool(auto_apply_unreviewed):
        auto_applied = _dedupe_selection_items(_auto_select_unreviewed_fixes(fixes_df, user_sel_map, df, rules_df))

    merged_selections = _dedupe_selection_items(user_sel_list + auto_applied)
    df_preview = apply_fixes(df, merged_selections, rules_df=rules_df)

    return _build_response(
        df_out=df_preview,
        issues_df_before=issues_df_before,
        quality_report_before=quality_report_before,
        rules_df=rules_df,
        auto_applied_count=len(auto_applied),
        message="Fix preview generated",
        preview_only=True,
        auto_apply_unreviewed=bool(auto_apply_unreviewed),
        dataset_name=session.get("dataset_name"),
    )

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer


def train_models_with_dependencies(df: pd.DataFrame, dependencies: dict, id_cols: list[str] | None = None):
    """
    Trains one model per target column using dependency-selected predictor columns.
    Returns dict[target_col] = {pipeline, label_encoder, predictor_cols}

    Key fixes vs your original:
    - Ensure X and y use SAME rows (train_df) to avoid NaNs in y / misalignment.
    - Skip if too few rows after dropping NaNs.
    """
    if id_cols is None:
        id_cols = []

    column_models = {}
    MIN_TRAIN = 10

    for target_col in df.columns:
        if target_col in id_cols:
            continue

        predictor_cols = dependencies.get(target_col, [])
        predictor_cols = [c for c in predictor_cols if c not in id_cols and c in df.columns]
        if not predictor_cols:
            continue

        # ✅ Make a clean training frame with aligned X/y
        train_df = df[predictor_cols + [target_col]].dropna(subset=[target_col])
        if len(train_df) < MIN_TRAIN:
            continue

        X = train_df[predictor_cols]
        y = train_df[target_col]

        cat_cols = [c for c in predictor_cols if X[c].dtype == "object"]
        num_cols = [c for c in predictor_cols if X[c].dtype != "object"]

        transformers = []
        if num_cols:
            transformers.append(("num", SimpleImputer(strategy="median"), num_cols))

        if cat_cols:
            transformers.append(
                ("cat",
                 Pipeline([
                     ("imputer", SimpleImputer(strategy="most_frequent")),
                     ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
                 ]),
                 cat_cols)
            )

        if not transformers:
            continue

        preprocessor = ColumnTransformer(transformers, remainder="drop")

        label_encoder = None
        if y.dtype == "object":
            label_encoder = LabelEncoder()
            y_encoded = label_encoder.fit_transform(y.astype(str))
            model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
        else:
            # ✅ numeric target; coerce and drop NaNs
            y_num = pd.to_numeric(y, errors="coerce")
            ok = y_num.notna()
            if ok.sum() < MIN_TRAIN:
                continue
            X = X.loc[ok]
            y_encoded = y_num.loc[ok]
            model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)

        pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])

        try:
            pipeline.fit(X, y_encoded)
            column_models[target_col] = {
                "pipeline": pipeline,
                "label_encoder": label_encoder,
                "predictor_cols": predictor_cols,
            }
        except Exception:
            # keep silent like your original, or log if you want
            continue

    return column_models
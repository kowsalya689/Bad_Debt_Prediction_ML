"""Shared feature code. Used by train_models.py (training) and app.py (deployed app).
The saved model refers to these functions, so keep this file next to app.py."""
import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Columns with a real order (same as the Task 3 notebook)
ORDINAL_CANDIDATES = ["SCORE_BAND_CR22", "BUREAU_DEFAULT", "BUREAU_ENQUIRIES_12_MONTHS"]


def add_features(d):
    """The engineered features from Task 3 (Step C3). A feature is skipped if its source columns are missing."""
    d = d.copy()

    def has(*cols):
        return all(c in d.columns for c in cols)

    if has("ENQUIRIES_6M", "ENQUIRIES_12M"):
        d["ENQ_RATIO"] = d["ENQUIRIES_6M"] / (d["ENQUIRIES_12M"] + 1)
    if has("DEFAULT_AMT"):
        d["HAS_DEFAULT"] = (d["DEFAULT_AMT"] > 0).astype(int)
        d["LOG_DEFAULT_AMT"] = np.log1p(d["DEFAULT_AMT"].clip(lower=0))
    if has("DEROGATORIES"):
        d["HAS_DEROG"] = (d["DEROGATORIES"] > 0).astype(int)
    if has("DEROGATORIES", "DEFAULTS_12M"):
        d["BAD_EVENTS"] = d["DEROGATORIES"] + d["DEFAULTS_12M"]
    short = next((c for c in ["WORST_1M", "WORST_3M", "WORST_6M", "WORST_12M"] if c in d.columns), None)
    if short and "WORST_24M" in d.columns:
        d["WORST_RECENT_GAP"] = d[short] - d["WORST_24M"]
    if has("RISK_SCORE", "SCORE_CR22"):
        d["SCORE_GAP"] = d["RISK_SCORE"] - d["SCORE_CR22"]
    return d


def engineer(d, drop_list=()):
    """V3 engineered dataset: new features first, then remove the columns chosen on the training set."""
    return add_features(d).drop(columns=list(drop_list), errors="ignore")


def order_labels(values):
    vals = [v for v in pd.Series(values).dropna().unique() if v != "Unknown"]

    def key(v):
        m = re.search(r"\d+", str(v))
        return (int(m.group()) if m else -1, str(v))

    return ["Unknown"] + sorted(vals, key=key)


def make_prep(X_ref, scale=False):
    num_cols = X_ref.select_dtypes("number").columns.tolist()
    txt_cols = [c for c in X_ref.columns if c not in num_cols]
    ord_cols = [c for c in ORDINAL_CANDIDATES if c in txt_cols]
    oh_cols = [c for c in txt_cols if c not in ord_cols]

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), num_cols)]
    if ord_cols:
        transformers.append(("ord", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("enc", OrdinalEncoder(categories=[order_labels(X_ref[c]) for c in ord_cols],
                                   handle_unknown="use_encoded_value", unknown_value=-1))]), ord_cols))
    if oh_cols:
        transformers.append(("oh", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("enc", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, max_categories=15,
                                  sparse_output=False))]), oh_cols))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)

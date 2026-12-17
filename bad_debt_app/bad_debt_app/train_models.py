"""Step 1: train CatBoost and HistGradientBoosting, pick the better one, and save everything the app needs.

Run from this folder:   python train_models.py --csv "G:/Downloads/Bad_debts_ml/cleaned_bad_debt_data.csv"
Optional:               --n-boot 30   (number of models used for the confidence interval)
"""
import argparse, json, os, platform, sys
from importlib import metadata

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from bd_features import engineer, make_prep

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="cleaned_bad_debt_data.csv")
ap.add_argument("--target", default="TARGET")
ap.add_argument("--id-col", default="CUSTOMER_ID")
ap.add_argument("--n-boot", type=int, default=30)
ap.add_argument("--n-demo", type=int, default=500, help="customers kept for the demo lookup")
args = ap.parse_args()

SEED, CORR_LIMIT, NEAR_CONSTANT = 42, 0.85, 0.995
LEAKAGE = ["AGENCY_AMT", "MTH_TILL_AGENCY"]
os.makedirs("models", exist_ok=True)

# ---------------------------------------------------------------- load and split (same recipe as Task 3)
data = pd.read_csv(args.csv)
if args.id_col not in data.columns:
    print(f"No '{args.id_col}' column found: creating IDs C000001, C000002 ... from the row order.")
    data.insert(0, args.id_col, [f"C{i:06d}" for i in range(1, len(data) + 1)])
data[args.id_col] = data[args.id_col].astype(str).str.strip()
assert set(data[args.target].unique()) <= {0, 1}, "TARGET must be 0/1"
assert not [c for c in LEAKAGE if c in data.columns], "Leakage columns are still in the file"
assert data[args.id_col].is_unique, "Customer IDs must be unique"

ids = data[args.id_col]
X = data.drop(columns=[args.target, args.id_col])
y = data[args.target].astype(int)
X_train, X_tmp, y_train, y_tmp, id_train, id_tmp = train_test_split(X, y, ids, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test, id_val, id_test = train_test_split(X_tmp, y_tmp, id_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
print(f"rows: train {len(X_train):,} | validation {len(X_val):,} | test {len(X_test):,} | bad-debt rate {y.mean():.2%}")

# ---------------------------------------------------------------- columns to remove (training set only)
drop_list = [c for c in X_train.columns if X_train[c].value_counts(normalize=True, dropna=False).iloc[0] >= NEAR_CONSTANT]
if {"RESIDENTIAL", "CD_STS_RESIDENTIAL"} <= set(X_train.columns):
    drop_list.append("RESIDENTIAL")
num_train = X_train.drop(columns=drop_list).select_dtypes("number")
corr = num_train.corr().abs()
tcorr = num_train.apply(lambda s: abs(s.corr(y_train))).fillna(0)
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
pairs = [(a, b, upper.loc[a, b]) for a in upper.index for b in upper.columns if pd.notna(upper.loc[a, b]) and upper.loc[a, b] > CORR_LIMIT]
corr_drop = set()
for a, b, r in sorted(pairs, key=lambda t: -t[2]):
    if a in corr_drop or b in corr_drop:
        continue
    corr_drop.add(a if tcorr[a] < tcorr[b] else b)
drop_list = sorted(set(drop_list) | corr_drop)
print("columns removed:", drop_list)

# ---------------------------------------------------------------- the two models (V3 engineered data, class weights)
X_ref = engineer(X_train, drop_list)
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()


def build(est):
    return Pipeline([("fe", FunctionTransformer(engineer, kw_args={"drop_list": drop_list})),
                     ("prep", make_prep(X_ref)),
                     ("model", est)])


candidates = {
    "CatBoost": CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=3, auto_class_weights="Balanced",
                                   random_seed=SEED, verbose=0, thread_count=-1, allow_writing_files=False),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=300, max_depth=4, learning_rate=0.05, l2_regularization=1.0,
                                                           class_weight="balanced", random_state=SEED),
}


def best_threshold(yt, p):
    prec, rec, thr = precision_recall_curve(yt, p)
    return float(thr[np.argmax((2 * prec * rec / (prec + rec + 1e-9))[:-1])])


fitted, table = {}, []
for name, est in candidates.items():
    pipe = build(est).fit(X_train, y_train)
    pv = pipe.predict_proba(X_val)[:, 1]
    thr = best_threshold(y_val, pv)
    fitted[name] = (pipe, thr)
    table.append({"model": name, "val_pr_auc": average_precision_score(y_val, pv), "val_roc_auc": roc_auc_score(y_val, pv), "cutoff": thr})
    print(f"{name:22s} validation PR-AUC {table[-1]['val_pr_auc']:.4f} | ROC-AUC {table[-1]['val_roc_auc']:.4f} | cut-off {thr:.3f}")
winner = max(table, key=lambda r: r["val_pr_auc"])["model"]
pipe, thr = fitted[winner]
print("\nWINNER (higher validation PR-AUC):", winner)

pt = pipe.predict_proba(X_test)[:, 1]
pred = (pt >= thr).astype(int)
test_metrics = {"pr_auc": average_precision_score(y_test, pt), "roc_auc": roc_auc_score(y_test, pt), "f1": f1_score(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0), "recall": recall_score(y_test, pred)}
print("TEST scores:", {k: round(v, 4) for k, v in test_metrics.items()})
joblib.dump(pipe, "models/model_main.joblib")

# ---------------------------------------------------------------- confidence interval: many copies trained on resampled data
print(f"\nTraining {args.n_boot} copies (random 80% subsets) for the confidence interval ...")
Xt_train = pipe[:-1].transform(X_train)
final = pipe.named_steps["model"]
rng = np.random.default_rng(SEED)
boot = []
for b in range(args.n_boot):
    idx = rng.choice(len(y_train), int(0.8 * len(y_train)), replace=False)      # random 80% of the training rows
    m = clone(final)
    m.set_params(**({"random_seed": 1000 + b} if winner == "CatBoost" else {"random_state": 1000 + b}))
    m.fit(Xt_train[idx], y_train.to_numpy()[idx])
    boot.append(m)
joblib.dump(boot, "models/bootstrap_models.joblib")

# ---------------------------------------------------------------- demo customers (from the TEST set, never used for training)
n_bad = min(int(y_test.sum()), max(1, args.n_demo // 5))
n_good = min(int((y_test == 0).sum()), args.n_demo - n_bad)
pick = pd.concat([y_test[y_test == 1].sample(n_bad, random_state=SEED), y_test[y_test == 0].sample(n_good, random_state=SEED)]).index
demo = X_test.loc[pick].copy()
demo.insert(0, args.id_col, id_test.loc[pick].values)
demo.to_csv("models/customers_demo.csv", index=False)
demo_scores = pd.Series(pipe.predict_proba(demo.drop(columns=[args.id_col]))[:, 1], index=demo[args.id_col].values)
print(f"{len(demo)} demo customers saved")

preferred = ["RISK_SCORE", "SCORE_CR22", "RISK_RELATIVE_CR21", "NO_ADDRESS_AT_MONTHS", "NO_SCORE", "CD_OCCUPATION_E", "NO_MONTHS_OLDEST_ACCOUNT",
             "DEFAULT_AMT", "ENQUIRIES_12M", "DEROGATORIES", "BUREAU_DEFAULT", "EMPLOYED_NO_MTHS"]
display_cols = [c for c in preferred if c in X.columns]
display_cols += [c for c in X.columns if c not in display_cols][: max(0, 12 - len(display_cols))]

config = {
    "model_name": winner, "cutoff": thr, "ci_level": 0.90, "n_boot": args.n_boot, "id_col": args.id_col,
    "feature_cols": list(X.columns), "display_cols": display_cols, "drop_list": drop_list,
    "sample_ids": {"high_risk": list(demo_scores.sort_values(ascending=False).index[:3]),
                   "low_risk": list(demo_scores.sort_values().index[:3])},
    "test_metrics": test_metrics, "validation_table": table,
}
json.dump(config, open("models/config.json", "w"), indent=2, default=float)

# ---------------------------------------------------------------- requirements.txt with the versions used for training
def ver(p):
    try:
        return f"{p}=={metadata.version(p)}"
    except metadata.PackageNotFoundError:
        return p


with open("requirements.txt", "w") as f:
    f.write("\n".join(ver(p) for p in ["fastapi", "uvicorn", "pandas", "numpy", "scikit-learn", "catboost", "joblib"]) + "\n")
py = f"{sys.version_info.major}.{sys.version_info.minor}"
if os.path.exists("Dockerfile"):
    lines = open("Dockerfile").read().splitlines()
    lines = [f"FROM python:{py}-slim" if l.startswith("FROM python:") else l for l in lines]
    open("Dockerfile", "w").write("\n".join(lines) + "\n")
print(f"\nDone. requirements.txt written; Dockerfile now uses python:{py}-slim (same Python as the training environment).")
print("Models folder:", sorted(os.listdir("models")))

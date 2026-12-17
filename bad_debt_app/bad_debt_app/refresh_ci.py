"""Rebuild ONLY the confidence-interval models (about 5 to 10 minutes). The main model is not retrained.

Each copy is trained on a random 80% of the training rows, so its scores centre around the main model's score.
Run from this folder, after train_models.py:
    python refresh_ci.py --csv "G:/Downloads/Bad_debts_ml/cleaned_bad_debt_data.csv"
Then redeploy:  railway up
"""
import argparse, json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--n-boot", type=int, default=30)
ap.add_argument("--fraction", type=float, default=0.8)
args = ap.parse_args()

cfg = json.load(open("models/config.json"))
ID, TARGET, SEED = cfg["id_col"], "TARGET", 42
pipe = joblib.load("models/model_main.joblib")
winner = cfg["model_name"]

data = pd.read_csv(args.csv)
if ID not in data.columns:
    data.insert(0, ID, [f"C{i:06d}" for i in range(1, len(data) + 1)])
X = data.drop(columns=[TARGET, ID])
y = data[TARGET].astype(int)
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)   # same split as train_models.py
X_train = X_train[cfg["feature_cols"]]

Xt = pipe[:-1].transform(X_train)
final = pipe.named_steps["model"]
rng = np.random.default_rng(SEED)
n = len(y_train)
boot = []
for b in range(args.n_boot):
    idx = rng.choice(n, int(args.fraction * n), replace=False)
    m = clone(final)
    m.set_params(**({"random_seed": 1000 + b} if winner == "CatBoost" else {"random_state": 1000 + b}))
    m.fit(Xt[idx], y_train.to_numpy()[idx])
    boot.append(m)
    print(f"  copy {b + 1}/{args.n_boot} done", end="\r")
joblib.dump(boot, "models/bootstrap_models.joblib")
cfg["n_boot"], cfg["ci_fraction"] = args.n_boot, args.fraction
json.dump(cfg, open("models/config.json", "w"), indent=2)
print(f"\nSaved {args.n_boot} copies, each trained on {int(args.fraction * 100)}% of the training rows. Now run: railway up")

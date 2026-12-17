"""Put EVERY customer of your CSV into the app's lookup (no retraining needed).

Run after train_models.py, from this folder:
    python make_lookup.py --csv "G:/Downloads/Bad_debts_ml/cleaned_bad_debt_data.csv"
Then rebuild / redeploy (docker build ... and railway up) so the new models/customers_demo.csv goes into the app.
"""
import argparse, json
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--max-rows", type=int, default=0, help="optional: keep only this many customers (0 = all)")
args = ap.parse_args()

cfg = json.load(open("models/config.json"))
ID, feats = cfg["id_col"], cfg["feature_cols"]

data = pd.read_csv(args.csv)
if ID not in data.columns:                      # same rule as train_models.py
    data.insert(0, ID, [f"C{i:06d}" for i in range(1, len(data) + 1)])
data[ID] = data[ID].astype(str).str.strip()
missing = [c for c in feats if c not in data.columns]
assert not missing, f"These columns are missing from the CSV: {missing}"
assert data[ID].is_unique, "Customer IDs must be unique"

keep = set(cfg["sample_ids"]["high_risk"] + cfg["sample_ids"]["low_risk"])     # the example buttons must stay valid
if args.max_rows and args.max_rows < len(data):
    rest = data[~data[ID].isin(keep)].sample(args.max_rows - len(keep), random_state=42)
    data = pd.concat([data[data[ID].isin(keep)], rest])

out = data[[ID] + feats]
out.to_csv("models/customers_demo.csv", index=False)
print(f"{len(out):,} customers saved to models/customers_demo.csv ({out.memory_usage(deep=True).sum() / 1e6:.1f} MB in memory)")
missing_examples = keep - set(out[ID])
print("Example buttons still valid." if not missing_examples else f"WARNING: example IDs not in the CSV: {missing_examples}")

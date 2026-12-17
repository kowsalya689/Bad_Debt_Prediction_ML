# Bad-debt risk checker: Session 4 (CatBoost + HistGradientBoosting, Docker, Railway)

The app: type a Customer ID -> it shows the customer's details -> raw risk score -> confidence interval -> final verdict (Good / Bad debt).

## Files
| File | What it does |
|---|---|
| `train_models.py` | Trains CatBoost and HistGradientBoosting, keeps the better one, builds the confidence-interval models, saves everything into `models/` |
| `bd_features.py` | The Task 3 feature engineering and encoding (used by training and by the app) |
| `app.py` | The FastAPI app and the web page |
| `Dockerfile` | Packs the app into a container |
| `requirements.txt` | Libraries (training rewrites it with the exact versions you used) |
| `models/` | Empty now. Filled by `train_models.py` |

## Step 1: Open in VS Code and set up
1. Copy this folder next to your notebook, for example `G:\Downloads\Bad_debts_ml\bad_debt_app`.
2. VS Code: File -> Open Folder -> `bad_debt_app`.
3. Terminal -> New Terminal, then use the same Python environment as the notebook:
   ```
   pip install fastapi uvicorn catboost pandas scikit-learn joblib
   ```

## Step 2: Train and save the models (once)
```
python train_models.py --csv "G:/Downloads/Bad_debts_ml/cleaned_bad_debt_data.csv"
```
- Takes about 10 to 15 minutes (30 resampled models are trained for the confidence interval). Add `--n-boot 10` for a quick test run.
- It prints both models' validation scores, the winner, the test scores, and fills `models/`.
- If your file has no `CUSTOMER_ID` column it creates IDs `C000001`, `C000002` ... If the ID column has another name, add `--id-col YOUR_NAME`.
- `models/customers_demo.csv` holds 500 customers from the **test set** (the model never trained on them) and it is what the app looks up. Real customer data goes into the image, so use a small sample and never share the link widely.

## Step 3: Run it on your computer
```
uvicorn app:app --reload
```
Open http://127.0.0.1:8000. Click one of the "Try" IDs, then **Run risk model**.

## Step 4: Docker (needs Docker Desktop running)
```
docker build -t bad-debt-app .
docker run -p 8000:8000 bad-debt-app
```
Open http://localhost:8000 to check it works inside the container. `train_models.py` sets the first Dockerfile line to your Python version so the saved model loads the same way.

## Step 5: Deploy on Railway
1. Make an account at railway.com and install the Railway CLI (railway.com/docs/cli).
2. In the VS Code terminal, inside `bad_debt_app`:
   ```
   railway login
   railway init
   railway up
   ```
   Railway finds the Dockerfile, builds the image and runs it.
3. Open the project on railway.com -> your service -> **Settings -> Networking -> Generate Domain**. If it asks for a port, use the `PORT` value shown under Variables (Railway sets it).
4. Open the link. To update later, run `railway up` again.

## Step 6: Record the video (one take, no cuts)
Use Win + G (Xbox Game Bar) or OBS. Rehearse first, then record once:
1. Show the live Railway address in the browser bar.
2. Type a Customer ID (or click a "Try" chip) -> **Fetch customer**: the details appear.
3. Click **Run risk model**: raw score, then confidence interval, then verdict appear in order.
4. Optional: do a second customer with the other verdict in the same take.

## How the pieces work
- **Raw risk score** = the winning model's predicted chance of bad debt. **Bad debt** if the score is at or above the cut-off picked on validation data (best F1).
- **Confidence interval** = the middle 90% of scores from the main model and 30 copies trained on resampled training data. It shows how much the score depends on the training sample, not a guarantee about the customer. If the interval crosses the cut-off the page says the verdict is uncertain.

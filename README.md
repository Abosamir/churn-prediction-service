# Churn Prediction Service
 
A machine learning service that predicts whether a telecom customer will churn.
It goes beyond a notebook: the model is trained, wrapped in an API, logs every
prediction to Postgres, is covered by tests, and runs in Docker.
 
Built on the IBM Telco Customer Churn dataset.
 
## What it does
 
Send the details of one customer to the API, and get back the probability that
they will leave.
 
```json
POST /predict
{
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70.0
}
```
 
```json
{ "churn_probability": 0.36 }
```
 
## Architecture
 
```
Client  ->  FastAPI (/predict)  ->  scikit-learn pipeline  ->  probability
                  |
                  +-> Postgres (every prediction is logged)
```
 
* The API validates every input with Pydantic before it reaches the model.
* Each prediction is saved to Postgres with its inputs and a timestamp.
* If Postgres is down, the user still gets their prediction. The failure is
  logged, not hidden.
 
## Model
 
* **Pipeline:** feature engineering, then a `ColumnTransformer`
  (scaling + one hot encoding), then Logistic Regression
* **Preprocessing is fit on the training set only**, so no data leaks from test
  into training
* **Results:** ROC AUC 0.8446 on test, 0.8513 on train (no overfitting)
 
**Engineered features**
 
| Feature | Idea |
| --- | --- |
| `tenure_bucket` | Groups customers by how long they have stayed |
| `services_count` | How many add on services the customer uses |
| `is_new_customer` | Tenure under 6 months |
| `has_auto_payment` | Pays by an automatic method |
| `monthly_charge_per_tenure` | Charges relative to tenure (safe for tenure 0) |
 
## Project structure
 
```
churn-prediction-service/
├── src/churn/
│   ├── data.py        # load and clean the raw data
│   ├── features.py    # feature engineering + preprocessor
│   ├── train.py       # train the pipeline, save models/model.pkl
│   ├── predict.py     # load the model, run predictions
│   ├── api.py         # FastAPI app and input validation
│   └── db.py          # Postgres connection and prediction logging
├── tests/
│   ├── test_features.py
│   └── test_api.py
├── models/model.pkl
├── schema.sql         # predictions table
├── Dockerfile
├── compose.yaml
└── .env.example
```
 
Each file owns one job.
 
## How to run
 
### Option 1: Docker (recommended)
 
You need Docker with Compose.
 
```bash
git clone https://github.com/Abosamir/churn-prediction-service.git
cd churn-prediction-service
cp .env.example .env      # then fill in the values
docker compose up --build
```
 
* API docs: http://localhost:8000/docs
* The predictions table is created automatically on first start.
* Data is kept in a Docker volume, so it survives `docker compose down`.
 
See the saved predictions:
 
```bash
docker compose exec db psql -U <DB_USER> -d <DB_NAME> -c "SELECT * FROM predictions;"
```
 
### Option 2: Local
 
You need Python 3.11, [uv](https://docs.astral.sh/uv/) and a running Postgres.
 
```bash
uv sync
psql -h localhost -U <DB_USER> -d <DB_NAME> -f schema.sql
uv run python -m churn.api
```
 
### Retrain the model
 
Download the dataset from
[Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and
save it as `data/raw/telcom-customer-churn.csv`, then:
 
```bash
uv run python -m churn.train
```
 
## Configuration
 
All settings come from `.env`. Copy `.env.example` and fill it in.
 
| Variable | Meaning |
| --- | --- |
| `DB_HOST` | Postgres host (`localhost` locally, `db` in Compose) |
| `DB_PORT` | Postgres port |
| `DB_NAME` | Database name |
| `DB_USER` | Database user |
| `DB_PASSWORD` | Database password |
 
Never commit `.env`.
 
## Tests
 
```bash
uv run pytest -v
```
 
20 tests cover:
 
* feature engineering, including edge cases like tenure 0 and 72
* input validation (bad values are rejected with a 422)
* the API still answering when the database is down
 
The database is replaced with a fake in tests, so they run without Postgres.
 
## Input limits
 
| Field | Allowed |
| --- | --- |
| `tenure` | 0 to 72 (the range seen in training) |
| `MonthlyCharges` | above 0, up to 200 |
| Text fields | the dataset's categories, case insensitive |
 
## Roadmap
 
* [x] Training pipeline
* [x] FastAPI service
* [x] Postgres prediction logging
* [x] Tests
* [x] Docker and Compose
* [ ] GitHub Actions (run tests on every push)
* [ ] Simple frontend
* [ ] Deploy to AWS
 
## Tech stack
 
Python, pandas, scikit-learn, FastAPI, Pydantic, Postgres, psycopg, pytest,
Docker, uv
 
# FraudOps
**AI-powered financial fraud detection and risk analytics platform with human-in-the-loop MLOps.**

## Overview
FraudOps is an end-to-end MLOps platform for financial fraud detection and risk analytics, built on a 24.3M row IBM synthetic financial dataset spanning 1991-2020. It scores transactions in real time, monitors data drift, and compares a live challenger model against the deployed model, with a human making every promotion decision. Every promote, rollback, and drift event is written to an audit trail to track changes. The full stack runs on GCP Compute Engine via Docker Compose, with CI/CD through GitHub Actions.

## MVPs
### 1. Dataset Distribution by Transaction Method
The dataset contains 24,386,678 transactions spanning from January, 1991 to February, 2020. EDA on the dataset reveals 3 distinct eras : `swipe` transactions dominated from 1991 to 2014, `chip` transactions were introduced in 2015 and became the main method of transaction, and `online` transactions grew gradually but remained the least-used method throughout.

### 2. Five Model Versions
5 model versions (LightGBM and CatBoost) are trained, evaluated, and registered. Every prediction written to PostgreSQL is tagged with the model version that produced it. Promotion or rollback takes effect on subsequent predictions without restarting any service.

### 3. Dynamic Active vs Challenger Comparison Backed by MLflow
V1 and V2 test metrics are taken live from MLflow experiment runs (`v1_evaluation_post_chip` and `v2_evaluation`). The `Monitoring` page directly reads from `mlflow.db` via SQLite file mount and displays PR-AUC, recall, fraud caught, false alarms, and total financial loss side by side.

### 4. Human-in-the-Loop Model Promotion
No model is ever auto-promoted. The operator reviews the Active vs Challenger comparison on the `Monitoring` page and makes a decision on the `Promotion Controls` page. The API updates the active version in config and all subsequent scoring uses the promoted model.

### 5. Password-Gated Promotion Controls
The `Promotion Controls` page requires authentication via a `USER_PASSWORD` env var. It enforces a 5-attempt lockout, 5-minute cooldown, and configurable session expiry via `SESSION_EXPIRY_MIN`. The authenticated username is captured as `triggered_by` on every action.

### 6. Full Audit Trail
Every promotion, rollback, failed switch, drift detection, and drift report generation is written to the `audit_logs` table in PostgreSQL with event type, timestamp, triggered-by, and details. The `Promotion Controls` page displays the full log in the dashboard.

### 7. Data Drift Detection with Evidently AI
Drift detection runs on demand via the `Monitoring` page. Evidently computes feature-level drift against a reference distribution, generates an HTML report, renders it inline in the dashboard, and logs a `drift_detected` event to the audit trail.

### 8. Production Deployment on GCP with CI/CD
Docker Compose runs four containers on a GCP Compute Engine VM. Model artifacts and `mlflow.db` are stored in GCS. GitHub Actions runs 143 tests and deploys on every push to `main` by pulling artifacts from GCS and recreating containers.

## Architecture
FraudOps runs as four Docker containers on a single GCP Compute Engine VM, orchestrated by Docker Compose.

**Containers:**
- **fraud_api** : FastAPI application serving predictions, promotion, rollback, drift trigger, and audit log endpoints on port 8000
- **fraud_dashboard** : Streamlit dashboard (6 pages) on port 8501, reads from PostgreSQL via FastAPI and from MLflow directly via SQLite file mount
- **fraud_mlflow** : MLflow tracking server on port 5000, backed by `mlflow.db` (SQLite) on disk
- **fraud-postgres** : PostgreSQL on port 5432, holds `transactions`, `predictions`, `scored_transactions`, and `audit_logs` tables in `fraud_db`

**How they connect:**
- Dashboard calls FastAPI over the Docker bridge network for all data fetches (metrics, audit logs, predictions, scoring)
- Dashboard reads MLflow via a shared `mlflow.db` SQLite file mount (`sqlite:////app/mlflow.db`). This bypasses MLflow's DNS rebinding protection that blocks non-localhost Host headers in containerised environments
- FastAPI connects to PostgreSQL over the Docker bridge using `DB_HOST=postgres`
- DuckDB runs in-process inside the API for analytical queries over Parquet and PostgreSQL
- GCS stores all model `.pkl` files, SHAP plots, and `mlflow.db`. The deploy pipeline pulls these to the VM before starting containers
- GitHub Actions connects to the VM via SSH on push to `main`, runs tests, pulls artifacts, and recreates containers

## Dataset
The dataset is the IBM Synthetic Financial Dataset, generated using the TabFormer framework developed at IBM Research. It contains **24,386,678 transactions** structured as a multivariate time series with per-cardholder spending behaviour, merchant category codes, and transaction metadata. It spans January 1991 to February 2020, across 2000 users having upto 9 distinct credit cards.

The chart below shows transaction method usage across years:

![Transaction Method Usage Over Time](docs/images/eda-transaction-methods.png)

- **1991-2014:** Swipe (magnetic stripe) transactions dominate throughout this entire period
- **2015:** Chip (EMV) transactions are introduced and rapidly become the primary method
- **Throughout:** Online transactions grow gradually year over year but remain the least-used method in every year through 2020

This distributional shift of the chip card transition is what makes V1 (trained on pre-chip data) and V2 (trained on the full era) meaningfully different models with different fraud patterns, thresholds, and risk distributions.

**Citation:**
Padhi, I., Schiff, Y., Melnyk, I., Rigotti, M., Mroueh, Y., Dognin, P., Ross, J., Nair, R., & Altman, E. (2021). *Tabular Transformers for Modeling Multivariate Time Series.* ICASSP 2021. IBM Research, T.J. Watson Research Center & MIT-IBM Watson AI Lab.

TabFormer repository: https://github.com/IBM-Labs/TabFormer

## Model Versions
**V1 : LightGBM pre-chip era (Active)**
- Trained and evaluated on 1991-2014 data before the 2015 chip card transition
- Threshold: 0.60 
- Test total loss: $135,455
- Less false alarms and recall above the floor of 75.0%

**V2 : LightGBM full era (Challenger)**
- Trained and evaluated on the full 1991-2020 dataset including chip-era
- Threshold: 0.26 
- Test total loss: $143,838
- Higher recall (55.9% vs 27.0%) at the cost of more false alarms

**V3 : CatBoost full era (Not promoted)**
- Threshold: 0.26
- Test total loss: $244,269
- Recall 72.6% reaches near V1 baseline but FPR of 5.3% is operationally unacceptable

**V4 : LightGBM post-chip era (Not promoted)**
- Threshold: 0.10 
- Test total loss: $140,438
- Only 7,115 post-chip fraud examples : insufficient signal for confident scoring

**V5 : LightGBM post-chip era + Borderline SMOTE (Not promoted)**
- Threshold: 0.10
- Test total loss: $142,272
- SMOTE added 44,150 synthetic fraud rows but could not resolve score compression from sparse signal

V1 and V2 metrics are logged to MLflow. V3-V5 metrics are read from JSON files at runtime. All thresholds and risk tier boundaries are config-driven in the API and the dashboard.

## MLOps Workflow
FraudOps implements a human-gated model lifecycle. The workflow runs across two dashboard pages: `Monitoring` and `Promotion Controls`.

### Drift Detection
The operator triggers a drift run from the `Monitoring` page. Evidently AI computes feature-level drift against the reference distribution, generates an HTML report, renders it inline in the dashboard, and logs a `drift_detected` event to the audit trail.

### Active vs Challenger Comparison
The `Monitoring` page displays V1 and V2 metrics side by side, resolved live from MLflow experiment runs. Metrics shown: PR-AUC, recall, fraud caught, false alarms, and total financial loss.

![Active vs Challenger](docs/images/active-vs-challenger.png)

### Security on `Promotion Controls` Page
- Password authentication via `USER_PASSWORD` env var, stored in `.env`
- 5-attempt lockout with 5-minute cooldown period
- Configurable session expiry via `SESSION_EXPIRY_MIN`, currently set to 30 minutes.
- `triggered_by` sourced from the authenticated username on the login form
- Pages 1-5 (`Overview` through `Monitoring`) are open to all users

### Promotion
The `Promotion Controls` page is password-gated. The operator reviews the comparison and after authenticating, clicks **Promote Challenger**. The API updates `active_version` in config and all subsequent predictions use V2. The `triggered_by` field is captured from the authenticated username.

### Rollback
If the promoted model underperforms, the operator clicks **Rollback** on the `Promotion Controls` page. The active model reverts immediately. No retraining required.

### Audit Trail
Every state change is recorded in the `audit_logs` table in PostgreSQL:

- `model_promoted` : challenger promoted to active
- `model_rolled_back` : active reverted to previous version
- `model_switch_failed` : promotion or rollback encountered an error
- `drift_detected` : drift run completed with significant drift
- `drift_report_generated` : Evidently HTML report written to disk

## Dashboard Pages
**Page 1 : Overview**
- Platform KPIs, transaction volume over time, fraud rate trends, and predictions broken down by model version.

**Page 2 : Live Alerts**
- Recent predictions filtered by `critical` risk tier, logged with transaction details, fraud probabilities, amounts, expected exposure, and prediction timestamp.

**Page 3 : Model Insights**
- SHAP global feature importance plots per version and model metadata like algorithm, threshold, training era, and status.

**Page 4 : Score Transactions**
- Manual transaction scoring form. Submit transaction details and get back a fraud probability, expected exposure, and risk tier, according to the active model version. `high` and `critical` transactions also get a SHAP explaination using top 10 deriving features.

**Page 5 : Monitoring**
- Version status summary, data drift results, Evidently HTML drift report rendered inline, and the Active vs Challenger metric comparison backed by MLflow.

**Page 6 : Promotion Controls** *(authentication required)*
- Promote the challenger to active or rollback to the previous model. Displays predictions by version and the full audit log.

## API Reference
Full interactive documentation is available at `/docs` (Swagger UI) when the API is running.

- **GET `/health`** : 
Liveness check, returns active model version and all loaded versions.

- **POST `/predict`** : 
Scores a single transaction. Returns fraud probability, risk tier, expected exposure, inference latency, model version used, and SHAP explainability for `high` and `critical` transactions. Rate limited for external IPs.

- **GET `/alerts`** : 
Returns recent fraud alert records from the predictions table. Query param: `limit` (default 50, range 1–500).

- **GET `/metrics`** : 
Returns aggregate KPI metrics over all predictions like total predictions, total alerts, alert rate, and volume breakdowns.

- **GET `/monitoring/status`** :
Returns the active model version, previous model version, and all available loaded versions.

- **POST `/monitoring/promote`** : 
Promotes a specified model version to active. Accepts `version` and `triggered_by` in the request body. Logs `model_promoted` to the audit trail. Rate limited to 5 requests per minute.

- **POST `/monitoring/rollback`** : 
Rolls back to the previous active version. Accepts `triggered_by` in the request body. Logs `model_rolled_back` to the audit trail. Rate limited to 5 requests per minute.

- **GET `/monitoring/drift`** : 
Returns the cached results of the latest drift detection run, read from `audit_logs`. Returns drift share, number of drifted features, drifted feature names, reference and current periods, and detection timestamp.

- **POST `/monitoring/drift/run`** : 
Triggers a new Evidently drift detection run as a background task. Returns immediately with `202 Accepted`. Results are written to `audit_logs` and an HTML report on disk. Rate limited to 5 requests per minute.

- **GET `/monitoring/predictions-by-version`** : 
Returns live prediction counts and stats grouped by model version.

- **GET `/monitoring/audit-logs`** : 
Returns recent model lifecycle and drift events from `audit_logs`. Query param: `limit` (default 50). Covers `model_promoted`, `model_rolled_back`, `model_switch_failed`, `drift_detected`, and `drift_report_generated` event types.

## Tech Stack
- **Machine Learning** : LightGBM, CatBoost, SHAP, Evidently, MLflow, Optuna, scikit-learn
- **API** : FastAPI, Pydantic, slowapi, Uvicorn
- **Dashboard** : Streamlit
- **Data** : DuckDB, PostgreSQL, pandas, pyarrow
- **Infrastructure** : Docker Compose, GCP Compute Engine, Google Cloud Storage, GitHub Actions
- **Testing** : pytest

## Local Development
**Prerequisites:** Python 3.10+, Docker with Compose plugin, Git.

```bash
git clone https://github.com/yashvi000/Fraud-Detection-and-Analytics-System.git

cd Fraud-Detection-and-Analytics-System

cp .env.example .env
```

Edit .env : set DB_PASSWORD, API_KEY, USER_PASSWORD, DB_HOST, API_HOST, etc

```powershell
docker compose up -d
curl http://localhost:8000/health
```

- Dashboard: [http://localhost:8501](http://localhost:8501)
- API docs: [http://localhost:8000/docs](http://localhost:8000/docs)
- MLflow: [http://localhost:5000](http://localhost:5000)


**Run the full test suite:**
```bash
docker exec -it fraud_api pytest tests/ -v
```

## GCP Deployment
The platform runs on a single GCP Compute Engine VM with Docker Compose.

**Artifact storage:** Model `.pkl` files, SHAP plots, `.json` metric files, and `mlflow.db` are stored in a GCS bucket. The deploy pipeline pulls them to the VM before starting containers.

**CI/CD:** GitHub Actions runs on every push to `main`:

1. Runs 143 tests against the API container
2. SSHs into the VM and pulls model artifacts from GCS
3. Force-recreates containers with the latest code

**Environment variables** (`DB_PASSWORD`, `API_KEY`, `USER_PASSWORD`, `API_HOST`, `DB_HOST`, etc.) are set directly on the VM in a `.env` file. `API_HOST` must be set to `fraud_api` and `DB_HOST` to `postgres` on the VM so containers resolve each other by Docker service name.

**MLflow:** The dashboard reads `mlflow.db` via a direct SQLite file mount shared between the `mlflow` and `dashboard` containers `sqlite:////app/mlflow.db` bypassing MLflow's built-in DNS rebinding protection that blocks non-localhost Host headers in containerised environments.

No HTTPS or custom domain is configured.

## Testing
`pytest tests/ -v`
- `test_api.py` (16 tests) : FastAPI endpoints, request/response schemas, auth
- `test_features.py` (38 tests) : Feature engineering, encoding, MCC handling, edge cases
- `test_models.py` (10 tests) : Model loading, prediction output shape, threshold logic
- `test_scoring.py` (7 tests) : Risk tier and expected exposure outputs
- `test_monitoring.py` (51 tests) : Drift detection, audit log, promotion logic, MLflow reads, version logic
- `test_integration.py` (21 tests) : Full promote → score → rollback → score end-to-end loop

**Total: 143 tests. All passing.**

## Configuration
All runtime behaviour is controlled by `config.yaml`. Version-dependent operations are controlled by the `active_version` key in config.

```yaml
model:
  active_version: v1          # current deployed version, updated on promote and rollback

data:
  # Raw and processed data paths, including path for extracted features dataset

artifacts:
  # Artifacts directory and paths for model artifacts and SHAP plots
```

## References
Padhi, I., Schiff, Y., Melnyk, I., Rigotti, M., Mroueh, Y., Dognin, P., Ross, J., Nair, R., & Altman, E. (2021). *Tabular Transformers for Modeling Multivariate Time Series.* ICASSP 2021. IBM Research, T.J. Watson Research Center & MIT-IBM Watson AI Lab. (https://github.com/IBM-Labs/TabFormer)

MLflow : Open source platform for the ML lifecycle (https://mlflow.org)

Evidently : ML monitoring and observability (https://www.evidentlyai.com)

LightGBM : Gradient boosting framework (https://lightgbm.readthedocs.io)

FastAPI : Modern web framework for building APIs (https://fastapi.tiangolo.com)